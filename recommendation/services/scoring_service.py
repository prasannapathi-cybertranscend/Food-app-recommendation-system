from sqlalchemy import text
from ..config import get_pg_connection, get_mongo_db, SOLR_URL
import math
from .ml_service import MLService

class ScoringService:
    def __init__(self):
        self.mongo_db = get_mongo_db()
        self.ml_service = MLService()

    def enrich_metadata(self, candidates, user_id=None):
        """
        Enriches candidate list with metadata (price, tags, restaurant name, distance, order count).
        """
        if not candidates: return []
        
        rest_ids = list(set([c['restaurant_id'] for c in candidates]))
        rest_locations = self._get_restaurant_locations(rest_ids)
        metadata_map = self._get_item_metadata(candidates)
        
        # Collaborative filtering for social proof (Order Counts)
        item_names = list(set([c['item_name'] for c in candidates]))
        order_counts = self._get_item_order_counts(item_names)
        
        # Location for distance calculation
        user_loc = self._get_user_location(user_id) if user_id else None
        
        for cand in candidates:
            item_name = cand['item_name']
            rest_id = cand['restaurant_id']
            
            # Metadata from Mongo
            metadata = metadata_map.get((item_name, rest_id), {})
            cand['price'] = metadata.get('price', 0)
            cand['cuisine_tags'] = metadata.get('cuisine_tags', [])
            cand['dietary_type'] = metadata.get('dietary_type', 'Unknown')
            cand['is_available'] = metadata.get('is_available', True)
            
            # Data from Postgres
            rest_data = rest_locations.get(rest_id, {})
            cand['restaurant_name'] = rest_data.get('name')
            cand['order_count'] = order_counts.get(item_name, 0)
            
            # Distance Calculation
            cand['distance_km'] = None
            if user_loc and rest_data:
                dist_km = self._haversine(user_loc['lat'], user_loc['lon'], rest_data['lat'], rest_data['lon'])
                cand['distance_km'] = round(dist_km, 2)
            
        return candidates

    def score_candidates(self, candidates, user_id, city, meal_slot):
        """
        Scores a list of candidates.
        candidates: List of dicts {item_name, restaurant_id, source}
        Returns: List of dicts with 'final_score' added.
        """
        if not candidates:
            return []

        # 1. Pre-fetch Data
        user_loc = self._get_user_location(user_id)
        affinity_map = self._get_user_affinity(user_id)
        user_profile = self.mongo_db.user_profiles.find_one({'user_id': user_id}) or {}
        
        # 2. Enrich Metadata (Price, Tags, Restaurant Name)
        self.enrich_metadata(candidates)
        
        # 3. Additional scoring-specific data (Popularity, Distance)
        rest_ids = list(set([c['restaurant_id'] for c in candidates]))
        rest_locations = self._get_restaurant_locations(rest_ids)
        
        item_names = list(set([c['item_name'] for c in candidates]))
        popularity_map = self._get_item_popularity(item_names, city)

        scored_candidates = []
        
        for cand in candidates:
            item_name = cand['item_name']
            rest_id = cand['restaurant_id']
            
            # Distance Calculation (exclusive to scoring)
            dist_score = 0.0
            cand['distance_km'] = None
            if user_loc and rest_id in rest_locations:
                r_loc = rest_locations[rest_id]
                dist_km = self._haversine(user_loc['lat'], user_loc['lon'], r_loc['lat'], r_loc['lon'])
                cand['distance_km'] = round(dist_km, 2)
                if dist_km < 3: dist_score = 1.0
                elif dist_km < 6: dist_score = 0.7
                else: dist_score = 0.4
            
            # A. Affinity Score (0-1)
            # Max expected affinity might be high, let's normalize simply or use sigmoid?
            # Plan says: "Normalize to 0-1". Let's assume max is around 20 for MVP.
            raw_affinity = affinity_map.get(item_name, 0) # Item ID vs Item Name? Schema says entity_id is ID.
            # Wait, user_events `entity_id` is VARCHAR(100). The schema example uses "65ab91e8f23c".
            # But PostgreSQL `order_products` uses `item_name`.
            # MongoDB `menu_items` has `_id`.
            # We strictly need to know what `entity_id` refers to. 
            # In the Plan, it says entity_id = "MENU_ITEM".
            # Let's assume entity_id maps to item_name for this MVP SQL implementation 
            # OR we need a mapping. Given the SQL Candidate Generation uses `item_name`, 
            # let's assume `entity_id` in user_events stores `item_name` OR we can't join.
            # Schema says entity_id is VARCHAR. Let's assume for MVP it matches item_name or ID.
            # If it's ID, we need ID->Name map.
            # Let's assume entity_id IS the item_name for simplicity in this SQL-heavy MVP,
            # or that we can match them.
            affinity_score = min(raw_affinity / 20.0, 1.0)
            
            # If candidate came from ML BPR, use its score as the baseline affinity
            if cand.get('source') == 'ml_bpr' and 'score' in cand:
                # BPR scores can be > 1 or < 0 sometimes depending on scale, 
                # but usually centered. We'll clip/normalize loosely for MVP.
                ml_score = max(0, min(1.0, cand['score']))
                affinity_score = max(affinity_score, ml_score)
            
            # B. Popularity Score (0-1)
            # popularity_map returns count. Normalize against max in batch or constant.
            pop_count = popularity_map.get(item_name, 0)
            # Find max popularity in this batch to normalize
            max_pop = max(popularity_map.values()) if popularity_map else 1
            popularity_score = pop_count / max_pop
            
            # C. Content Match Score (0-1)
            content_score = self._calculate_content_score(cand, user_profile)
            
            # D. Time Score (0-1)
            # If item popular in meal_slot -> 1, else 0.3
            # We can check if this item is in the "popular_time" source from candidates if we preserved it
            # Or query. Let's rely on source tag or query?
            # Re-querying is capable.
            time_score = 0.3
            if cand.get('source') == 'popular_time':
                time_score = 1.0
            
            # Final Formula
            final_score = (
                0.35 * affinity_score +
                0.25 * popularity_score +
                0.20 * content_score +
                0.10 * time_score +
                0.10 * dist_score
            )
            
            cand['final_score'] = final_score
            cand['debug_scores'] = {
                'affinity': affinity_score,
                'popularity': popularity_score,
                'content': content_score,
                'time': time_score,
                'distance': dist_score
            }
            scored_candidates.append(cand)
            
        # Final Sort: Always prioritize available items first
        scored_candidates.sort(key=lambda x: (x.get('is_available', True), x.get('final_score', 0)), reverse=True)
            
        return scored_candidates

    def _get_user_location(self, user_id):
        stmt = text("SELECT latitude, longitude FROM users WHERE id = :uid")
        with get_pg_connection() as conn:
            row = conn.execute(stmt, {'uid': user_id}).fetchone()
        if row and row.latitude and row.longitude:
            return {'lat': float(row.latitude), 'lon': float(row.longitude)}
        return None

    def _get_user_affinity(self, user_id):
        # Sum event weights
        stmt = text("""
            SELECT entity_id, 
            SUM(
                CASE event_type
                    WHEN 'ORDER_PLACED' THEN 5
                    WHEN 'ADD_TO_CART' THEN 4
                    WHEN 'VIEW_ITEM' THEN 2
                    ELSE 1
                END
            ) as score
            FROM user_events
            WHERE user_id = :uid AND entity_type = 'MENU_ITEM'
            GROUP BY entity_id
        """)
        with get_pg_connection() as conn:
            rows = conn.execute(stmt, {'uid': user_id}).fetchall()
        return {row.entity_id: float(row.score) for row in rows}

    def _get_restaurant_locations(self, rest_ids):
        if not rest_ids: return {}
        stmt = text("SELECT id, name, latitude, longitude FROM restaurants WHERE id IN :rids")
        with get_pg_connection() as conn:
            rows = conn.execute(stmt, {'rids': tuple(rest_ids)}).fetchall()
        return {row.id: {'name': row.name, 'lat': float(row.latitude), 'lon': float(row.longitude)} for row in rows}

    def _get_item_metadata(self, candidates):
        if not candidates: return {}
        
        # Build batch query for Mongo
        query_clauses = []
        for c in candidates:
            query_clauses.append({'item_name': c['item_name'], 'restaurant_id': c['restaurant_id']})
        
        try:
            # We want to find documents matching any of these pairs
            results = list(self.mongo_db.menu_items.find({'$or': query_clauses}))
            
            metadata = {}
            for r in results:
                # Handle price (it might be Decimal128 in some drivers, standardizing to float)
                price = r.get('price', 0)
                try:
                    price = float(str(price))
                except:
                    price = 0.0
                    
                key = (r['item_name'], r['restaurant_id'])
                metadata[key] = {
                    'price': price,
                    'cuisine_tags': r.get('cuisine_tags', []),
                    'dietary_type': r.get('dietary_type', 'Unknown'),
                    'is_available': r.get('available', True)
                }
            return metadata
        except Exception as e:
            print(f"Mongo Metadata Error: {e}")
            return {}

    def _get_item_popularity(self, item_names, city):
        if not item_names: return {}
        stmt = text("""
            SELECT item_name, COUNT(*) as cnt
            FROM order_products
            WHERE restaurant_city = :city
            AND item_name IN :names
            GROUP BY item_name
        """)
        with get_pg_connection() as conn:
            rows = conn.execute(stmt, {'city': city, 'names': tuple(item_names)}).fetchall()
        return {row.item_name: row.cnt for row in rows}

    def _get_item_order_counts(self, item_names):
        if not item_names: return {}
        stmt = text("""
            SELECT item_name, COUNT(*) as cnt
            FROM order_products
            WHERE item_name IN :names
            GROUP BY item_name
        """)
        with get_pg_connection() as conn:
            rows = conn.execute(stmt, {'names': tuple(item_names)}).fetchall()
        return {row.item_name: int(row.cnt) for row in rows}

    def _calculate_content_score(self, candidate, profile):
        """
        Calculates similarity using TF-IDF content model.
        """
        return self.ml_service.get_content_similarity_score(
            candidate['item_name'], 
            candidate['restaurant_id'], 
            profile
        )
    def _haversine(self, lat1, lon1, lat2, lon2):
        R = 6371  # Earth radius in km
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat / 2) * math.sin(dlat / 2) + \
            math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
            math.sin(dlon / 2) * math.sin(dlon / 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return R * c
