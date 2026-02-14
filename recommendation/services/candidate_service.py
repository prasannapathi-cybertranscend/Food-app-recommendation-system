from sqlalchemy import text
from ..config import get_pg_connection, get_mongo_db, SOLR_URL
import requests
from .ml_service import MLService

class CandidateService:
    def __init__(self):
        self.mongo_db = get_mongo_db()
        self.ml_service = MLService()

    def get_candidates(self, user_id, city, meal_slot):
        """
        Aggregates candidates from all sources.
        Returns a list of candidate dictionaries: [{item_name, restaurant_id, source}]
        """
        candidates = []
        
        # 1. Popular Items (Fallback/Cold Start)
        candidates.extend(self._get_popular_candidates(city, meal_slot))
        
        # 2. ML-Based Collaborative Filtering (BPR)
        # Replacing old SQL-based User CF and Item CF
        candidates.extend(self.ml_service.get_bpr_candidates(user_id, city=city))
        
        # 3. Content-Based (Solr)
        candidates.extend(self._get_content_candidates(user_id))
        
        # Deduplicate (by item_name + restaurant_id)
        unique_candidates = {}
        for cand in candidates:
            # Create a unique key
            key = (cand['item_name'], cand['restaurant_id'])
            if key not in unique_candidates:
                unique_candidates[key] = cand
        
        # Return top 300 (just in case)
        return list(unique_candidates.values())[:300]

    def _get_popular_candidates(self, city, meal_slot):
        # A. Popular Items Query
        query_general = text("""
            SELECT item_name, restaurant_id
            FROM order_products
            WHERE restaurant_city = :city
            AND created_at > NOW() - INTERVAL '7 days'
            GROUP BY item_name, restaurant_id
            ORDER BY COUNT(*) DESC
            LIMIT 100
        """)
        
        # Time-aware popularity (using orders table)
        query_time = text("""
            SELECT op.item_name, op.restaurant_id
            FROM order_products op
            JOIN orders o ON o.id = op.order_id
            WHERE o.meal_slot = :meal_slot
            AND o.created_at > NOW() - INTERVAL '14 days'
            GROUP BY op.item_name, op.restaurant_id
            ORDER BY COUNT(*) DESC
            LIMIT 50
        """)
        
        with get_pg_connection() as conn:
            res_general = conn.execute(query_general, {'city': city}).fetchall()
            res_time = conn.execute(query_time, {'meal_slot': meal_slot}).fetchall()
        
        candidates = []
        for row in res_general:
            candidates.append({'item_name': row.item_name, 'restaurant_id': row.restaurant_id, 'source': 'popular'})
        for row in res_time:
            candidates.append({'item_name': row.item_name, 'restaurant_id': row.restaurant_id, 'source': 'popular_time'})
            
        return candidates

    def _get_user_cf_candidates(self, user_id):
        # B. User-Based CF
        # Step 1: Find similar users
        query_similar_users = text("""
            SELECT DISTINCT op2.user_id
            FROM order_products op1
            JOIN order_products op2 ON op1.item_name = op2.item_name
            WHERE op1.user_id = :user_id
            AND op2.user_id != :user_id
            LIMIT 50
        """)
        
        with get_pg_connection() as conn:
            similar_users = [row.user_id for row in conn.execute(query_similar_users, {'user_id': user_id}).fetchall()]
            
            if not similar_users:
                return []

            # Step 2: Fetch their top items
            query_items = text("""
                SELECT item_name, restaurant_id
                FROM order_products
                WHERE user_id IN :similar_users
                GROUP BY item_name, restaurant_id
                ORDER BY COUNT(*) DESC
                LIMIT 100
            """)
            
            res = conn.execute(query_items, {'similar_users': tuple(similar_users)}).fetchall()
        return [{'item_name': row.item_name, 'restaurant_id': row.restaurant_id, 'source': 'user_cf'} for row in res]

    def _get_item_cf_candidates(self, user_id):
        # C. Item-Based CF
        query = text("""
            SELECT op2.item_name, op2.restaurant_id, COUNT(*) AS co_count
            FROM order_products op1
            JOIN order_products op2 ON op1.order_id = op2.order_id
            WHERE op1.item_name IN (
                SELECT DISTINCT item_name FROM order_products WHERE user_id = :user_id
            )
            AND op2.item_name NOT IN (
                SELECT DISTINCT item_name FROM order_products WHERE user_id = :user_id
            )
            GROUP BY op2.item_name, op2.restaurant_id
            ORDER BY co_count DESC
            LIMIT 100
        """)
        
        with get_pg_connection() as conn:
            res = conn.execute(query, {'user_id': user_id}).fetchall()
        return [{'item_name': row.item_name, 'restaurant_id': row.restaurant_id, 'source': 'item_cf'} for row in res]

    def _get_content_candidates(self, user_id):
        # D. Content-Based (Solr)
        # Fetch User Taste Profile from Mongo
        profile = self.mongo_db.user_profiles.find_one({'user_id': user_id})
        
        if not profile:
            return []
            
        # Construct Solr Query
        # Example: cuisine_tags:(Indian OR Chinese) AND price:[150 TO 300] AND dietary_type:Non-Veg
        
        top_cuisines = [c['cuisine'] for c in profile.get('top_cuisines', [])]
        avg_price = profile.get('avg_price_range', {})
        min_p = avg_price.get('min', 0)
        max_p = avg_price.get('max', 1000)
        
        # Assuming dietary pref is stored or inferred. Let's use taste profile or verify fields
        # In schema: 'prefers_veg', 'prefers_non_veg' in USERS table.
        # But here we are using MongoDB profile. Let's stick to simple constructing.
        
        q_parts = []
        if top_cuisines:
            c_str = " OR ".join(top_cuisines)
            q_parts.append(f"cuisine_tags:({c_str})")
            
        q_parts.append(f"price:[{min_p} TO {max_p}]")
        q_parts.append("available:true")
        
        solr_query = " AND ".join(q_parts)
        
        try:
            params = {
                'q': solr_query,
                'rows': 100,
                'wt': 'json'
            }
            # Note: This requires SOLR to be running. We'll wrap in try/except for safety in dev env.
            resp = requests.get(f"{SOLR_URL}/select", params=params, timeout=2)
            if resp.status_code == 200:
                docs = resp.json().get('response', {}).get('docs', [])
                candidates = []
                for doc in docs:
                    item_name = doc.get('item_name')
                    rest_id = doc.get('restaurant_id')
                    
                    # Solr often returns values as lists for multi-valued fields or by default in some configs
                    if isinstance(item_name, list) and item_name:
                        item_name = item_name[0]
                    if isinstance(rest_id, list) and rest_id:
                        rest_id = rest_id[0]
                        
                    candidates.append({
                        'item_name': item_name, 
                        'restaurant_id': rest_id,
                        'source': 'content_solr'
                    })
                print("Content-Based Candidates: ", candidates)
                return candidates

        except Exception as e:
            print(f"Solr Error: {e}")
            return []
            
    def get_restaurant_personalized_items(self, user_id, restaurant_id):
        """
        Returns personalized recommendations within a specific restaurant.
        """
        # 1. Fetch all items for this restaurant from Mongo
        items = list(self.mongo_db.menu_items.find({'restaurant_id': restaurant_id}, {'item_name': 1, 'restaurant_id': 1}))
        
        if not items:
            return self.get_restaurant_popular_items(restaurant_id)

        # 2. Score them using ML Service (BPR)
        # We'll get BPR scores for these specific items
        # To do this efficiently, we can just use ml_service.get_bpr_candidates 
        # but it returns top N globally. 
        # Better: Add a method to MLService to score specific items or just reuse popular for now 
        # and boost if user ordered it. 
        # Let's use BPR candidates to filter or just use historical signals.
        
        ml_candidates = self.ml_service.get_bpr_candidates(user_id, limit=200)
        # Filter for this restaurant
        personalized = [c for c in ml_candidates if c['restaurant_id'] == restaurant_id]
        
        if not personalized:
            # Fallback to popular but maybe user hasn't ordered from here but likes Similar Items
            return self.get_restaurant_popular_items(restaurant_id)
            
        return personalized

    def get_restaurant_popular_items(self, restaurant_id):
        query = text("""
            SELECT item_name, COUNT(*) as cnt
            FROM order_products
            WHERE restaurant_id = :rid
            GROUP BY item_name
            ORDER BY cnt DESC
            LIMIT 20
        """)
        with get_pg_connection() as conn:
            res = conn.execute(query, {'rid': restaurant_id}).fetchall()
        return [{'item_name': row.item_name, 'restaurant_id': restaurant_id, 'source': 'restaurant_popular', 'score': 0.8} for row in res]

    def get_similar_items(self, item_name, city=None, restaurant_id=None):
        return self.ml_service.get_similar_items(item_name, city=city, restaurant_id=restaurant_id)
        
    def get_popular_items_api(self, city, meal_slot=None):
        return self._get_popular_candidates(city, meal_slot if meal_slot else "")
