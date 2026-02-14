import pickle
import os
import numpy as np
from ..ml.models import SimpleBPR
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = "recommendation/ml/bpr_model.pkl"
MAPPING_PATH = "recommendation/ml/mappings.pkl"
TFIDF_PATH = "recommendation/ml/tfidf_model.pkl"

class MLService:
    def __init__(self):
        self.model = None
        self.mappings = None
        self.tfidf = None
        self.load_model()

    def load_model(self):
        # Load BPR
        if os.path.exists(MODEL_PATH) and os.path.exists(MAPPING_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.model = pickle.load(f)
                with open(MAPPING_PATH, "rb") as f:
                    self.mappings = pickle.load(f)
                print("BPR Model loaded successfully.")
            except Exception as e:
                print(f"Error loading BPR model: {e}")

        # Load TF-IDF Content Model
        if os.path.exists(TFIDF_PATH):
            try:
                with open(TFIDF_PATH, "rb") as f:
                    self.tfidf = pickle.load(f)
                print("TF-IDF Content Model loaded successfully.")
            except Exception as e:
                print(f"Error loading TF-IDF model: {e}")

    def get_content_similarity_score(self, item_name, restaurant_id, profile):
        """
        Calculates similarity between item attributes and user profile using TF-IDF.
        """
        if not self.tfidf or not profile:
            return 0.5

        try:
            vectorizer = self.tfidf['vectorizer']
            matrix = self.tfidf['matrix']
            item_keys = self.tfidf['item_keys']

            target_key = f"{item_name}|{restaurant_id}"
            if target_key not in item_keys:
                return 0.5
            
            idx = item_keys.index(target_key)
            item_vector = matrix[idx]

            # Vectorize user profile cuisines
            top_cuisines = [c['cuisine'] for c in profile.get('top_cuisines', [])]
            if not top_cuisines:
                return 0.5
                
            user_text = " ".join(top_cuisines).lower()
            user_vector = vectorizer.transform([user_text])

            # Cosine similarity
            sim = cosine_similarity(item_vector, user_vector)[0][0]
            return float(sim)
        except:
            return 0.5

    def get_text_relevance_score(self, query, item_name, restaurant_id):
        """
        Calculates semantic similarity between a search query and an item.
        """
        if not self.tfidf or not query:
            return 0.5

        try:
            vectorizer = self.tfidf['vectorizer']
            matrix = self.tfidf['matrix']
            item_keys = self.tfidf['item_keys']

            target_key = f"{item_name}|{restaurant_id}"
            if target_key not in item_keys:
                # Fallback to direct string matching if vector not found for this combo
                if query.lower() in item_name.lower(): return 0.8
                return 0.1
            
            idx = item_keys.index(target_key)
            item_vector = matrix[idx]

            # Vectorize the search query
            query_vector = vectorizer.transform([query.lower()])

            # Cosine similarity
            sim = cosine_similarity(item_vector, query_vector)[0][0]
            
            # Boost if there is an exact keyword match
            if query.lower() in item_name.lower():
                sim = max(sim, 0.9)
                
            return float(sim)
        except:
            return 0.1

    def _get_city_restaurants(self, city):
        """Helper to get restaurant IDs for a city."""
        if not city: return None
        from ..config import get_pg_connection
        from sqlalchemy import text
        stmt = text("SELECT id FROM restaurants WHERE city = :city")
        with get_pg_connection() as conn:
            rows = conn.execute(stmt, {'city': city}).fetchall()
            return set([row.id for row in rows])

    def get_bpr_candidates(self, user_id, city=None, limit=50):
        if not self.model or not self.mappings:
            return []

        user_inv_map = self.mappings['user_inv_map']
        item_map = self.mappings['item_map']

        if user_id not in user_inv_map:
            return []

        # Use helper for city filtering
        allowed_rest_ids = self._get_city_restaurants(city)

        user_idx = user_inv_map[user_id]
        
        # Recommendations for user using SimpleBPR API
        # If we have a city filter, we should ask for more candidates initially to ensure we find enough for the city
        fetch_n = limit * 4 if city else limit
        ids, scores = self.model.recommend(user_idx, N=fetch_n)
        
        candidates = []
        for i, score in zip(ids, scores):
            item_key = item_map[i]
            try:
                item_name, rest_id_str = item_key.split("|")
                rest_id = int(rest_id_str)
                
                # Apply city filter
                if allowed_rest_ids is not None and rest_id not in allowed_rest_ids:
                    continue
                
                # Normalize BPR dot product to 0-1 range using sigmoid
                normalized_score = 1 / (1 + np.exp(-score))
                    
                candidates.append({
                    'item_name': item_name,
                    'restaurant_id': rest_id,
                    'score': float(round(normalized_score, 4)),
                    'source': 'ml_bpr'
                })
                
                if len(candidates) >= limit:
                    break
            except ValueError:
                continue
            
        return candidates

    def get_similar_items(self, item_name, city=None, restaurant_id=None, limit=10):
        if not self.model or not self.mappings:
            return []

        item_inv_map = self.mappings['item_inv_map']
        item_map = self.mappings['item_map']

        matching_keys = [k for k in item_inv_map.keys() if k.startswith(item_name + "|")]
        if not matching_keys:
            return []

        item_key = matching_keys[0]
        item_idx = item_inv_map[item_key]
        
        # If city is provided, we need to filter
        allowed_rest_ids = self._get_city_restaurants(city) if city else None
        
        # Fetch more candidates if filtering is active
        fetch_limit = limit * 10 if (city or restaurant_id) else limit
        ids, scores = self.model.similar_items(item_idx, N=fetch_limit)
        
        candidates = []
        for i, score in zip(ids, scores):
            target_key = item_map[i]
            if target_key == item_key: continue
            try:
                target_name, rest_id_str = target_key.split("|")
                rest_id = int(rest_id_str)
                
                # Contextual Filters
                if allowed_rest_ids is not None and rest_id not in allowed_rest_ids:
                    continue
                if restaurant_id and rest_id != restaurant_id:
                    continue
                
                # Normalize Cosine Similarity (-1 to 1) to (0 to 1) 
                # Formula: (x + 1) / 2
                norm_sim = (score + 1) / 2.0
                
                candidates.append({
                    'item_name': target_name,
                    'restaurant_id': rest_id,
                    'score': float(round(norm_sim, 4)),
                    'source': 'ml_bpr_similar'
                })
                
                if len(candidates) >= limit:
                    break
            except ValueError:
                continue
        return candidates
