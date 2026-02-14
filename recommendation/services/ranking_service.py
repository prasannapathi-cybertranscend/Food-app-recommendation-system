import pickle
import os
import pandas as pd
from .ml_service import MLService

MODEL_PATH = "recommendation/ml/reranker_model.pkl"

class RankingService:
    def __init__(self):
        self.model = None
        self.ml_service = MLService()
        self.load_model()

# ... (inside middle)
    def rank_search_results(self, query, user_id, candidates, limit=20):
        """
        Re-ranks search results by combining Text Relevance and Personal Preference (ML BPR).
        """
        if not candidates:
            return []

        # 1. Get Base Personalization from BPR
        bpr_cands = self.ml_service.get_bpr_candidates(user_id, limit=200)
        bpr_map = {f"{c['restaurant_id']}_{c['item_name']}": c['score'] for c in bpr_cands}

        scored_results = []
        for cand in candidates:
            item_name = cand['item_name']
            rest_id = cand['restaurant_id']
            
            # A. Text Relevance Score (0-1)
            relevance = self.ml_service.get_text_relevance_score(query, item_name, rest_id)
            
            # B. Personal Preference Score (0-1)
            # Match item from search results to BPR taste embeddings
            pref_key = f"{rest_id}_{item_name}"
            personal_pref = bpr_map.get(pref_key, 0.1) 
            
            # Final Rank Score = weighted average
            # We prioritize relevance for search! (70% Relevance, 30% Personalization)
            final_rank = (0.7 * relevance) + (0.3 * personal_pref)
            
            cand['final_rank_score'] = final_rank
            scored_results.append(cand)

        # Sort by availability first, then by score
        ranked = sorted(scored_results, key=lambda x: (x.get('is_available', True), x.get('final_rank_score', 0)), reverse=True)
        return ranked[:limit]

    def load_model(self):
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.model = pickle.load(f)
                print("LTR Reranker model loaded successfully.")
            except Exception as e:
                print(f"Error loading Reranker: {e}")

    def rank_candidates(self, scored_candidates, limit=20):
        """
        Ranks candidates using an ML model (if available) or the heuristic final_score.
        """
        if not scored_candidates:
            return []

        if self.model:
            try:
                # Extract features for all candidates
                # Features: ['affinity', 'popularity', 'content', 'time', 'distance']
                feature_list = []
                for cand in scored_candidates:
                    ds = cand.get('debug_scores', {})
                    feature_list.append([
                        ds.get('affinity', 0),
                        ds.get('popularity', 0),
                        ds.get('content', 0.5),
                        ds.get('time', 0.3),
                        ds.get('distance', 0)
                    ])
                
                # Predict probability of "Ordering" (class 1)
                probs = self.model.predict_proba(feature_list)[:, 1]
                
                for i, prob in enumerate(probs):
                    scored_candidates[i]['ml_rank_score'] = float(prob)
                
                # Sort by ML score (with availability priority)
                ranked = sorted(scored_candidates, key=lambda x: (x.get('is_available', True), x.get('ml_rank_score', 0)), reverse=True)
                return ranked[:limit]
            except Exception as e:
                print(f"ML Ranking failed, falling back to heuristic: {e}")

        # Fallback to heuristic sort (with availability priority)
        ranked = sorted(scored_candidates, key=lambda x: (x.get('is_available', True), x.get('final_score', 0)), reverse=True)
        return ranked[:limit]
