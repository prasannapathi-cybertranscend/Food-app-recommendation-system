import pandas as pd
import numpy as np
import pickle
import os
import sys
from sqlalchemy import text
from sklearn.ensemble import RandomForestClassifier

# Add parent dir to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recommendation.config import get_pg_connection
from recommendation.services.scoring_service import ScoringService
from recommendation.services.candidate_service import CandidateService

MODEL_PATH = "recommendation/ml/reranker_model.pkl"

def train_reranker():
    print("Generating training data for Reranker...")
    
    # We'll use ScoringService to generate features for historical interactions
    scoring_service = ScoringService()
    candidate_service = CandidateService()
    
    # 1. Fetch "Positive" samples (Actual Orders)
    query_pos = text("""
        SELECT op.user_id, op.item_name, op.restaurant_id, op.created_at, op.restaurant_city as city, o.meal_slot
        FROM order_products op
        JOIN orders o ON o.id = op.order_id
        LIMIT 500
    """)
    
    with get_pg_connection() as conn:
        pos_df = pd.read_sql(query_pos, conn)
        
    training_data = []
    
    print(f"Processing {len(pos_df)} positive samples...")
    for _, row in pos_df.iterrows():
        # For each order, we simulate what the "scores" were at that time
        # This is strictly an approximation for MVP
        cand = {
            'item_name': row['item_name'],
            'restaurant_id': row['restaurant_id'],
            'source': 'historical'
        }
        
        # Get ML and heuristic scores
        scored = scoring_service.score_candidates([cand], row['user_id'], row['city'], row['meal_slot'])[0]
        
        features = scored['debug_scores']
        features['label'] = 1 # Positive
        training_data.append(features)

        # 2. Fetch "Negative" samples (Items in the same city/slot NOT ordered)
        # We'll pick random popular items that weren't the one ordered
        neg_candidates = candidate_service._get_popular_candidates(row['city'], row['meal_slot'])
        neg_samples = [c for c in neg_candidates if c['item_name'] != row['item_name']][:2]
        
        if neg_samples:
            scored_negs = scoring_service.score_candidates(neg_samples, row['user_id'], row['city'], row['meal_slot'])
            for s in scored_negs:
                neg_feat = s['debug_scores']
                neg_feat['label'] = 0 # Negative
                training_data.append(neg_feat)

    if not training_data:
        print("Not enough data to train reranker.")
        return

    df = pd.DataFrame(training_data)
    X = df[['affinity', 'popularity', 'content', 'time', 'distance']]
    y = df['label']

    print(f"Training RandomForest Reranker with {len(df)} samples...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5)
    model.fit(X, y)

    print(f"Saving Reranker to {MODEL_PATH}...")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    
    print("Reranker Training Complete.")

if __name__ == "__main__":
    train_reranker()
