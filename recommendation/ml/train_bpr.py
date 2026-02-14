import pandas as pd
import numpy as np
from sqlalchemy import text
from scipy.sparse import csr_matrix
import pickle
import os
import sys
import random

# Add parent dir to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recommendation.config import get_pg_connection, get_mongo_db
from recommendation.ml.models import SimpleBPR
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL_PATH = "recommendation/ml/bpr_model.pkl"
MAPPING_PATH = "recommendation/ml/mappings.pkl"
TFIDF_PATH = "recommendation/ml/tfidf_model.pkl"

def train_content_model():
    print("Fetching menu items from MongoDB for Content-ML...")
    db = get_mongo_db()
    items = list(db.menu_items.find({}, {"item_name": 1, "cuisine_tags": 1, "restaurant_id": 1}))
    
    if not items:
        print("No menu items found in MongoDB.")
        return

    # Combine name and cuisines for a "rich" document
    documents = []
    item_keys = []
    for it in items:
        tags = " ".join(it.get('cuisine_tags', []))
        text = f"{it['item_name']} {tags}".lower()
        documents.append(text)
        item_keys.append(f"{it['item_name']}|{it['restaurant_id']}")

    print(f"Training TF-IDF on {len(documents)} items...")
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(documents)

    print(f"Saving Content Model to {TFIDF_PATH}...")
    with open(TFIDF_PATH, "wb") as f:
        pickle.dump({
            'vectorizer': tfidf,
            'matrix': tfidf_matrix,
            'item_keys': item_keys
        }, f)

def train_model():
    print("Fetching interaction data from PostgreSQL...")
    # We use entity_id as item_name for user_events
    query = text("""
        SELECT user_id, entity_id as item_name, restaurant_id,
        SUM(
            CASE event_type
                WHEN 'ORDER_PLACED' THEN 5
                WHEN 'ADD_TO_CART' THEN 3
                WHEN 'VIEW_ITEM' THEN 1
                ELSE 1
            END
        ) as weight
        FROM user_events
        WHERE entity_type = 'MENU_ITEM'
        GROUP BY user_id, entity_id, restaurant_id
        UNION ALL
        SELECT user_id, item_name, restaurant_id, 5 as weight
        FROM order_products
        GROUP BY user_id, item_name, restaurant_id
    """)
    
    with get_pg_connection() as conn:
        df = pd.read_sql(query, conn)

    if df.empty:
        print("No interaction data found. Training aborted.")
        return

    # Create composite item key: "item_name|restaurant_id"
    # Ensure restaurant_id is not null if possible, or handle it
    df['item_key'] = df['item_name'].astype(str) + "|" + df['restaurant_id'].fillna(0).astype(int).astype(str)

    # Create mappings
    df['user_id'] = df['user_id'].astype("category")
    df['item_key'] = df['item_key'].astype("category")
    
    user_map = dict(enumerate(df['user_id'].cat.categories))
    item_map = dict(enumerate(df['item_key'].cat.categories))
    
    user_inv_map = {v: k for k, v in user_map.items()}
    item_inv_map = {v: k for k, v in item_map.items()}

    # Convert interactions to indices
    # For BPR, we sample from positive interactions. Weights can be used to sample more often.
    # We'll create a list of interactions where more weight means more occurrences for sampling.
    interactions = []
    for _, row in df.iterrows():
        u_idx = user_inv_map[row['user_id']]
        i_idx = item_inv_map[row['item_key']]
        w = int(row['weight'])
        for _ in range(w):
            interactions.append((u_idx, i_idx))
    
    print(f"Training Pure-Python BPR model with {len(interactions)} weighted samples...")
    n_users = len(user_map)
    n_items = len(item_map)
    
    model = SimpleBPR(n_users, n_items, factors=32)
    model.fit(interactions, iterations=15)

    print(f"Saving model to {MODEL_PATH}...")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
        
    with open(MAPPING_PATH, "wb") as f:
        pickle.dump({'user_map': user_map, 'item_map': item_map, 'user_inv_map': user_inv_map, 'item_inv_map': item_inv_map}, f)

    print("BPR Model Training Complete.")

if __name__ == "__main__":
    train_content_model()
    train_model()
