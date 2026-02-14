import sys
import os
import time
import json
import random
from datetime import datetime, timedelta

# Add parent dir to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine, text
from pymongo import MongoClient
import requests
from recommendation.config import (
    POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB,
    MONGO_URI, MONGO_DB, SOLR_URL
)

def wait_for_services():
    """Wait for databases to be ready."""
    print("Waiting for services...")
    
    # Wait for Postgres
    pg_url = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    while True:
        try:
            engine = create_engine(pg_url)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            print("PostgreSQL is ready!")
            break
        except Exception as e:
            print(f"Waiting for PostgreSQL... Error: {e}")
            time.sleep(2)

    # Wait for Mongo
    while True:
        try:
            client = MongoClient(MONGO_URI)
            client.admin.command('ping')
            print("MongoDB is ready!")
            break
        except Exception:
            print("Waiting for MongoDB...")
            time.sleep(2)
            
    # Wait for Solr
    while True:
        try:
            requests.get(f"{SOLR_URL}/admin/ping")
            print("Solr is ready!")
            break
        except Exception:
            print("Waiting for Solr...")
            time.sleep(2)

def init_postgres(engine):
    print("Initializing PostgreSQL Schema...")
    with engine.connect() as conn:
        with conn.begin():
            # 1. Users
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(200) NOT NULL,
                    email VARCHAR(255) UNIQUE NOT NULL,
                    city VARCHAR(100) NOT NULL,
                    latitude DECIMAL(10,7),
                    longitude DECIMAL(10,7),
                    prefers_veg BOOLEAN DEFAULT true,
                    prefers_non_veg BOOLEAN DEFAULT true,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """))
            
            # 2. Restaurants
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS restaurants (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(200) NOT NULL,
                    city VARCHAR(100) NOT NULL,
                    subcity VARCHAR(100),
                    average_cost DECIMAL(10,2),
                    cuisines JSONB,
                    rating DECIMAL(3,2),
                    latitude DECIMAL(10,7),
                    longitude DECIMAL(10,7),
                    is_active BOOLEAN DEFAULT true,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """))
            
            # 3. Orders
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS orders (
                    id SERIAL PRIMARY KEY,
                    user_id INT REFERENCES users(id),
                    total DECIMAL(10,2),
                    meal_slot VARCHAR(20),
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """))
            
            # 4. Order Products (Denormalized)
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS order_products (
                    id SERIAL PRIMARY KEY,
                    user_id INT REFERENCES users(id),
                    order_id INT REFERENCES orders(id),
                    restaurant_id INT REFERENCES restaurants(id),
                    restaurant_city VARCHAR(100),
                    item_name VARCHAR(200),
                    category VARCHAR(200),
                    price DECIMAL(10,2),
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """))
            
            # 5. User Events
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS user_events (
                    id BIGSERIAL PRIMARY KEY,
                    user_id INT,
                    event_type VARCHAR(50),
                    entity_type VARCHAR(50),
                    entity_id VARCHAR(100),
                    restaurant_id INT,
                    timestamp TIMESTAMP DEFAULT NOW()
                );
            """))
    print("PostgreSQL Schema created.")

def seed_postgres(engine):
    print("Cleaning and Seeding PostgreSQL Data...")
    
    with engine.begin() as conn:
        # Clear existing data to ensure clean state
        conn.execute(text("TRUNCATE order_products, user_events, orders, restaurants, users RESTART IDENTITY CASCADE"))

        # Create Users
        conn.execute(text("""
            INSERT INTO users (name, email, city, latitude, longitude, prefers_veg, prefers_non_veg) VALUES 
            ('Alice', 'alice@example.com', 'Mumbai', 19.0760, 72.8777, false, true),
            ('Bob', 'bob@example.com', 'Mumbai', 19.0800, 72.8800, true, false),
            ('Charlie', 'charlie@example.com', 'Mumbai', 19.1000, 72.9000, false, true),
            ('David', 'david@example.com', 'Bangalore', 12.9716, 77.5946, true, true),
            ('Eve', 'eve@example.com', 'Delhi', 28.6139, 77.2090, false, true)
        """))
        
        # Create Restaurants
        conn.execute(text("""
            INSERT INTO restaurants (name, city, subcity, average_cost, cuisines, rating, latitude, longitude) VALUES 
            ('Royal Indian', 'Mumbai', 'Andheri', 500, '["Indian", "Mughlai"]', 4.5, 19.0760, 72.8777),
            ('Pizza Palace', 'Mumbai', 'Bandra', 800, '["Italian", "Pizza"]', 4.2, 19.0820, 72.8820),
            ('Dragon Wok', 'Mumbai', 'Powai', 600, '["Chinese", "Asian"]', 4.1, 19.1200, 72.9100),
            ('Sushi Spot', 'Mumbai', 'Colaba', 1200, '["Japanese", "Seafood"]', 4.8, 18.9220, 72.8330),
            ('Healthy Bites', 'Bangalore', 'Indiranagar', 400, '["Healthy", "Salads"]', 4.4, 12.9780, 77.6400),
            ('Taco Town', 'Delhi', 'Connaught Place', 350, '["Mexican", "Fast Food"]', 4.0, 28.6300, 77.2200),
            ('Bagel Boy', 'Chennai', 'Adyar', 300, '["Bakery", "Breakfast"]', 4.3, 13.0060, 80.2500)
        """))

        # Create Orders & Events for Signals
        # 1. Alice (Mumbai) - Loves Indian
        # Order 1 (Dinner): Butter Chicken + Garlic Naan (Common pair)
        conn.execute(text("INSERT INTO orders (user_id, total, meal_slot, created_at) VALUES (1, 650, 'dinner', NOW() - INTERVAL '2 days')"))
        conn.execute(text("""
            INSERT INTO order_products (user_id, order_id, restaurant_id, restaurant_city, item_name, category, price) VALUES 
            (1, 1, 1, 'Mumbai', 'Butter Chicken', 'Main Course', 450),
            (1, 1, 1, 'Mumbai', 'Garlic Naan', 'Breads', 200)
        """))
        
        # 2. Charlie (Mumbai) - Similar to Alice, orders Butter Chicken
        conn.execute(text("INSERT INTO orders (user_id, total, meal_slot, created_at) VALUES (3, 450, 'dinner', NOW() - INTERVAL '1 days')"))
        conn.execute(text("""
            INSERT INTO order_products (user_id, order_id, restaurant_id, restaurant_city, item_name, category, price) VALUES 
            (3, 2, 1, 'Mumbai', 'Butter Chicken', 'Main Course', 450)
        """))

        # 3. Bob (Mumbai) - Loves Veg Italian
        conn.execute(text("INSERT INTO orders (user_id, total, meal_slot, created_at) VALUES (2, 550, 'lunch', NOW() - INTERVAL '3 days')"))
        conn.execute(text("""
            INSERT INTO order_products (user_id, order_id, restaurant_id, restaurant_city, item_name, category, price) VALUES 
            (2, 3, 2, 'Mumbai', 'Margherita Pizza', 'Main Course', 550)
        """))

        # 4. David (Bangalore) - Cold start user (No orders yet)
        
        # 5. Eve (Delhi) - Orders Tacos
        conn.execute(text("INSERT INTO orders (user_id, total, meal_slot, created_at) VALUES (5, 350, 'lunch', NOW())"))
        conn.execute(text("""
            INSERT INTO order_products (user_id, order_id, restaurant_id, restaurant_city, item_name, category, price) VALUES 
            (5, 4, 6, 'Delhi', 'Chicken Tacos', 'Main Course', 350)
        """))

        # User Events (Affinity)
        conn.execute(text("""
            INSERT INTO user_events (user_id, event_type, entity_type, entity_id, restaurant_id) VALUES 
            (1, 'VIEW_ITEM', 'MENU_ITEM', 'Paneer Tikka', 1),
            (1, 'ADD_TO_CART', 'MENU_ITEM', 'Paneer Tikka', 1),
            (2, 'VIEW_ITEM', 'MENU_ITEM', 'Pasta Alfredo', 2),
            (3, 'VIEW_ITEM', 'MENU_ITEM', 'Spring Rolls', 3),
            (4, 'VIEW_ITEM', 'MENU_ITEM', 'Quinoa Salad', 5)
        """))
            
    print("PostgreSQL Data seeded.")

def init_mongo(db):
    print("Initializing MongoDB...")
    db.user_profiles.delete_many({})
    db.menu_items.delete_many({})
    
    # 1. User Taste Profiles
    db.user_profiles.insert_many([
        {
            "user_id": 1,
            "top_cuisines": [{"cuisine": "Indian", "score": 0.95}, {"cuisine": "Mughlai", "score": 0.8}],
            "avg_price_range": {"min": 300, "max": 800},
            "prefers_veg": False
        },
        {
            "user_id": 2,
            "top_cuisines": [{"cuisine": "Italian", "score": 0.9}, {"cuisine": "Pizza", "score": 0.85}],
            "avg_price_range": {"min": 400, "max": 1000},
            "prefers_veg": True
        },
        {
            "user_id": 4,
            "top_cuisines": [{"cuisine": "Healthy", "score": 0.9}],
            "avg_price_range": {"min": 200, "max": 500},
            "prefers_veg": True
        }
    ])
    
    # 2. Menu Items
    menu_data = [
        {"restaurant_id": 1, "item_name": "Butter Chicken", "price": 450, "cuisine_tags": ["Indian", "Mughlai"], "dietary_type": "Non-Veg", "category": "Main Course", "available": True},
        {"restaurant_id": 1, "item_name": "Garlic Naan", "price": 200, "cuisine_tags": ["Indian"], "dietary_type": "Veg", "category": "Breads", "available": True},
        {"restaurant_id": 1, "item_name": "Paneer Tikka", "price": 350, "cuisine_tags": ["Indian"], "dietary_type": "Veg", "category": "Starters", "available": True},
        {"restaurant_id": 2, "item_name": "Margherita Pizza", "price": 550, "cuisine_tags": ["Italian", "Pizza"], "dietary_type": "Veg", "category": "Main Course", "available": True},
        {"restaurant_id": 2, "item_name": "Pasta Alfredo", "price": 450, "cuisine_tags": ["Italian"], "dietary_type": "Veg", "category": "Main Course", "available": True},
        {"restaurant_id": 3, "item_name": "Spring Rolls", "price": 250, "cuisine_tags": ["Chinese"], "dietary_type": "Veg", "category": "Starters", "available": True},
        {"restaurant_id": 3, "item_name": "Kung Pao Chicken", "price": 400, "cuisine_tags": ["Chinese"], "dietary_type": "Non-Veg", "category": "Main Course", "available": True},
        {"restaurant_id": 5, "item_name": "Quinoa Salad", "price": 350, "cuisine_tags": ["Healthy"], "dietary_type": "Veg", "category": "Salads", "available": True},
        {"restaurant_id": 6, "item_name": "Chicken Tacos", "price": 350, "cuisine_tags": ["Mexican"], "dietary_type": "Non-Veg", "category": "Main Course", "available": True}
    ]
    db.menu_items.insert_many(menu_data)
    print("MongoDB seeded.")

def init_solr():
    print("Initializing Solr...")
    # Clear Solr first
    try:
        requests.post(f"{SOLR_URL}/update?commit=true", json={"delete": {"query": "*:*"}}, headers={"Content-Type": "application/json"})
    except:
        pass

    docs = [
        {"id": "1_1", "restaurant_id": 1, "item_name": "Butter Chicken", "cuisine_tags": ["Indian", "Mughlai"], "price": 450, "available": True},
        {"id": "1_2", "restaurant_id": 1, "item_name": "Garlic Naan", "cuisine_tags": ["Indian"], "price": 200, "available": True},
        {"id": "1_3", "restaurant_id": 1, "item_name": "Paneer Tikka", "cuisine_tags": ["Indian"], "price": 350, "available": True},
        {"id": "2_1", "restaurant_id": 2, "item_name": "Margherita Pizza", "cuisine_tags": ["Italian", "Pizza"], "price": 550, "available": True},
        {"id": "2_2", "restaurant_id": 2, "item_name": "Pasta Alfredo", "cuisine_tags": ["Italian"], "price": 450, "available": True},
        {"id": "3_1", "restaurant_id": 3, "item_name": "Spring Rolls", "cuisine_tags": ["Chinese"], "price": 250, "available": True},
        {"id": "5_1", "restaurant_id": 5, "item_name": "Quinoa Salad", "cuisine_tags": ["Healthy"], "price": 350, "available": True},
        {"id": "6_1", "restaurant_id": 6, "item_name": "Chicken Tacos", "cuisine_tags": ["Mexican"], "price": 350, "available": True}
    ]
    
    try:
        url = f"{SOLR_URL}/update?commit=true"
        headers = {"Content-Type": "application/json"}
        res = requests.post(url, json=docs, headers=headers)
        if res.status_code == 200:
            print("Solr documents indexed.")
        else:
            print(f"Solr index failed: {res.text}")
    except Exception as e:
        print(f"Solr init failed: {e}")

if __name__ == "__main__":
    wait_for_services()
    
    # Postgres
    pg_url = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    pg_engine = create_engine(pg_url)
    init_postgres(pg_engine)
    seed_postgres(pg_engine)
    
    # Mongo
    mongo_client = MongoClient(MONGO_URI)
    init_mongo(mongo_client[MONGO_DB])
    
    # Solr
    init_solr()
    
    print("\n✅ System initialized with rich test data successfully!")
