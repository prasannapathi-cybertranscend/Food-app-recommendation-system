from fastapi import FastAPI, HTTPException, Query, Body
from datetime import datetime
import uuid
from typing import List, Optional

from .services.candidate_service import CandidateService
from .services.scoring_service import ScoringService
from .services.ranking_service import RankingService
from .services.redis_service import RedisCacheService
from .config import get_pg_connection
from .schemas import (
    HomeRecommendationsResponse, RestaurantRecommendationsResponse,
    ItemRecommendationsResponse, PopularRecommendationsResponse,
    InternalRerankRequest, InternalRerankResponse, Context, Item, ErrorResponse
)
from sqlalchemy import text
import uvicorn
import os

app = FastAPI(
    title="Food App Recommendation Service", 
    version="1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Initialize Services
candidate_service = CandidateService()
scoring_service = ScoringService()
ranking_service = RankingService()
cache_service = RedisCacheService()

def get_current_meal_slot():
    hour = datetime.now().hour
    if 6 <= hour < 11: return "breakfast"
    if 11 <= hour < 16: return "lunch"
    if 16 <= hour < 19: return "snacks"
    if 19 <= hour < 23: return "dinner"
    return "late_night"

def get_user_city(user_id):
    conn = get_pg_connection()
    try:
        row = conn.execute(text("SELECT city FROM users WHERE id = :uid"), {'uid': user_id}).fetchone()
        return row.city if row else "Mumbai" # Default
    finally:
        conn.close()

def generate_item_id(item_name, restaurant_id):
    # For MVP, we don't have UUIDs in DB for items, but API calls for one.
    # We'll hash or just return name for now, but contract says string ID.
    return f"{restaurant_id}_{item_name.replace(' ', '_')}"

def map_to_item_schema(cand, score=None):
    # Enrich simple candidate dict to full Schema Item
    # For MVP, keeping additional metadata empty if not fetched
    item_id = generate_item_id(cand['item_name'], cand['restaurant_id'])
    
    badges = []
    if cand.get('source') == 'popular': badges.append("Popular")
    if cand.get('source') == 'frequently_bought_together': badges.append("Frequently Bought Together")
    if score and score > 0.8: badges.append("Recommended")

    return Item(
        item_id=item_id,
        item_name=cand['item_name'],
        restaurant_id=cand['restaurant_id'],
        restaurant_name=cand.get('restaurant_name'),
        score=float(round(score, 2)) if score else None,
        badges=badges,
        reason=cand.get('source'),
        price=cand.get('price', 0),
        dietary_type=cand.get('dietary_type', 'Unknown'),
        cuisine_tags=cand.get('cuisine_tags', []),
        distance_km=cand.get('distance_km'),
        is_available=cand.get('is_available', True),
        order_count=cand.get('order_count', 0)
    )


# 1️⃣ Home Page Recommendations
@app.get("/api/v1/recommendations/home", response_model=HomeRecommendationsResponse)
def get_home_recommendations(
    user_id: int, 
    limit: int = 20,
    meal_slot: Optional[str] = None
):
    try:
        if not meal_slot:
            meal_slot = get_current_meal_slot()
        
        # Check Cache
        cached = cache_service.get_recommendations(user_id, meal_slot)
        if cached:
            # We assume cached data matches schema logic or we wrap it
            # For simplicity, if cache structure matches response structure
            # returning it might bypass validation if not careful.
            # Let's assume we proceed to Generate if cache empty for now.
            # Or parse cache.
            pass
            
        city = get_user_city(user_id)
        
        candidates = candidate_service.get_candidates(user_id, city, meal_slot)
        
        if not candidates:
             return HomeRecommendationsResponse(
                 context=Context(user_id=user_id, city=city, meal_slot=meal_slot, generated_at=datetime.now(), source="no_data"),
                 items=[]
             )
             
        scored = scoring_service.score_candidates(candidates, user_id, city, meal_slot)
        ranked = ranking_service.rank_candidates(scored, limit)
        
        items = []
        for cand in ranked:
            items.append(map_to_item_schema(cand, cand.get('final_score')))
            
        response = HomeRecommendationsResponse(
            context=Context(
                user_id=user_id, 
                city=city, 
                meal_slot=meal_slot, 
                generated_at=datetime.now(), 
                source="personalized"
            ),
            items=items
        )
        
        # cache_service.set_recommendations(user_id, meal_slot, response.dict()) # Cache the full response dict
        return response

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Recommendation engine failed")


# 2️⃣ Restaurant Page Recommendations
@app.get("/api/v1/recommendations/restaurant/{restaurant_id}", response_model=RestaurantRecommendationsResponse)
def get_restaurant_recommendations(restaurant_id: int, user_id: Optional[int] = None):
    if user_id:
        items_raw = candidate_service.get_restaurant_personalized_items(user_id, restaurant_id)
    else:
        items_raw = candidate_service.get_restaurant_popular_items(restaurant_id)
    
    scoring_service.enrich_metadata(items_raw, user_id=user_id)
    items = [map_to_item_schema(i, i.get('score')) for i in items_raw]
    
    return RestaurantRecommendationsResponse(
        restaurant_id=restaurant_id,
        items=items
    )

# 3️⃣ Item Page – Bought Together
@app.get("/api/v1/recommendations/item/{item_id}", response_model=ItemRecommendationsResponse)
def get_item_recommendations(item_id: str, user_id: Optional[int] = None, restaurant_id: Optional[int] = None):
    # In our internal logic we use item_name. 
    # Decode item_id to name if needed, or pass directly if item_id IS name (simplification)
    # Our generate_id was "{rid}_{name}".
    try:
        parts = item_id.split('_', 1)
        if len(parts) == 2:
            item_name = parts[1].replace('_',' ')
        else:
            item_name = item_id # Fallback
    except:
        item_name = item_id
        
    city = get_user_city(user_id) if user_id else None
        
    items_raw = candidate_service.get_similar_items(item_name, city=city, restaurant_id=restaurant_id)
    if restaurant_id:
        for itm in items_raw:
            itm['source'] = 'frequently_bought_together'

    scoring_service.enrich_metadata(items_raw, user_id=user_id)
    items = [map_to_item_schema(i, i.get('score')) for i in items_raw]
    
    return ItemRecommendationsResponse(
        item_id=item_id,
        items=items
    )

# 4️⃣ Search Result Re-ranking (Internal API)
@app.post("/internal/recommendations/rerank", response_model=InternalRerankResponse)
def rerank_items(request: InternalRerankRequest):
    """
    Personalized Search Reranking.
    Parses IDs, calculates ML scores, and sorts.
    """
    if not request.item_ids:
        return InternalRerankResponse(ranked_item_ids=[])

    # 1. Parse metadata from IDs for ML service
    candidates = []
    for iid in request.item_ids:
        try:
            # Format: {rid}_{name}
            parts = iid.split('_', 1)
            rid = int(parts[0])
            name = parts[1].replace('_', ' ')
            candidates.append({
                'item_id': iid,
                'item_name': name,
                'restaurant_id': rid
            })
        except:
            continue

    # 2. Enrich with Metadata (to get availability and distance for sorting/display)
    scoring_service.enrich_metadata(candidates, user_id=request.user_id)

    # 3. Re-rank using ML Service (Text Relevance + Personalization + Availability)
    ranked_cands = ranking_service.rank_search_results(
        query=request.query,
        user_id=request.user_id,
        candidates=candidates,
        limit=len(candidates)
    )

    # 3. Return IDs in new order
    return InternalRerankResponse(
        ranked_item_ids=[c['item_id'] for c in ranked_cands]
    )

# 5️⃣ Popular Items (Fallback / Cold Start)
@app.get("/api/v1/recommendations/popular", response_model=PopularRecommendationsResponse)
def get_popular_recommendations(city: str, meal_slot: Optional[str] = None, user_id: Optional[int] = None):
    items_raw = candidate_service.get_popular_items_api(city, meal_slot)
    scoring_service.enrich_metadata(items_raw, user_id=user_id)
    items = [map_to_item_schema(i) for i in items_raw]
    
    return PopularRecommendationsResponse(
        city=city,
        meal_slot=meal_slot,
        items=items
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
