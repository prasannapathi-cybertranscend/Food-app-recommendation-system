from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class Context(BaseModel):
    user_id: int
    city: str
    meal_slot: str
    generated_at: datetime
    source: str = "personalized"

class Item(BaseModel):
    item_id: str
    item_name: str
    restaurant_id: Optional[int] = None
    restaurant_name: Optional[str] = None
    price: Optional[float] = None
    dietary_type: Optional[str] = None
    cuisine_tags: List[str] = []
    distance_km: Optional[float] = None
    score: Optional[float] = None
    badges: List[str] = []
    reason: Optional[str] = None
    order_count: Optional[int] = None
    is_available: bool = True

class HomeRecommendationsResponse(BaseModel):
    context: Context
    items: List[Item]

class RestaurantRecommendationsResponse(BaseModel):
    restaurant_id: int
    items: List[Item]

class ItemRecommendationsResponse(BaseModel):
    item_id: str
    items: List[Item]

class PopularRecommendationsResponse(BaseModel):
    city: str
    meal_slot: Optional[str] = None
    items: List[Item]

class InternalRerankRequest(BaseModel):
    user_id: int
    query: str
    item_ids: List[str]

class InternalRerankResponse(BaseModel):
    ranked_item_ids: List[str]

class ErrorResponse(BaseModel):
    error: str
