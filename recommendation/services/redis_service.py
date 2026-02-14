import json
from ..config import get_redis_client

class RedisCacheService:
    def __init__(self):
        self.client = get_redis_client()
        self.ttl_seconds = 60 * 15 # 15 minutes

    def get_recommendations(self, user_id, meal_slot):
        key = f"reco:home:{user_id}:{meal_slot}"
        data = self.client.get(key)
        if data:
            print("Redis Cache Hit")
            return json.loads(data)
        return None

    def set_recommendations(self, user_id, meal_slot, recommendations):
        key = f"reco:home:{user_id}:{meal_slot}"
        self.client.setex(key, self.ttl_seconds, json.dumps(recommendations))
