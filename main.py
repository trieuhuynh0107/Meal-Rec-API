from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from contextlib import asynccontextmanager
import os

from service import ColdStartService

# === CONFIG ===
EMBEDDING_PATH = "./data/embedding_kgat.pth"
METADATA_PATH = "./data/course_metadata.pth"

# === MODELS ===
class UserPreferences(BaseModel):
    cuisines: List[str] = []
    taste_tags: List[str] = []
    health_goals: List[str] = []

class UserRestrictions(BaseModel):
    avoid_ingredients: List[str] = []

class RecommendationPayload(BaseModel):
    user_id: Optional[int] = None
    preferences: UserPreferences
    restrictions: UserRestrictions
    seed_items: List[int] = []

# === LIFECYCLE ===
recsys_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global recsys_service
    # Kiểm tra file tồn tại
    if not os.path.exists(EMBEDDING_PATH):
        print(f"⚠️  WARNING: Không tìm thấy file {EMBEDDING_PATH}")
    
    recsys_service = ColdStartService(EMBEDDING_PATH, METADATA_PATH)
    yield
    print("🛑 Shutting down service...")

app = FastAPI(title="Meal Recommendation API", lifespan=lifespan)

# === HELPER ===
def parse_payload(payload: RecommendationPayload):
    flavor_tags = payload.preferences.taste_tags + payload.preferences.health_goals
    return {
        "cuisine": payload.preferences.cuisines,
        "flavors": flavor_tags,
        "diet": "", 
        "allergies": payload.restrictions.avoid_ingredients,
        "seed_items": payload.seed_items
    }

# === ENDPOINTS ===
@app.get("/")
def health_check():
    return {"status": "running", "service": "Meal RecSys API"}

@app.post("/api/v1/candidates")
def get_candidate_seeds(payload: RecommendationPayload):
    try:
        if not recsys_service: raise HTTPException(status_code=503, detail="Service loading")
        results = recsys_service.get_candidate_seeds(parse_payload(payload), top_k=15)
        return {"data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/recommend")
def get_final_recommendations(payload: RecommendationPayload):
    try:
        if not recsys_service: raise HTTPException(status_code=503, detail="Service loading")
        results = recsys_service.get_recommendations(parse_payload(payload))
        return {"data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)