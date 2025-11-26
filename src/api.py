# src/api.py
from fastapi import FastAPI, HTTPException, Depends, Query
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import pandas as pd
from sqlalchemy.orm import Session
from fastapi.security import OAuth2PasswordRequestForm
from .auth import authenticate_user, create_access_token, get_current_user, Token
from .models.baseline import popularity_recommender
from .models.content_based import similar_movies
from .models.hybrid import hybrid_recommend_for_user
from .data_loader import load_raw
from .config import PROCESSED_DIR
from .database import get_db, engine, Base  # We'll create this
from . import schemas, crud  # We'll create these too

app = FastAPI(
    title="🎬 AI Movie Recommendation System",
    description="Hybrid movie recommender using collaborative + content-based filtering (MovieLens + real user ratings)",
    version="1.0.0"
)

# Create tables on startup (only needed once)
@app.on_event("startup")
async def startup():
    Base.metadata.create_all(bind=engine)
    
    # Load static MovieLens data (cached in memory)
    app.state.dfs = load_raw()
    app.state.movies = app.state.dfs['movies']
    app.state.ratings = app.state.dfs['ratings']
    app.state.movie_titles = dict(zip(app.state.movies['movieId'], app.state.movies['title']))

# -------------------------------
# Pydantic Schemas (Response Models)
# -------------------------------
class MovieBasic(BaseModel):
    movieId: int
    title: str
    genres: str

    class Config:
        from_attributes = True

class RecommendationItem(BaseModel):
    movieId: int
    title: str
    score: float = Field(..., description="Recommendation confidence score")
    genres: Optional[str] = None

    class Config:
        from_attributes = True

class UserRatingIn(BaseModel):
    movieId: int
    rating: float = Field(..., ge=0.5, le=5.0)

# class UserRatingOut(UserRatingIn):
#     id: int
#     userId: int

# -------------------------------
# Health & Basic Endpoints
# -------------------------------
@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": pd.Timestamp.now().isoformat()}

# -------------------------------
# 1. Popular Movies (No user needed)
# -------------------------------
@app.get("/recommend/popular", response_model=List[RecommendationItem])
async def recommend_popular(
    k: int = Query(10, ge=1, le=100, description="Number of recommendations")
):
    movies = app.state.movies
    ratings = app.state.ratings
    top = popularity_recommender(movies, ratings, top_n=k)
    return top.to_dict(orient="records")

# -------------------------------
# 2. Content-based: Similar movies
# -------------------------------
@app.get("/recommend/similar/{movie_id}", response_model=List[RecommendationItem])
async def recommend_similar(
    movie_id: int,
    k: int = Query(10, ge=1, le=50)
):
    if movie_id not in app.state.movie_titles:
        raise HTTPException(status_code=404, detail="Movie not found in dataset")
    
    try:
        sims = similar_movies(movie_id, top_n=k)
        return sims.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -------------------------------
# 3. Hybrid Recommendation for a User (uses real ratings from DB)
# -------------------------------
@app.get("/recommend/hybrid/{user_id}", response_model=List[RecommendationItem])
async def recommend_hybrid(
    user_id: int,
    k: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    user_ratings_db = crud.get_user_ratings(db, user_id)
    
    if user_ratings_db:
        user_df = pd.DataFrame([
            {"userId": user_id, "movieId": r.movie_id, "rating": r.rating}
            for r in user_ratings_db
        ])
        full_ratings = pd.concat([app.state.ratings, user_df], ignore_index=True)
    else:
        full_ratings = app.state.ratings

    try:
        recommendations = hybrid_recommend_for_user(
            user_id=user_id,
            ratings_df=full_ratings,     # ← fixed
            movies_df=app.state.movies,  # ← fixed
            k=k + 20
        )
        
        rated_movie_ids = {r.movie_id for r in user_ratings_db} if user_ratings_db else set()
        recommendations = recommendations[~recommendations['movieId'].isin(rated_movie_ids)]
        
        return recommendations.head(k).to_dict(orient="records")
        
    except Exception as e:
        # Cold start fallback
        pop = popularity_recommender(app.state.movies, app.state.ratings, top_n=k)
        return pop.to_dict(orient="records")
# -------------------------------
# 4. User Management & Real Ratings (SQL Endpoints)
# -------------------------------
@app.post("/users/{user_id}/rate", response_model=schemas.UserRatingResponse)
async def rate_movie(
    user_id: int,
    rating_in: UserRatingIn,
    db: Session = Depends(get_db)
):
    if rating_in.movieId not in app.state.movie_titles:
        raise HTTPException(status_code=404, detail="Movie not found")
    
    rating = crud.create_or_update_rating(
        db, user_id, rating_in.movieId, rating_in.rating
    )
    return rating  # ← SQLAlchemy object → auto-converted to Pydantic response
@app.get("/users/{user_id}/ratings")
async def get_user_ratings(
    user_id: int,
    db: Session = Depends(get_db)
):
    ratings = crud.get_user_ratings(db, user_id)
    return [
        {
            "movieId": r.movie_id,
            "title": app.state.movie_titles.get(r.movie_id, "Unknown"),
            "rating": r.rating
        }
        for r in ratings
    ]

@app.delete("/users/{user_id}/ratings/{movie_id}")
async def delete_rating(user_id: int, movie_id: int, db: Session = Depends(get_db)):
    success = crud.delete_rating(db, user_id, movie_id)
    if not success:
        raise HTTPException(status_code=404, detail="Rating not found")
    return {"detail": "Rating deleted"}

# -------------------------------
# 5. Search Movies by Title
# -------------------------------
@app.get("/movies/search", response_model=List[RecommendationItem])
async def search_movies(
    q: str = Query(..., min_length=2, description="Search term"),
    limit: int = Query(10, ge=1, le=50)
):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Search query required")
    
    # Case-insensitive partial match
    mask = app.state.movies['title'].str.contains(q.strip(), case=False, na=False)
    results = app.state.movies[mask].copy()
    
    if results.empty:
        return []
    
    # Add dummy score for consistency (or use popularity)
    results['score'] = 1.0
    results = results[['movieId', 'title']].head(limit)
    results['score'] = results['score'].astype(float)
    
    return results.to_dict(orient="records")

@app.post("/login", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    access_token = create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}
@app.post("/users/me/rate", response_model=schemas.UserRatingResponse)
async def rate_movie_for_current_user(
    rating_in: UserRatingIn,
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Extract user from token
    user_id = 1  # Replace with real user ID from DB later
    rating = crud.create_or_update_rating(
        db, user_id, rating_in.movieId, rating_in.rating
    )
    return rating

@app.get("/movies/bulk")
def get_movies_bulk(ids: str):
    id_list = [int(i) for i in ids.split(",")]
    return app.state.movies[app.state.movies["movieId"].isin(id_list)].to_dict(orient="records")
