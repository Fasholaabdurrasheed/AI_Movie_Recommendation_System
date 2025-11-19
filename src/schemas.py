# src/schemas.py
from pydantic import BaseModel
from typing import Optional

class UserRatingCreate(BaseModel):
    movie_id: int        # Keep camelCase for API input (user-friendly)
    rating: float

class UserRatingResponse(BaseModel):
    user_id: int
    movie_id: int
    rating: float

    class Config:
        from_attributes = True  # This allows direct return of SQLAlchemy objects