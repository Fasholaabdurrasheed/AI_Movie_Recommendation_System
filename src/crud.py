# src/crud.py
from sqlalchemy.orm import Session
from .models.sql_models import UserRating

def get_user_ratings(db: Session, user_id: int):
    return db.query(UserRating).filter(UserRating.user_id == user_id).all()

def create_or_update_rating(db: Session, user_id: int, movie_id: int, rating: float):
    db_rating = db.query(UserRating).filter(
        UserRating.user_id == user_id,
        UserRating.movie_id == movie_id
    ).first()
    
    if db_rating:
        db_rating.rating = rating
    else:
        db_rating = UserRating(user_id=user_id, movie_id=movie_id, rating=rating)
        db.add(db_rating)
    
    db.commit()
    db.refresh(db_rating)
    return db_rating  # Returns SQLAlchemy object → Pydantic will convert it

def delete_rating(db: Session, user_id: int, movie_id: int):
    db_rating = db.query(UserRating).filter(
        UserRating.user_id == user_id,
        UserRating.movie_id == movie_id
    ).first()
    if db_rating:
        db.delete(db_rating)
        db.commit()
        return True
    return False