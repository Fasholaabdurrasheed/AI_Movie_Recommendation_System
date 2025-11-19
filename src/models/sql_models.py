# src/models/sql_models.py
from sqlalchemy import Column, Integer, Float, PrimaryKeyConstraint
from ..database import Base

class UserRating(Base):
    __tablename__ = "user_ratings"

    user_id = Column(Integer, nullable=False, index=True)
    movie_id = Column(Integer, nullable=False, index=True)
    rating = Column(Float, nullable=False)

    __table_args__ = (
        PrimaryKeyConstraint('user_id', 'movie_id'),
        {'mysql_engine': 'InnoDB', 'mysql_charset': 'utf8mb4'}
    )