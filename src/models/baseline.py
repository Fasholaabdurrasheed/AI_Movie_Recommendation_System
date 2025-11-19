# src/models/baseline.py
import pandas as pd

def popularity_recommender(movies: pd.DataFrame, ratings: pd.DataFrame, top_n: int = 20, min_votes: int = 50):
    # Compute global average
    C = ratings['rating'].mean()

    # Group by movieId
    agg = ratings.groupby('movieId').agg(
        vote_count=('rating', 'count'),
        vote_average=('rating', 'mean')
    ).reset_index()

    # Filter by minimum votes
    qualified = agg[agg['vote_count'] >= min_votes].copy()

    # IMDb-style weighted rating
    m = min_votes
    qualified['score'] = (
        (qualified['vote_count'] / (qualified['vote_count'] + m)) * qualified['vote_average'] +
        (m / (qualified['vote_count'] + m)) * C
    )

    # Sort and get top_n
    top = qualified.sort_values('score', ascending=False).head(top_n)

    # Merge with movie titles
    movie_id_col = 'movieId' if 'movieId' in movies.columns else 'movie_id'
    result = top.merge(
        movies[[movie_id_col, 'title']],
        left_on='movieId',
        right_on=movie_id_col,
        how='left'
    )

    # Final clean output: only what API expects
    result = result[['movieId', 'title', 'score']].round(2)
    result = result.dropna(subset=['title'])  # safety

    return result