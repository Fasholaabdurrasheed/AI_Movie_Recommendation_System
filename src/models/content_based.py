import joblib
import numpy as np 
from sklearn.metrics.pairwise import linear_kernel
from pathlib import Path
from ..config import PROCESSED_DIR

def load_tfidf():
    tf = joblib.load(PROCESSED_DIR / 'tfidf.joblib')
    X = joblib.load(PROCESSED_DIR / 'tfidf_matrix.joblib')
    movies_meta = joblib.load(PROCESSED_DIR / 'movies_meta.joblib')
    return tf, X, movies_meta

def similar_movies(movie_id: int, top_n: int = 10):
    tf, X, meta = load_tfidf()
    # find index of move_id in meta
    idx_series = meta.reset_index(drop=True).reset_index().set_index('movieId')
    if movie_id not in idx_series.index:
        raise ValueError(f"Movie ID {movie_id} not found in metadata.")
    idx = idx_series.loc[movie_id]['index']
    # compute cosine similarities
    cosine_sim = linear_kernel(X[idx], X).ravel()
    related_idx = np.argsort(cosine_sim)[::-1]
    related_idx = related_idx[1:top_n+1]  # skip first(itself)
    results = meta.reset_index(drop=True).iloc[related_idx][['movieId', 'title']]
    results['score'] = cosine_sim[related_idx]
    return results