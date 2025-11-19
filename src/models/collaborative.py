# src/models/collaborative.py
from scipy.sparse import csr_matrix
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
from ..config import PROCESSED_DIR


def load_interaction():
    mat = joblib.load(PROCESSED_DIR / 'interaction_matrix.joblib')
    user_map = joblib.load(PROCESSED_DIR / 'user_map.joblib')
    movie_map = joblib.load(PROCESSED_DIR / 'movie_map.joblib')
    return mat, user_map, movie_map


def item_item_recommend(user_id, k=10):
    # naive item-item using cosine on item vectors
    mat, user_map, movie_map = load_interaction()
    if user_id not in user_map:
        raise KeyError('user not found (cold start)')
    uidx = user_map[user_id]
    user_vec = mat[uidx].toarray().ravel()
    # item vectors: columns
    item_vecs = mat.T.tocsr()
    sims = cosine_similarity(user_vec.reshape(1, -1), item_vecs.T).ravel()
    # score = sims * user ratings? Here's a simple approach: rank by predicted score
    # predicted score for item j = sum(sim(item_j, i) * r_ui) / sum(sim(item_j, i))
    # compute similarity matrix among items is expensive; instead approximate by dot with user_vec
    scores = item_vecs.dot(user_vec)
    # mask already-rated
    rated = mat[uidx].nonzero()[1]
    scores[rated] = -np.inf
    top_idx = np.argsort(scores)[::-1][:k]
    # map back to movieId
    inv_movie_map = {v: k for k, v in movie_map.items()}
    top_movie_ids = [inv_movie_map[i] for i in top_idx]
    return top_movie_ids
