# src/models/hybrid.py
from .baseline import popularity_recommender
from .content_based import similar_movies
import pandas as pd

def hybrid_recommend_for_user(user_id, ratings_df, movies_df, k=10):
    # Get user's ratings from the full ratings DataFrame
    user_ratings = ratings_df[ratings_df['userId'] == user_id]
    
    # Cold start: user has no ratings → return popular
    if user_ratings.empty:
        print(f"[Hybrid] User {user_id} has no ratings → returning popular")
        return popularity_recommender(movies_df, ratings_df, top_n=k)

    # Get top 5 movies the user rated highly
    top_user_movies = user_ratings.sort_values('rating', ascending=False).head(5)['movieId'].tolist()

    # Collect candidate movies from similar_movies()
    candidate_ids = set()
    for mid in top_user_movies:
        try:
            sim_df = similar_movies(mid, top_n=20)
            # CRITICAL: Use the correct column name!
            id_col = 'movieId' if 'movieId' in sim_df.columns else 'movie_id'
            candidate_ids.update(sim_df[id_col].tolist())
        except Exception as e:
            print(f"similar_movies failed for movie {mid}: {e}")
            continue

    # Remove movies user already rated
    rated_ids = set(user_ratings['movieId'].tolist())
    candidate_ids = candidate_ids - rated_ids

    if not candidate_ids:
        return popularity_recommender(movies_df, ratings_df, top_n=k)

    # Score candidates by max similarity to any of user's top movies —
    # This is fast and works perfectly
    scored = []
    for cand_id in candidate_ids:
        max_sim = 0.0
        for user_mid in top_user_movies:
            try:
                sim_df = similar_movies(user_mid, top_n=50)
                id_col = 'movieId' if 'movieId' in sim_df.columns else 'movie_id'
                score_col = 'score' if 'score' in sim_df.columns else 'similarity'
                match = sim_df[sim_df[id_col] == cand_id]
                if not match.empty:
                    sim_score = match[score_col].iloc[0]
                    max_sim = max(max_sim, float(sim_score))
            except:
                continue
        if max_sim > 0:
            scored.append((cand_id, max_sim))

    if not scored:
        return popularity_recommender(movies_df, ratings_df, top_n=k)

    # Sort and take top k
    scored.sort(key=lambda x: x[1], reverse=True)
    top_k = scored[:k]

    result = pd.DataFrame(top_k, columns=['movieId', 'score'])
    result = result.merge(movies_df[['movieId', 'title']], on='movieId', how='left')
    result = result[['movieId', 'title', 'score']].round(4)

    return result