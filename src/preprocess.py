# src/preprocess.py
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
from src.data_loader import load_raw
from src.config import PROCESSED_DIR, TFIDF_MAX_FEATURES, MIN_USER_RATINGS, MIN_MOVIE_RATINGS


def expand_genres(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['genres'] = df['genres'].fillna('')
    df['genres_list'] = df['genres'].apply(lambda s: s.split('|') if s else [])
    return df


def build_movie_corpus(movies, tags, genome_tags, genome_scores):
    print("Building optimized movie corpus...")

    # Step 1: Pre-aggregate tags per movie
    tag_texts = tags.groupby('movieId')['tag'].apply(lambda x: ' '.join(set(map(str, x)))).reset_index()
    movies = movies.merge(tag_texts, on='movieId', how='left')

    # Step 2: Only keep high relevance genome tags to reduce memory
    top_genome = genome_scores[genome_scores['relevance'] > 0.8]
    top_genome = top_genome.merge(genome_tags, on='tagId')
    genome_by_movie = top_genome.groupby('movieId')['tag'].apply(lambda x: ' '.join(set(x))).reset_index()
    movies = movies.merge(genome_by_movie, on='movieId', how='left', suffixes=('', '_genome'))

    # Step 3: Build text corpus safely in chunks
    def safe_concat(row):
        parts = [
            str(row.get('title', '')),
            str(row.get('genres', '')),
            str(row.get('tag', '')),
            str(row.get('tag_genome', ''))
        ]
        return ' '.join([p for p in parts if p and p != 'nan'])

    tqdm.pandas(desc="Building text corpus")
    movies['corpus'] = movies.progress_apply(safe_concat, axis=1)

    # Step 4: Drop heavy columns
    movies = movies[['movieId', 'title', 'genres', 'corpus']]
    print(f"Corpus built for {len(movies)} movies.")

    return movies


def fit_tfidf(movies: pd.DataFrame):
    tf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1,2), stop_words='english')
    X = tf.fit_transform(movies['corpus'].fillna(''))
    joblib.dump(tf, PROCESSED_DIR / 'tfidf.joblib')
    joblib.dump(movies[['movieId', 'title']], PROCESSED_DIR / 'movies_meta.joblib')
    return tf, X


def build_interaction_matrix(ratings: pd.DataFrame, min_user_ratings=MIN_USER_RATINGS, min_movie_ratings=MIN_MOVIE_RATINGS):
    r = ratings.copy()
    # filter
    user_counts = r['userId'].value_counts()
    movie_counts = r['movieId'].value_counts()
    users_keep = user_counts[user_counts >= min_user_ratings].index
    movies_keep = movie_counts[movie_counts >= min_movie_ratings].index
    r = r[r['userId'].isin(users_keep) & r['movieId'].isin(movies_keep)]
    user_map = {u: i for i, u in enumerate(r['userId'].unique())}
    movie_map = {m: i for i, m in enumerate(r['movieId'].unique())}
    rows = r['userId'].map(user_map).values
    cols = r['movieId'].map(movie_map).values
    data = r['rating'].values
    mat = csr_matrix((data, (rows, cols)), shape=(len(user_map), len(movie_map)))
    joblib.dump(user_map, PROCESSED_DIR / 'user_map.joblib')
    joblib.dump(movie_map, PROCESSED_DIR / 'movie_map.joblib')
    return mat, user_map, movie_map


if __name__ == '__main__':
    dfs = load_raw()
    movies = expand_genres(dfs['movies'])
    movies = build_movie_corpus(movies, dfs['tags'], dfs['genome_tags'], dfs['genome_scores'])
    tf, X = fit_tfidf(movies)
    joblib.dump(X, PROCESSED_DIR / 'tfidf_matrix.joblib')
    mat, user_map, movie_map = build_interaction_matrix(dfs['ratings'])
    joblib.dump(mat, PROCESSED_DIR / 'interaction_matrix.joblib')
    print('Preprocessing complete. Artifacts saved to', PROCESSED_DIR)