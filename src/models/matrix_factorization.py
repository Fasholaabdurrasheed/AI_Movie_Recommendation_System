# src/models/matrix_factorization.py
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
import pandas as pd
import joblib
from ..config import MODELS_DIR


def train_svd(ratings: pd.DataFrame, n_factors=50, n_epochs=20):
    reader = Reader(rating_scale=(ratings['rating'].min(), ratings['rating'].max()))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    algo = SVD(n_factors=n_factors, n_epochs=n_epochs, random_state=42)
    algo.fit(trainset)
    joblib.dump(algo, MODELS_DIR / 'svd_algo.joblib')
    # optional: compute RMSE on testset
    preds = algo.test(testset)
    from surprise import accuracy
    rmse = accuracy.rmse(preds, verbose=False)
    return algo, rmse


def predict_rating(user_id, movie_id):
    algo = joblib.load(MODELS_DIR / 'svd_algo.joblib')
    return algo.predict(user_id, movie_id).est
