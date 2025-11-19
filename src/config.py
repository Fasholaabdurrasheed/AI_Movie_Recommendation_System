# src/config.py
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
MODELS_DIR = ROOT.parent / 'models'


PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


SEED = 42
MIN_USER_RATINGS = 5
MIN_MOVIE_RATINGS = 5
TFIDF_MAX_FEATURES = 5000