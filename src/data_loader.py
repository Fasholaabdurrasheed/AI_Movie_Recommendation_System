# src/data_loader.py
import pandas as pd
from pathlib import Path
from typing import Dict
from .config import RAW_DIR

EXPECTED = {
    'movies': 'movie.csv',
    'ratings': 'rating.csv',
    'tags': 'tag.csv',
    'links': 'link.csv',
    'genome_tags': 'genome_tags.csv',
    'genome_scores': 'genome_scores.csv',
}


def _read_csv(path: Path, **kwargs):
    if not path.exists():
        raise FileNotFoundError(f"Missing file {path}")
    return pd.read_csv(path, low_memory=False, **kwargs)


def load_raw() -> Dict[str, pd.DataFrame]:
    out = {}
    for k, fname in EXPECTED.items():
        path = RAW_DIR / fname
        df = _read_csv(path)
        out[k] = df
    # basic dtypes
    if 'movieId' in out['movies'].columns:
        out['movies']['movieId'] = out['movies']['movieId'].astype(int)
    if 'rating' in out['ratings'].columns:
        out['ratings']['rating'] = out['ratings']['rating'].astype(float)
    if 'timestamp' in out['ratings'].columns:
        out['ratings']['timestamp'] = pd.to_datetime(out['ratings']['timestamp'], unit='s', errors='coerce')
    if 'timestamp' in out['tags'].columns:
        out['tags']['timestamp'] = pd.to_datetime(out['tags']['timestamp'], unit='s', errors='coerce')
    return out


if __name__ == '__main__':
    print('Loading raw...')
    dfs = load_raw()
    for k, df in dfs.items():
        print(k, df.shape)

