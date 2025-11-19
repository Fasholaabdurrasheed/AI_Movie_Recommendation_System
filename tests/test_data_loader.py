
from src.data_loader import load_raw

def test_load_raw():
    dfs = load_raw()
    assert 'movies' in dfs
    assert 'ratings' in dfs
    assert dfs['movies'].shape[0] > 0
