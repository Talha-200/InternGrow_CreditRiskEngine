from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

from src.config import PATHS
from src.logger import get_logger

logger = get_logger(__name__)

CACHE_PATH = PATHS.data_cache_dir / "german_credit.csv"


def load_german_credit_dataset(force_refresh: bool = False) -> pd.DataFrame:
    if CACHE_PATH.exists() and not force_refresh:
        logger.info("Loading dataset from local cache: %s", CACHE_PATH)
        return pd.read_csv(CACHE_PATH)

    logger.info("Fetching 'credit-g' dataset from OpenML ...")
    bunch = fetch_openml(name="credit-g", version=1, as_frame=True, parser="auto")
    df = bunch.frame.copy()

    df.to_csv(CACHE_PATH, index=False)
    logger.info("Dataset cached at %s (shape=%s)", CACHE_PATH, df.shape)
    return df


def load_from_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")
    return pd.read_csv(path)
