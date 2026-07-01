from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TRAIN_CFG
from src.logger import get_logger

logger = get_logger(__name__)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    target_col = TRAIN_CFG.target_column
    y = (df[target_col] == TRAIN_CFG.positive_label).astype(int)
    X = df.drop(columns=[target_col])
    logger.info(
        "Target distribution -> good: %d, bad: %d (%.1f%% minority)",
        (y == 0).sum(), (y == 1).sum(), 100 * y.mean(),
    )
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    logger.info("Numeric features (%d): %s", len(numeric_cols), numeric_cols)
    logger.info("Categorical features (%d): %s", len(categorical_cols), categorical_cols)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor
