from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import TRAIN_CFG
from src.logger import get_logger

logger = get_logger(__name__)

MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=TRAIN_CFG.random_state, class_weight=None
    ),
    "decision_tree": DecisionTreeClassifier(
        max_depth=6, random_state=TRAIN_CFG.random_state
    ),
}


def build_pipeline(preprocessor: ColumnTransformer, model_name: str) -> ImbPipeline:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_REGISTRY)}")

    pipeline = ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(
            random_state=TRAIN_CFG.random_state,
            k_neighbors=TRAIN_CFG.smote_k_neighbors,
        )),
        ("classifier", MODEL_REGISTRY[model_name]),
    ])
    logger.info("Built pipeline for model='%s'", model_name)
    return pipeline
