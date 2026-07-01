from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PATHS, TRAIN_CFG
from src.data_loader import load_german_credit_dataset
from src.evaluate import evaluate_model, get_feature_names, plot_feature_importance
from src.logger import get_logger
from src.model import MODEL_REGISTRY, build_pipeline
from src.preprocessing import build_preprocessor, split_features_target

logger = get_logger(__name__)


def run_training(model_name: str = "logistic_regression", force_refresh: bool = False) -> dict:
    df = load_german_credit_dataset(force_refresh=force_refresh)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TRAIN_CFG.test_size,
        random_state=TRAIN_CFG.random_state,
        stratify=y,
    )
    logger.info("Train/test split -> train=%d, test=%d", len(X_train), len(X_test))

    preprocessor = build_preprocessor(X_train)
    pipeline = build_pipeline(preprocessor, model_name)

    logger.info("Fitting pipeline (preprocessing -> SMOTE -> %s) ...", model_name)
    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test, model_name)

    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = get_feature_names(fitted_preprocessor)
    plot_feature_importance(pipeline, feature_names, model_name)

    model_path = PATHS.models_dir / f"{model_name}.joblib"
    joblib.dump(pipeline, model_path)
    logger.info("Saved trained pipeline -> %s", model_path)

    metrics_path = PATHS.reports_dir / f"metrics_{model_name}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    return metrics


def run_all_models() -> pd.DataFrame:
    results = [run_training(name) for name in MODEL_REGISTRY]
    comparison = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    comparison.to_csv(PATHS.reports_dir / "model_comparison.csv", index=False)
    logger.info("\n%s", comparison.to_string(index=False))
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Credit Risk Engine.")
    parser.add_argument(
        "--model", choices=list(MODEL_REGISTRY) + ["all"], default="all",
        help="Which model to train (default: all, trains & compares every model).",
    )
    parser.add_argument(
        "--refresh-data", action="store_true",
        help="Force re-download of the dataset instead of using the local cache.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.model == "all":
        run_all_models()
    else:
        run_training(args.model, force_refresh=args.refresh_data)
