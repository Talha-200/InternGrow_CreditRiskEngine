
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from src.config import PATHS
from src.logger import get_logger

logger = get_logger(__name__)


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """Compute core metrics and persist diagnostic plots. Returns a metrics dict."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, target_names=["good", "bad"])

    logger.info("[%s] F1=%.4f | ROC-AUC=%.4f", model_name, f1, roc_auc)
    logger.info("\n%s", report)

    _plot_confusion_matrix(y_test, y_pred, model_name)
    _plot_roc_curve(model, X_test, y_test, model_name)

    return {"model": model_name, "f1_score": f1, "roc_auc": roc_auc}


def _plot_confusion_matrix(y_test, y_pred, model_name: str) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["good", "bad"])
    ax.set_yticks([0, 1], ["good", "bad"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    out_path = PATHS.reports_dir / f"confusion_matrix_{model_name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrix -> %s", out_path)


def _plot_roc_curve(model, X_test, y_test, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title(f"ROC Curve — {model_name}")
    fig.tight_layout()
    out_path = PATHS.reports_dir / f"roc_curve_{model_name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved ROC curve -> %s", out_path)


def plot_feature_importance(model, feature_names: list[str], model_name: str, top_n: int = 15) -> None:

    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_).ravel()
    else:
        logger.warning("Model has no feature_importances_ or coef_; skipping plot.")
        return

    order = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(np.array(feature_names)[order], importances[order])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}")
    fig.tight_layout()
    out_path = PATHS.reports_dir / f"feature_importance_{model_name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance plot -> %s", out_path)


def get_feature_names(preprocessor) -> list[str]:
    return list(preprocessor.get_feature_names_out())
