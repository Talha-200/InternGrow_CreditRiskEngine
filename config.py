"""
Centralized configuration for the Credit Risk Engine.

Keeping all tunables in one place avoids magic numbers scattered
across the codebase and makes experiments reproducible.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parent.parent
    models_dir: Path = root / "models"
    reports_dir: Path = root / "reports"
    data_cache_dir: Path = root / "data"


@dataclass(frozen=True)
class TrainingConfig:
    random_state: int = 42
    test_size: float = 0.20
    cv_folds: int = 5
    smote_k_neighbors: int = 5
    target_column: str = "class"          # OpenML 'credit-g' target
    positive_label: str = "bad"           # the minority / risk class we care about
    scoring: str = "roc_auc"


PATHS = Paths()
TRAIN_CFG = TrainingConfig()

for _d in (PATHS.models_dir, PATHS.reports_dir, PATHS.data_cache_dir):
    _d.mkdir(parents=True, exist_ok=True)
