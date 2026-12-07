"""Utility functions for the Member 2 neural network pipeline."""

import logging
import os
import pickle
import random
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

LEAKAGE_COLUMNS = frozenset({"TWF", "HDF", "PWF", "OSF", "RNF"})
ID_COLUMNS = frozenset({"UDI", "Product ID"})


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility across numpy, tensorflow, and stdlib."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info("Random seeds set to %d", seed)


def create_output_directories(base_path: str | Path) -> dict[str, Path]:
    """Create standard output directories and return a mapping of their paths."""
    base = Path(base_path)
    dirs = {
        "saved_models": base / "models" / "saved_models",
        "preprocessing_objects": base / "models" / "preprocessing_objects",
        "plots": base / "results" / "plots",
        "metrics": base / "results" / "metrics",
    }
    for name, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        logger.info("Directory ready: %s -> %s", name, path)
    return dirs


def generate_synthetic_data(
    n_samples: int = 1000,
    n_features: int = 10,
    imbalance_ratio: float = 0.035,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Generate synthetic imbalanced binary classification data for pipeline testing.

    This data is strictly for verifying that the code executes correctly.
    Results from this data must never be reported as actual project findings.
    """
    logger.warning(
        "Generating SYNTHETIC data for pipeline testing only. "
        "Do not use these results as actual project findings."
    )
    minority_weight = imbalance_ratio
    majority_weight = 1.0 - imbalance_ratio

    x, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=max(1, n_features // 4),
        n_clusters_per_class=1,
        weights=[majority_weight, minority_weight],
        flip_y=0.01,
        random_state=seed,
    )

    feature_names = [f"feature_{i}" for i in range(n_features)]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y
    )

    logger.info(
        "Synthetic data generated: train=%d, test=%d, features=%d, "
        "train_failure_rate=%.3f",
        x_train.shape[0],
        x_test.shape[0],
        n_features,
        y_train.mean(),
    )
    return x_train, x_test, y_train, y_test, feature_names


def validate_no_leakage(feature_names: list[str]) -> bool:
    """Verify that known leakage and ID columns are absent from feature names.

    Raises ValueError if any prohibited column is found.
    """
    names_set = set(feature_names)
    leaked = names_set & LEAKAGE_COLUMNS
    if leaked:
        raise ValueError(
            f"Target leakage detected. These failure-mode columns must not "
            f"be used as predictors of Machine failure: {sorted(leaked)}"
        )

    id_cols = names_set & ID_COLUMNS
    if id_cols:
        raise ValueError(
            f"Identifier columns must not be used as predictive features: "
            f"{sorted(id_cols)}"
        )

    logger.info("Feature leakage check passed for %d features", len(feature_names))
    return True


def save_object(obj: object, path: str | Path) -> None:
    """Serialize an object to disk using pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    logger.info("Object saved to %s", path)


def load_object(path: str | Path) -> object:
    """Deserialize an object from a pickle file."""
    path = Path(path)
    with open(path, "rb") as f:
        obj = pickle.load(f)
    logger.info("Object loaded from %s", path)
    return obj
