"""Training pipeline for the predictive maintenance ANN."""

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from src.member2.model import build_model

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and TensorFlow.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info("Random seed set to %d", seed)


def compute_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Compute class weights to handle class imbalance.

    Args:
        y_train: Training target labels (1-D array of 0s and 1s).

    Returns:
        Dictionary mapping class index to its weight.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    logger.info("Computed class weights: %s", class_weight_dict)
    return class_weight_dict


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    validation_data: tuple[np.ndarray, np.ndarray] | None = None,
    validation_split: float = 0.2,
    hidden_layers: list[int] | None = None,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.0,
    epochs: int = 100,
    batch_size: int = 32,
    class_weight: dict[int, float] | str | None = None,
    early_stopping_patience: int = 10,
    early_stopping_monitor: str = "val_loss",
    early_stopping_mode: str = "auto",
    model_save_path: str | Path = "models/saved_models/ann_model.keras",
    history_save_path: str | Path = "models/saved_models/training_history.json",
    config_save_path: str | Path = "models/saved_models/model_config.json",
    seed: int = 42,
    feature_names: list[str] | None = None,
    preprocessing_config: dict[str, Any] | None = None,
) -> tuple[keras.Model, dict[str, Any]]:
    """Train the ANN model and save artifacts.

    When validation_data is not provided, a stratified split is performed
    on x_train/y_train so the validation set preserves the class ratio.

    Args:
        x_train: Training feature matrix.
        y_train: Training target labels.
        validation_data: Optional tuple of (X_val, y_val). If None,
            a stratified split is created from x_train using validation_split.
        validation_split: Fraction of training data for validation when
            validation_data is not provided.
        hidden_layers: Neuron counts per hidden layer.
        learning_rate: Adam optimizer learning rate.
        dropout_rate: Dropout rate after each hidden layer.
        epochs: Maximum number of training epochs.
        batch_size: Training batch size.
        class_weight: Class weight dictionary, or the string "balanced"
            to auto-compute weights on the training subset after the
            validation split. None disables class weighting.
        early_stopping_patience: Epochs to wait before early stopping.
        early_stopping_monitor: Metric name to monitor for early stopping.
        early_stopping_mode: One of "auto", "min", or "max".
        model_save_path: Path to save the trained model.
        history_save_path: Path to save the training history JSON.
        config_save_path: Path to save the model configuration JSON.
        seed: Random seed for reproducibility.
        feature_names: Optional feature names saved in the model config.
        preprocessing_config: Optional dict describing preprocessing
            artifacts (scaler path, encoder path, pipeline description).

    Returns:
        Tuple of (trained model, training history dictionary).
    """
    set_seed(seed)

    if validation_data is None:
        x_tr, x_val, y_tr, y_val = train_test_split(
            x_train,
            y_train,
            test_size=validation_split,
            random_state=seed,
            stratify=y_train,
        )
        validation_data = (x_val, y_val)
        logger.info(
            "Stratified validation split: train=%d, val=%d (%.0f%%)",
            x_tr.shape[0],
            x_val.shape[0],
            validation_split * 100,
        )
    else:
        x_tr = x_train
        y_tr = y_train

    if class_weight == "balanced":
        class_weight = compute_class_weights(y_tr)

    input_dim = x_tr.shape[1]
    logger.info(
        "Starting training: samples=%d, features=%d, epochs=%d, batch_size=%d",
        x_tr.shape[0],
        input_dim,
        epochs,
        batch_size,
    )

    model = build_model(
        input_dim=input_dim,
        hidden_layers=hidden_layers,
        learning_rate=learning_rate,
        dropout_rate=dropout_rate,
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor=early_stopping_monitor,
            mode=early_stopping_mode,
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    fit_kwargs: dict[str, Any] = {
        "x": x_tr,
        "y": y_tr,
        "epochs": epochs,
        "batch_size": batch_size,
        "callbacks": callbacks,
        "validation_data": validation_data,
        "verbose": 1,
    }

    if class_weight is not None:
        fit_kwargs["class_weight"] = class_weight

    history = model.fit(**fit_kwargs)

    history_dict = {
        key: [float(v) for v in values]
        for key, values in history.history.items()
    }

    config: dict[str, Any] = {
        "input_dim": input_dim,
        "hidden_layers": hidden_layers or [32, 16],
        "learning_rate": learning_rate,
        "dropout_rate": dropout_rate,
        "epochs_trained": len(history_dict.get("loss", [])),
        "max_epochs": epochs,
        "batch_size": batch_size,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_monitor": early_stopping_monitor,
        "early_stopping_mode": early_stopping_mode,
        "seed": seed,
        "class_weight": class_weight,
        "model_path": str(model_save_path),
    }
    if feature_names is not None:
        config["feature_names"] = feature_names
    if preprocessing_config is not None:
        config["preprocessing"] = preprocessing_config

    _save_artifacts(
        model=model,
        history_dict=history_dict,
        model_save_path=model_save_path,
        history_save_path=history_save_path,
        config_save_path=config_save_path,
        config=config,
    )

    logger.info(
        "Training complete. Epochs run: %d", len(history_dict.get("loss", []))
    )
    return model, history_dict


def _save_artifacts(
    model: keras.Model,
    history_dict: dict[str, list[float]],
    model_save_path: str | Path,
    history_save_path: str | Path,
    config_save_path: str | Path,
    config: dict[str, Any],
) -> None:
    """Save model, training history, and configuration to disk."""
    model_save_path = Path(model_save_path)
    history_save_path = Path(history_save_path)
    config_save_path = Path(config_save_path)

    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    history_save_path.parent.mkdir(parents=True, exist_ok=True)
    config_save_path.parent.mkdir(parents=True, exist_ok=True)

    model.save(model_save_path)
    logger.info("Model saved to %s", model_save_path)

    with open(history_save_path, "w") as f:
        json.dump(history_dict, f, indent=2)
    logger.info("Training history saved to %s", history_save_path)

    with open(config_save_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info("Model config saved to %s", config_save_path)
