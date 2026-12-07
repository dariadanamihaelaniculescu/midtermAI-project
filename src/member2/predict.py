"""Prediction interface for Member 3 integration (Streamlit / SHAP).

Usage for Member 3
------------------
1. Load the trained model and preprocessing pipeline::

       from src.member2.predict import load_prediction_pipeline, predict_single
       model, preprocessor = load_prediction_pipeline(
           model_path="models/saved_models/ann_model.keras",
           preprocessor_path="models/preprocessing_objects/preprocessor.pkl",
       )

2. Single prediction (from raw or pre-transformed features)::

       result = predict_single(
           model=model,
           input_data={"feature_0": 1.2, "feature_1": -0.5, ...},
           feature_names=["feature_0", "feature_1", ...],
           threshold=0.5,
           preprocessor=preprocessor,
       )
       # result == {"failure_probability": 0.82, "prediction": 1,
       #            "status": "Failure predicted"}

3. Raw probability for SHAP — use the wrapper so preprocessing is
   applied exactly once inside the function SHAP calls::

       predict_fn = make_shap_predict_fn(model, preprocessor=None)
       # Pass already-transformed data to predict_fn:
       probabilities = predict_fn(X_transformed)

   If SHAP should explain raw (untransformed) features::

       predict_fn = make_shap_predict_fn(model, preprocessor=preprocessor)
       probabilities = predict_fn(X_raw)

Feature order must match the order used during training (provided by
Member 1's preprocessing pipeline).

The ``preprocessor`` parameter accepts any object with a ``.transform()``
method: a StandardScaler, ColumnTransformer, Pipeline, or any compatible
sklearn transformer.
"""

import logging
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import tensorflow as tf

from src.member2.utils import load_object

logger = logging.getLogger(__name__)


def predict_single(
    model: tf.keras.Model,
    input_data: dict[str, float] | np.ndarray,
    feature_names: list[str],
    threshold: float = 0.5,
    preprocessor: Optional[Any] = None,
) -> dict[str, Any]:
    """Generate a single prediction with failure probability and status.

    Args:
        model: Trained Keras model.
        input_data: Either a dict mapping feature names to values,
                    or a 1-D numpy array in the correct feature order.
        feature_names: Expected feature names in the order the model was trained.
        threshold: Classification threshold for the positive class.
        preprocessor: Optional fitted preprocessing object (scaler, pipeline,
                      ColumnTransformer) with a .transform() method.

    Returns:
        Dict with keys: failure_probability, prediction, status.
    """
    if isinstance(input_data, dict):
        missing = set(feature_names) - set(input_data.keys())
        if missing:
            raise ValueError(
                f"Missing features in input_data: {sorted(missing)}"
            )
        extra = set(input_data.keys()) - set(feature_names)
        if extra:
            logger.warning("Extra features ignored: %s", sorted(extra))

        x = np.array(
            [[input_data[name] for name in feature_names]], dtype=np.float32
        )
    else:
        x = np.asarray(input_data, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != len(feature_names):
            raise ValueError(
                f"Expected {len(feature_names)} features, got {x.shape[1]}"
            )

    if preprocessor is not None:
        x = preprocessor.transform(x)

    prob = float(model.predict(x, verbose=0).ravel()[0])
    pred = int(prob >= threshold)
    status = "Failure predicted" if pred == 1 else "Normal"

    return {
        "failure_probability": round(prob, 6),
        "prediction": pred,
        "status": status,
    }


def predict_batch(
    model: tf.keras.Model,
    input_df: pd.DataFrame,
    feature_names: list[str],
    threshold: float = 0.5,
    preprocessor: Optional[Any] = None,
) -> pd.DataFrame:
    """Generate predictions for a batch of observations.

    Args:
        model: Trained Keras model.
        input_df: DataFrame containing at least the columns in feature_names.
        feature_names: Expected feature names in model training order.
        threshold: Classification threshold.
        preprocessor: Optional fitted preprocessing object with .transform().

    Returns:
        DataFrame with columns: failure_probability, prediction, status.
    """
    missing = set(feature_names) - set(input_df.columns)
    if missing:
        raise ValueError(f"Missing columns in input_df: {sorted(missing)}")

    x = input_df[feature_names].values.astype(np.float32)

    if preprocessor is not None:
        x = preprocessor.transform(x)

    probs = model.predict(x, verbose=0).ravel()
    preds = (probs >= threshold).astype(int)
    statuses = np.where(preds == 1, "Failure predicted", "Normal")

    return pd.DataFrame(
        {
            "failure_probability": np.round(probs, 6),
            "prediction": preds,
            "status": statuses,
        },
        index=input_df.index,
    )


def load_prediction_pipeline(
    model_path: str | Path,
    preprocessor_path: Optional[str | Path] = None,
) -> tuple[tf.keras.Model, Optional[Any]]:
    """Load a saved Keras model and optionally a fitted preprocessor.

    Args:
        model_path: Path to the saved Keras model (.keras file).
        preprocessor_path: Optional path to a pickled preprocessing object
                           (scaler, pipeline, ColumnTransformer, etc.).

    Returns:
        Tuple of (model, preprocessor). preprocessor is None when not given.
    """
    model = tf.keras.models.load_model(model_path)
    logger.info("Model loaded from %s", model_path)

    preprocessor = None
    if preprocessor_path is not None:
        preprocessor = load_object(preprocessor_path)
        logger.info("Preprocessor loaded from %s", preprocessor_path)

    return model, preprocessor


def get_failure_probability(
    model: tf.keras.Model,
    input_data: np.ndarray,
    preprocessor: Optional[Any] = None,
) -> np.ndarray:
    """Return raw failure probabilities for SHAP or other explainability tools.

    Args:
        model: Trained Keras model with sigmoid output.
        input_data: 2-D array of shape (n_samples, n_features).
        preprocessor: Optional fitted preprocessing object. If provided,
                      input_data is transformed before prediction.
                      If None, input_data must already be preprocessed.

    Returns:
        1-D numpy array of failure probabilities.
    """
    input_data = np.asarray(input_data, dtype=np.float32)
    if input_data.ndim == 1:
        input_data = input_data.reshape(1, -1)
    if preprocessor is not None:
        input_data = preprocessor.transform(input_data)
    return model.predict(input_data, verbose=0).ravel()


def make_shap_predict_fn(
    model: tf.keras.Model,
    preprocessor: Optional[Any] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Create a prediction function suitable for SHAP explainers.

    Returns a callable: numpy array in -> 1-D probability array out.

    If preprocessor is None, the returned function expects already-transformed
    data (the same representation the model was trained on). This is the
    typical usage for SHAP — SHAP should explain the model in the same
    feature space it was trained in.

    If preprocessor is provided, raw features are accepted and transformed
    internally. Use this when SHAP explanations should be in the raw
    (untransformed) feature space.

    Example for Member 3::

        from src.member2.predict import load_prediction_pipeline, make_shap_predict_fn
        import shap

        model, preprocessor = load_prediction_pipeline(
            model_path="models/saved_models/final_ann.keras",
            preprocessor_path="models/preprocessing_objects/preprocessor.pkl",
        )

        # Explain in transformed space (recommended):
        predict_fn = make_shap_predict_fn(model)
        explainer = shap.KernelExplainer(predict_fn, X_train_transformed[:100])
        shap_values = explainer.shap_values(X_test_transformed)

        # Explain in raw space (preprocessing applied inside):
        predict_fn_raw = make_shap_predict_fn(model, preprocessor=preprocessor)
        explainer = shap.KernelExplainer(predict_fn_raw, X_train_raw[:100])
        shap_values = explainer.shap_values(X_test_raw)

    Args:
        model: Trained Keras model.
        preprocessor: Optional fitted preprocessing object.

    Returns:
        A callable that maps (n_samples, n_features) -> (n_samples,).
    """
    def _predict(x: np.ndarray) -> np.ndarray:
        return get_failure_probability(model, x, preprocessor=preprocessor)

    return _predict
