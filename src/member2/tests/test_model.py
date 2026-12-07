"""Unit tests for the Member 2 neural network pipeline."""

import json
import logging
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.member2.model import build_model, load_saved_model
from src.member2.evaluate import calculate_metrics, compare_models, save_metrics
from src.member2.predict import (
    get_failure_probability,
    make_shap_predict_fn,
    predict_batch,
    predict_single,
)
from src.member2.train import compute_class_weights, train_model
from src.member2.utils import (
    generate_synthetic_data,
    load_object,
    save_object,
    set_random_seeds,
    validate_no_leakage,
)

logger = logging.getLogger(__name__)


class TestBuildModel:
    """Tests for model construction."""

    def test_build_model_default(self) -> None:
        model = build_model(input_dim=8, hidden_layers=[32, 16])
        output_shape = model.output_shape
        assert output_shape == (None, 1)

    def test_build_model_custom_architecture(self) -> None:
        model = build_model(input_dim=5, hidden_layers=[64, 32, 16])
        layers = model.layers
        assert len(layers) == 4

    def test_model_predict_shape(self) -> None:
        model = build_model(input_dim=8, hidden_layers=[32, 16])
        x_dummy = np.random.rand(10, 8).astype(np.float32)
        predictions = model.predict(x_dummy, verbose=0)
        assert predictions.shape == (10, 1)
        assert np.all((predictions >= 0) & (predictions <= 1))

    def test_build_model_with_dropout(self) -> None:
        model = build_model(input_dim=6, hidden_layers=[16, 8], dropout_rate=0.3)
        dropout_layers = [l for l in model.layers if "dropout" in l.name]
        assert len(dropout_layers) == 2


class TestUtils:
    """Tests for utility functions."""

    def test_validate_no_leakage_passes(self) -> None:
        clean_features = ["air_temp", "process_temp", "rotational_speed", "torque"]
        assert validate_no_leakage(clean_features) is True

    def test_validate_no_leakage_fails(self) -> None:
        leaky_features = ["air_temp", "TWF", "torque"]
        with pytest.raises(ValueError, match="TWF"):
            validate_no_leakage(leaky_features)

    def test_validate_no_leakage_id_columns(self) -> None:
        id_features = ["air_temp", "UDI", "torque"]
        with pytest.raises(ValueError, match="Identifier"):
            validate_no_leakage(id_features)

    def test_generate_synthetic_data(self) -> None:
        x_train, x_test, y_train, y_test, feature_names = generate_synthetic_data(
            n_samples=200,
            n_features=6,
            imbalance_ratio=0.1,
            seed=42,
        )
        assert x_train.shape[1] == 6
        assert x_test.shape[1] == 6
        assert len(feature_names) == 6
        assert x_train.shape[0] + x_test.shape[0] == 200
        assert set(np.unique(y_train)).issubset({0, 1})

    def test_set_random_seeds_reproducible(self) -> None:
        set_random_seeds(123)
        a = np.random.rand(5)
        set_random_seeds(123)
        b = np.random.rand(5)
        np.testing.assert_array_equal(a, b)

    def test_compute_class_weights(self) -> None:
        y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
        weights = compute_class_weights(y)
        assert 0 in weights
        assert 1 in weights
        assert weights[1] > weights[0]

    def test_save_and_load_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            obj = {"key": "value", "numbers": [1, 2, 3]}
            path = os.path.join(tmpdir, "test_obj.pkl")
            save_object(obj, path)
            loaded = load_object(path)
            assert loaded == obj


class TestTraining:
    """Tests for the training pipeline."""

    def test_stratified_validation_split(self) -> None:
        x_train, _, y_train, _, feature_names = generate_synthetic_data(
            n_samples=500, n_features=6, imbalance_ratio=0.1, seed=42
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model, history = train_model(
                x_train=x_train,
                y_train=y_train,
                validation_split=0.2,
                hidden_layers=[8, 4],
                epochs=2,
                batch_size=32,
                class_weight="balanced",
                model_save_path=os.path.join(tmpdir, "model.keras"),
                history_save_path=os.path.join(tmpdir, "history.json"),
                config_save_path=os.path.join(tmpdir, "config.json"),
                seed=42,
                feature_names=feature_names,
            )
            assert "val_loss" in history
            assert len(history["loss"]) == 2
            assert model is not None

    def test_config_saves_feature_names(self) -> None:
        x_train, _, y_train, _, feature_names = generate_synthetic_data(
            n_samples=200, n_features=4, seed=42
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "config.json")
            train_model(
                x_train=x_train,
                y_train=y_train,
                hidden_layers=[4],
                epochs=1,
                batch_size=32,
                model_save_path=os.path.join(tmpdir, "model.keras"),
                history_save_path=os.path.join(tmpdir, "history.json"),
                config_save_path=config_path,
                feature_names=feature_names,
                preprocessing_config={
                    "preprocessor_path": "models/preprocessing_objects/preprocessor.pkl",
                    "description": "StandardScaler on numerical features",
                },
            )
            with open(config_path) as f:
                config = json.load(f)
            assert config["feature_names"] == feature_names
            assert "preprocessing" in config
            assert "preprocessor_path" in config["preprocessing"]

    def test_balanced_class_weight_string(self) -> None:
        x_train, _, y_train, _, _ = generate_synthetic_data(
            n_samples=200, n_features=4, imbalance_ratio=0.1, seed=42
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model, history = train_model(
                x_train=x_train,
                y_train=y_train,
                hidden_layers=[4],
                epochs=1,
                batch_size=32,
                class_weight="balanced",
                model_save_path=os.path.join(tmpdir, "model.keras"),
                history_save_path=os.path.join(tmpdir, "history.json"),
                config_save_path=os.path.join(tmpdir, "config.json"),
            )
            assert model is not None

    def test_model_save_and_load(self) -> None:
        x_train, _, y_train, _, _ = generate_synthetic_data(
            n_samples=200, n_features=4, seed=42
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.keras")
            model, _ = train_model(
                x_train=x_train,
                y_train=y_train,
                hidden_layers=[4],
                epochs=1,
                batch_size=32,
                model_save_path=model_path,
                history_save_path=os.path.join(tmpdir, "history.json"),
                config_save_path=os.path.join(tmpdir, "config.json"),
            )
            loaded_model = load_saved_model(model_path)
            x_sample = x_train[:5]
            original_preds = model.predict(x_sample, verbose=0)
            loaded_preds = loaded_model.predict(x_sample, verbose=0)
            np.testing.assert_array_almost_equal(original_preds, loaded_preds)


class TestEvaluation:
    """Tests for evaluation metrics."""

    def test_calculate_metrics(self) -> None:
        y_true = np.array([0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 0])
        y_proba = np.array([0.1, 0.2, 0.6, 0.8, 0.4])

        metrics = calculate_metrics(y_true, y_pred, y_proba)

        expected_keys = {
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "pr_auc",
            "confusion_matrix",
        }
        assert expected_keys.issubset(set(metrics.keys()))
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["roc_auc"] <= 1

    def test_calculate_metrics_single_class(self) -> None:
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0])
        y_proba = np.array([0.1, 0.2, 0.1, 0.3])

        metrics = calculate_metrics(y_true, y_pred, y_proba)
        assert "accuracy" in metrics
        assert metrics["precision"] is None
        assert metrics["roc_auc"] is None

    def test_calculate_metrics_with_threshold(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.2, 0.4, 0.6, 0.8])
        metrics_05 = calculate_metrics(y_true, y_true, y_prob, threshold=0.5)
        metrics_03 = calculate_metrics(y_true, y_true, y_prob, threshold=0.3)
        assert metrics_03["recall"] >= metrics_05["recall"]

    def test_compare_models_with_save(self) -> None:
        results = {
            "ModelA": {"accuracy": 0.9, "precision": 0.8, "recall": 0.7,
                       "f1_score": 0.75, "roc_auc": 0.85, "pr_auc": 0.6},
            "ModelB": {"accuracy": 0.85, "precision": 0.7, "recall": 0.8,
                       "f1_score": 0.74, "roc_auc": 0.82, "pr_auc": 0.55},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "comparison.csv")
            df = compare_models(results, save_path=save_path)
            assert df.shape == (2, 6)
            assert os.path.exists(save_path)

    def test_save_metrics(self) -> None:
        metrics = {"accuracy": 0.95, "f1_score": 0.8, "threshold": 0.5}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "metrics.json")
            save_metrics(metrics, path)
            with open(path) as f:
                loaded = json.load(f)
            assert loaded["accuracy"] == 0.95


class TestPredict:
    """Tests for prediction functions."""

    def test_predict_single_array(self) -> None:
        model = build_model(input_dim=4, hidden_layers=[8, 4])
        features = np.array([0.5, 0.3, 0.7, 0.1])
        feature_names = ["feat_0", "feat_1", "feat_2", "feat_3"]

        result = predict_single(
            model=model,
            input_data=features,
            feature_names=feature_names,
        )

        assert "failure_probability" in result
        assert "prediction" in result
        assert "status" in result
        assert 0 <= result["failure_probability"] <= 1
        assert result["prediction"] in (0, 1)
        assert result["status"] in ("Normal", "Failure predicted")

    def test_predict_single_dict(self) -> None:
        model = build_model(input_dim=3, hidden_layers=[4])
        feature_names = ["temp", "speed", "torque"]
        input_dict = {"temp": 0.5, "speed": 0.3, "torque": 0.7}

        result = predict_single(
            model=model,
            input_data=input_dict,
            feature_names=feature_names,
        )
        assert result["prediction"] in (0, 1)

    def test_predict_single_missing_feature_raises(self) -> None:
        model = build_model(input_dim=3, hidden_layers=[4])
        feature_names = ["temp", "speed", "torque"]
        input_dict = {"temp": 0.5, "speed": 0.3}

        with pytest.raises(ValueError, match="Missing"):
            predict_single(model=model, input_data=input_dict,
                           feature_names=feature_names)

    def test_predict_single_custom_threshold(self) -> None:
        model = build_model(input_dim=4, hidden_layers=[8, 4])
        features = np.array([0.5, 0.3, 0.7, 0.1])
        feature_names = ["feat_0", "feat_1", "feat_2", "feat_3"]

        result = predict_single(
            model=model,
            input_data=features,
            feature_names=feature_names,
            threshold=0.9,
        )
        assert "failure_probability" in result

    def test_predict_single_with_preprocessor(self) -> None:
        from sklearn.preprocessing import StandardScaler

        model = build_model(input_dim=4, hidden_layers=[4])
        feature_names = ["f0", "f1", "f2", "f3"]

        scaler = StandardScaler()
        scaler.fit(np.random.rand(50, 4))

        result = predict_single(
            model=model,
            input_data=np.array([1.0, 2.0, 3.0, 4.0]),
            feature_names=feature_names,
            preprocessor=scaler,
        )
        assert 0 <= result["failure_probability"] <= 1

    def test_predict_batch(self) -> None:
        model = build_model(input_dim=3, hidden_layers=[4])
        feature_names = ["a", "b", "c"]
        df = pd.DataFrame(np.random.rand(10, 3), columns=feature_names)

        result_df = predict_batch(model, df, feature_names)
        assert len(result_df) == 10
        assert "failure_probability" in result_df.columns
        assert "prediction" in result_df.columns
        assert "status" in result_df.columns

    def test_get_failure_probability_with_preprocessor(self) -> None:
        from sklearn.preprocessing import StandardScaler

        model = build_model(input_dim=4, hidden_layers=[4])
        scaler = StandardScaler()
        scaler.fit(np.random.rand(50, 4))

        x_raw = np.random.rand(5, 4)
        probs = get_failure_probability(model, x_raw, preprocessor=scaler)
        assert probs.shape == (5,)
        assert np.all((probs >= 0) & (probs <= 1))

    def test_make_shap_predict_fn(self) -> None:
        model = build_model(input_dim=4, hidden_layers=[4])
        predict_fn = make_shap_predict_fn(model)
        x = np.random.rand(5, 4).astype(np.float32)
        probs = predict_fn(x)
        assert probs.shape == (5,)
        assert np.all((probs >= 0) & (probs <= 1))

    def test_make_shap_predict_fn_with_preprocessor(self) -> None:
        from sklearn.preprocessing import StandardScaler

        model = build_model(input_dim=4, hidden_layers=[4])
        scaler = StandardScaler()
        scaler.fit(np.random.rand(50, 4))

        predict_fn = make_shap_predict_fn(model, preprocessor=scaler)
        x_raw = np.random.rand(5, 4)
        probs = predict_fn(x_raw)
        assert probs.shape == (5,)

    def test_feature_order_consistency(self) -> None:
        model = build_model(input_dim=3, hidden_layers=[4])
        feature_names = ["temp", "speed", "torque"]

        input_ordered = {"temp": 1.0, "speed": 2.0, "torque": 3.0}
        input_shuffled = {"torque": 3.0, "temp": 1.0, "speed": 2.0}

        result_a = predict_single(model, input_ordered, feature_names)
        result_b = predict_single(model, input_shuffled, feature_names)

        assert result_a["failure_probability"] == result_b["failure_probability"]
