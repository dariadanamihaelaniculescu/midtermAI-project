"""Neural network model for predictive maintenance binary classification."""

import io
import logging
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


def build_model(
    input_dim: int,
    hidden_layers: list[int] | None = None,
    learning_rate: float = 0.001,
    activation: str = "relu",
    output_activation: str = "sigmoid",
    dropout_rate: float = 0.0,
    optimizer: "keras.optimizers.Optimizer | None" = None,
) -> keras.Model:
    """Build and compile a configurable binary classification ANN.

    Args:
        input_dim: Number of input features.
        hidden_layers: List of neuron counts per hidden layer.
            Defaults to [32, 16].
        learning_rate: Learning rate for the Adam optimizer.
        activation: Activation function for hidden layers.
        output_activation: Activation function for the output layer.
        dropout_rate: Dropout rate applied after each hidden layer.
            Set to 0.0 to disable dropout.
        optimizer: Optional pre-configured Keras optimizer instance.
            When None, Adam with learning_rate is used.

    Returns:
        A compiled Keras Sequential model.
    """
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim}")

    if hidden_layers is None:
        hidden_layers = [32, 16]

    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(input_dim,)))

    for i, units in enumerate(hidden_layers):
        model.add(keras.layers.Dense(units, activation=activation, name=f"hidden_{i}"))
        if dropout_rate > 0.0:
            model.add(keras.layers.Dropout(dropout_rate, name=f"dropout_{i}"))

    model.add(keras.layers.Dense(1, activation=output_activation, name="output"))

    if optimizer is None:
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc_roc", curve="ROC"),
            keras.metrics.AUC(name="auc_pr", curve="PR"),
        ],
    )

    logger.info(
        "Built model: input_dim=%d, hidden_layers=%s, lr=%s, dropout=%s",
        input_dim,
        hidden_layers,
        learning_rate,
        dropout_rate,
    )
    return model


def load_saved_model(model_path: str | Path) -> keras.Model:
    """Load a previously saved Keras model from disk.

    Args:
        model_path: Path to the saved model file (.keras format).

    Returns:
        The loaded Keras model.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = keras.models.load_model(model_path)
    logger.info("Loaded model from %s", model_path)
    return model


def get_model_summary(model: keras.Model) -> str:
    """Return the model summary as a string.

    Args:
        model: A Keras model.

    Returns:
        Human-readable model summary.
    """
    buf = io.StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    return buf.getvalue()
