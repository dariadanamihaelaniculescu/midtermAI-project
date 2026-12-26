"""Data preprocessing pipeline for AI4I 2020 Predictive Maintenance dataset.

Runnable from project root:
    python -m src.member1.preprocessing

Importable in notebooks:
    from src.member1.preprocessing import load_data, inspect_data, ...

Reference: Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset.
UCI Machine Learning Repository.
"""

import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SCALER_PATH = PROJECT_ROOT / "models" / "preprocessing_objects" / "scaler.joblib"

TARGET_COL_ORIGINAL = "Machine failure"
FAILURE_MODE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
EXCLUDE_FROM_INPUT = {"UDI", "Product ID", "Machine failure", *FAILURE_MODE_COLS}

ORIGINAL_SENSOR_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

RENAME_MAP = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

SENSOR_COLS = list(RENAME_MAP.values())
TYPE_COLS = ["type_L", "type_M", "type_H"]
ENGINEERED_COLS = ["temp_diff", "power", "strain"]
NUMERIC_COLS_TO_SCALE = SENSOR_COLS + ENGINEERED_COLS
ALL_FEATURE_COLS = SENSOR_COLS + TYPE_COLS + ENGINEERED_COLS
TARGET_COL_CLEAN = "machine_failure"

RANDOM_STATE = 42
EXPECTED_ROWS = 10_000
EXPECTED_FAILURES = 339


# ---------------------------------------------------------------------------
# Step 1: Load and check
# ---------------------------------------------------------------------------
def load_data(path: Path | None = None) -> pd.DataFrame:
    """Load the raw CSV dataset.

    Args:
        path: Path to the CSV file. Defaults to data/raw/ai4i2020.csv.

    Returns:
        Raw DataFrame with all original columns.
    """
    if path is None:
        path = RAW_DATA_PATH
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    logger.info("Loaded %d rows, %d columns from %s", len(df), len(df.columns), path.name)
    return df


def inspect_data(df: pd.DataFrame) -> dict[str, Any]:
    """Report shape, dtypes, missing values, duplicates, and class balance.

    Args:
        df: Raw DataFrame.

    Returns:
        Dictionary with inspection results.
    """
    info: dict[str, Any] = {}

    info["shape"] = df.shape
    info["dtypes"] = df.dtypes.astype(str).to_dict()
    info["missing"] = df.isnull().sum().to_dict()
    info["total_missing"] = int(df.isnull().sum().sum())
    info["duplicates"] = int(df.duplicated().sum())

    target_counts = df[TARGET_COL_ORIGINAL].value_counts().sort_index()
    info["class_balance"] = target_counts.to_dict()
    info["failure_count"] = int(target_counts.get(1, 0))
    info["failure_rate_pct"] = round(target_counts.get(1, 0) / len(df) * 100, 2)

    logger.info("Shape: %s", info["shape"])
    logger.info("Missing values: %d total", info["total_missing"])
    logger.info("Duplicate rows: %d", info["duplicates"])
    logger.info(
        "Class balance: %d no-failure, %d failure (%.2f%%)",
        target_counts.get(0, 0),
        info["failure_count"],
        info["failure_rate_pct"],
    )

    if info["shape"][0] != EXPECTED_ROWS:
        logger.warning(
            "Row count %d differs from expected %d",
            info["shape"][0], EXPECTED_ROWS,
        )
    if info["failure_count"] != EXPECTED_FAILURES:
        logger.warning(
            "Failure count %d differs from expected %d (paper: 339 / 3.39%%)",
            info["failure_count"], EXPECTED_FAILURES,
        )

    return info


def check_failure_disagreements(df: pd.DataFrame) -> pd.DataFrame:
    """Find rows where Machine failure disagrees with failure mode columns.

    Two types of disagreement:
        - failure_no_mode: Machine failure=1 but all five modes are 0.
        - mode_no_failure: Machine failure=0 but at least one mode is 1.

    Args:
        df: Raw DataFrame.

    Returns:
        DataFrame of disagreement rows with a 'disagreement_type' column.
    """
    any_mode = df[FAILURE_MODE_COLS].max(axis=1)
    target = df[TARGET_COL_ORIGINAL]

    type_a_mask = (target == 1) & (any_mode == 0)
    type_b_mask = (target == 0) & (any_mode == 1)

    disagreements = df[type_a_mask | type_b_mask].copy()
    disagreements["disagreement_type"] = np.where(
        type_a_mask[disagreements.index],
        "failure_no_mode",
        "mode_no_failure",
    )

    n_a = int(type_a_mask.sum())
    n_b = int(type_b_mask.sum())
    logger.info(
        "Failure disagreements: %d total (%d failure_no_mode, %d mode_no_failure)",
        len(disagreements), n_a, n_b,
    )
    return disagreements


def report_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Report outliers per sensor column using the IQR method.

    Args:
        df: Raw DataFrame.

    Returns:
        Summary DataFrame with IQR bounds and outlier counts per feature.
    """
    records = []
    for col in ORIGINAL_SENSOR_COLS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_below = int((df[col] < lower).sum())
        n_above = int((df[col] > upper).sum())
        records.append({
            "feature": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "n_below": n_below,
            "n_above": n_above,
            "total_outliers": n_below + n_above,
        })
    summary = pd.DataFrame(records)
    logger.info("Outlier summary:\n%s", summary.to_string(index=False))
    return summary


# ---------------------------------------------------------------------------
# Step 2: EDA plots
# ---------------------------------------------------------------------------
def plot_class_balance(
    df: pd.DataFrame, save_dir: Path | None = None,
) -> plt.Figure:
    """Bar chart of target class distribution.

    Args:
        df: Raw DataFrame.
        save_dir: Directory to save the plot. None to skip saving.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET_COL_ORIGINAL].value_counts().sort_index()
    bars = ax.bar(
        ["No Failure (0)", "Failure (1)"],
        counts.values,
        color=["#2ecc71", "#e74c3c"],
        edgecolor="black",
    )
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{count}\n({count / len(df) * 100:.1f}%)",
            ha="center", fontsize=10,
        )
    ax.set_title("Class Balance: Machine Failure", fontsize=13)
    ax.set_ylabel("Count")
    ax.set_xlabel("Class")
    fig.tight_layout()
    if save_dir is not None:
        _save_fig(fig, Path(save_dir) / "class_balance.png")
    return fig


def plot_feature_distributions(
    df: pd.DataFrame, save_dir: Path | None = None,
) -> plt.Figure:
    """Histograms of sensor features split by failure / no failure.

    Args:
        df: Raw DataFrame.
        save_dir: Directory to save the plot.

    Returns:
        Matplotlib Figure.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    for i, col in enumerate(ORIGINAL_SENSOR_COLS):
        ax = axes_flat[i]
        for label, color, name in [
            (0, "#2ecc71", "No Failure"),
            (1, "#e74c3c", "Failure"),
        ]:
            subset = df[df[TARGET_COL_ORIGINAL] == label][col]
            ax.hist(subset, bins=40, alpha=0.6, color=color, label=name, density=True)
        ax.set_title(col, fontsize=11)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    axes_flat[5].set_visible(False)
    fig.suptitle("Feature Distributions by Failure Status", fontsize=14, y=1.01)
    fig.tight_layout()
    if save_dir is not None:
        _save_fig(fig, Path(save_dir) / "feature_distributions.png")
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, save_dir: Path | None = None,
) -> plt.Figure:
    """Correlation heatmap of the five numeric sensor features.

    Args:
        df: Raw DataFrame.
        save_dir: Directory to save the plot.

    Returns:
        Matplotlib Figure.
    """
    corr = df[ORIGINAL_SENSOR_COLS].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, square=True, ax=ax, linewidths=0.5,
    )
    ax.set_title("Correlation Heatmap: Numeric Sensor Features", fontsize=13)
    fig.tight_layout()
    if save_dir is not None:
        _save_fig(fig, Path(save_dir) / "correlation_heatmap.png")
    return fig


def plot_failure_rate_by_type(
    df: pd.DataFrame, save_dir: Path | None = None,
) -> plt.Figure:
    """Bar chart of failure rate by product Type (L, M, H).

    Args:
        df: Raw DataFrame.
        save_dir: Directory to save the plot.

    Returns:
        Matplotlib Figure.
    """
    grouped = df.groupby("Type")[TARGET_COL_ORIGINAL].agg(["sum", "count"])
    grouped["rate"] = grouped["sum"] / grouped["count"] * 100
    grouped = grouped.loc[["L", "M", "H"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        grouped.index, grouped["rate"],
        color=["#3498db", "#f39c12", "#e74c3c"], edgecolor="black",
    )
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{row['rate']:.1f}%\n({int(row['sum'])}/{int(row['count'])})",
            ha="center", fontsize=9,
        )
    ax.set_title("Failure Rate by Product Type", fontsize=13)
    ax.set_ylabel("Failure Rate (%)")
    ax.set_xlabel("Product Type")
    fig.tight_layout()
    if save_dir is not None:
        _save_fig(fig, Path(save_dir) / "failure_rate_by_type.png")
    return fig


def plot_failure_mode_counts(
    df: pd.DataFrame, save_dir: Path | None = None,
) -> plt.Figure:
    """Bar chart counting each of the five failure modes.

    Args:
        df: Raw DataFrame.
        save_dir: Directory to save the plot.

    Returns:
        Matplotlib Figure.
    """
    counts = df[FAILURE_MODE_COLS].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color="#e67e22", edgecolor="black")
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            str(int(count)),
            ha="center", fontsize=10,
        )
    ax.set_title("Failure Mode Counts", fontsize=13)
    ax.set_ylabel("Count")
    ax.set_xlabel("Failure Mode")
    fig.tight_layout()
    if save_dir is not None:
        _save_fig(fig, Path(save_dir) / "failure_mode_counts.png")
    return fig


def plot_torque_vs_speed(
    df: pd.DataFrame, save_dir: Path | None = None,
) -> plt.Figure:
    """Scatter plot of torque vs rotational speed, coloured by failure.

    Args:
        df: Raw DataFrame.
        save_dir: Directory to save the plot.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, color, marker, size, name in [
        (0, "#2ecc71", ".", 15, "No Failure"),
        (1, "#e74c3c", "x", 40, "Failure"),
    ]:
        subset = df[df[TARGET_COL_ORIGINAL] == label]
        ax.scatter(
            subset["Rotational speed [rpm]"],
            subset["Torque [Nm]"],
            c=color, marker=marker, alpha=0.5, s=size, label=name,
        )
    ax.set_title("Torque vs Rotational Speed by Failure Status", fontsize=13)
    ax.set_xlabel("Rotational Speed (rpm)")
    ax.set_ylabel("Torque (Nm)")
    ax.legend()
    fig.tight_layout()
    if save_dir is not None:
        _save_fig(fig, Path(save_dir) / "torque_vs_speed.png")
    return fig


def _save_fig(fig: plt.Figure, path: Path) -> None:
    """Save a figure to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    logger.info("Saved %s", path)


# ---------------------------------------------------------------------------
# Step 3: Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build the 11-feature matrix, target series, and failure-mode frame.

    Features (11 total):
        Sensor (5):      air_temp_k, process_temp_k, rotational_speed_rpm,
                         torque_nm, tool_wear_min
        Type one-hot (3): type_L, type_M, type_H
        Engineered (3):   temp_diff, power, strain

    Args:
        df: Raw DataFrame with original column names.

    Returns:
        features:       DataFrame with ALL_FEATURE_COLS (11 columns).
        target:         Series named 'machine_failure'.
        failure_modes:  DataFrame with UDI + 5 failure mode columns.
    """
    target = df[TARGET_COL_ORIGINAL].rename(TARGET_COL_CLEAN)

    failure_modes = df[["UDI"] + FAILURE_MODE_COLS].copy()

    sensors = df[ORIGINAL_SENSOR_COLS].rename(columns=RENAME_MAP)

    type_dummies = pd.get_dummies(df["Type"], prefix="type").astype(int)
    for col in TYPE_COLS:
        if col not in type_dummies.columns:
            type_dummies[col] = 0
    type_dummies = type_dummies[TYPE_COLS]

    temp_diff = sensors["process_temp_k"] - sensors["air_temp_k"]
    power = sensors["torque_nm"] * sensors["rotational_speed_rpm"] * 2 * math.pi / 60
    strain = sensors["torque_nm"] * sensors["tool_wear_min"]

    engineered = pd.DataFrame({
        "temp_diff": temp_diff,
        "power": power,
        "strain": strain,
    })

    features = pd.concat([sensors, type_dummies, engineered], axis=1)
    features = features[ALL_FEATURE_COLS]

    logger.info("Engineered %d features: %s", len(ALL_FEATURE_COLS), ALL_FEATURE_COLS)
    return features, target, failure_modes


# ---------------------------------------------------------------------------
# Step 4: Split and scale
# ---------------------------------------------------------------------------
def split_data(
    features: pd.DataFrame,
    target: pd.Series,
    failure_modes: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, pd.DataFrame | pd.Series]]:
    """Stratified 70/15/15 train / validation / test split.

    Args:
        features:      Feature DataFrame (11 columns).
        target:        Target Series.
        failure_modes: Failure-mode DataFrame with UDI column.
        random_state:  Random seed for reproducibility.

    Returns:
        Dict with keys 'train', 'val', 'test'. Each value is a dict
        containing 'features', 'target', and 'failure_modes', all
        reset-indexed and in the same row order.
    """
    idx_train, idx_temp = train_test_split(
        features.index,
        test_size=0.30,
        random_state=random_state,
        stratify=target,
    )
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=target.loc[idx_temp],
    )

    splits: dict[str, dict[str, Any]] = {}
    for name, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        splits[name] = {
            "features": features.loc[idx].reset_index(drop=True),
            "target": target.loc[idx].reset_index(drop=True),
            "failure_modes": failure_modes.loc[idx].reset_index(drop=True),
        }
        fr = splits[name]["target"].mean() * 100
        logger.info("Split '%s': %d rows, failure rate %.2f%%", name, len(idx), fr)

    return splits


def scale_features(
    splits: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], StandardScaler]:
    """Fit StandardScaler on training numeric columns, transform all splits.

    Scales the 8 numeric columns (5 sensor + 3 engineered) and leaves
    the 3 one-hot Type columns as 0/1.

    Args:
        splits: Output of split_data(). Modified in place by adding
                a 'features_scaled' key to each split.

    Returns:
        Tuple of (splits, fitted_scaler).
    """
    scaler = StandardScaler()

    train_numeric = splits["train"]["features"][NUMERIC_COLS_TO_SCALE]
    scaler.fit(train_numeric)
    logger.info(
        "Scaler fitted on %d training rows, %d numeric columns",
        len(train_numeric), len(NUMERIC_COLS_TO_SCALE),
    )

    for name in ["train", "val", "test"]:
        df = splits[name]["features"].copy()
        df[NUMERIC_COLS_TO_SCALE] = scaler.transform(df[NUMERIC_COLS_TO_SCALE])
        splits[name]["features_scaled"] = df

    return splits, scaler


def compute_class_weights_dict(y_train: pd.Series) -> dict[str, float]:
    """Compute balanced class weights from the training target.

    Args:
        y_train: Training target Series (0s and 1s).

    Returns:
        Dict mapping class label (as string) to weight.
    """
    classes = np.array([0, 1])
    weights = compute_class_weight("balanced", classes=classes, y=y_train.values)
    cw = {str(int(c)): float(round(w, 6)) for c, w in zip(classes, weights)}
    logger.info("Class weights: %s", cw)
    return cw


# ---------------------------------------------------------------------------
# Step 5: Save
# ---------------------------------------------------------------------------
def save_outputs(
    splits: dict[str, dict[str, Any]],
    scaler: StandardScaler,
    class_weights: dict[str, float],
    processed_dir: Path | None = None,
    scaler_path: Path | None = None,
) -> None:
    """Save all processed data, scaler, and metadata files.

    Output files in processed_dir:
        {train,val,test}_scaled.csv    — scaled features + target
        {train,val,test}_unscaled.csv  — unscaled features + target
        {train,val,test}_failure_modes.csv — UDI + 5 failure mode columns
        class_weights.json
        feature_names.json

    Scaler saved to scaler_path.

    Args:
        splits:        Output of scale_features().
        scaler:        Fitted StandardScaler.
        class_weights: Dict of class weights.
        processed_dir: Output directory for CSVs and JSONs.
        scaler_path:   Output path for the scaler.
    """
    if processed_dir is None:
        processed_dir = PROCESSED_DIR
    if scaler_path is None:
        scaler_path = SCALER_PATH
    processed_dir = Path(processed_dir)
    scaler_path = Path(scaler_path)

    processed_dir.mkdir(parents=True, exist_ok=True)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    for name in ["train", "val", "test"]:
        s = splits[name]

        scaled_df = s["features_scaled"].copy()
        scaled_df[TARGET_COL_CLEAN] = s["target"].values
        scaled_df.to_csv(processed_dir / f"{name}_scaled.csv", index=False)

        unscaled_df = s["features"].copy()
        unscaled_df[TARGET_COL_CLEAN] = s["target"].values
        unscaled_df.to_csv(processed_dir / f"{name}_unscaled.csv", index=False)

        s["failure_modes"].to_csv(
            processed_dir / f"{name}_failure_modes.csv", index=False,
        )

    logger.info("Saved CSVs to %s", processed_dir)

    with open(processed_dir / "class_weights.json", "w") as f:
        json.dump(class_weights, f, indent=2)
    logger.info("Saved class_weights.json")

    with open(processed_dir / "feature_names.json", "w") as f:
        json.dump(ALL_FEATURE_COLS, f, indent=2)
    logger.info("Saved feature_names.json")

    joblib.dump(scaler, scaler_path)
    logger.info("Saved scaler to %s", scaler_path)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def verify_outputs(
    splits: dict[str, dict[str, Any]],
    processed_dir: Path | None = None,
) -> None:
    """Run all verification checks. Raises AssertionError on failure.

    Checks:
        1. Split sizes are 7000 / 1500 / 1500.
        2. Failure rate is similar across splits (~3.4%).
        3. No UDI overlap between splits.
        4. No excluded column in model inputs.
        5. No NaN or Inf values.
        6. Scaled training numeric features have mean ~0, std ~1.
        7. One-hot columns remain 0/1 after scaling.
        8. Row order matches across scaled, unscaled, and failure-mode files.
        9. Feature count is 11.
        10. UDI never appears as a model input column.

    Args:
        splits:        Output of scale_features().
        processed_dir: Directory where CSVs were saved.
    """
    if processed_dir is None:
        processed_dir = PROCESSED_DIR
    processed_dir = Path(processed_dir)

    expected_sizes = {"train": 7000, "val": 1500, "test": 1500}
    for name, expected in expected_sizes.items():
        actual = len(splits[name]["features"])
        assert actual == expected, f"{name} size {actual}, expected {expected}"
    logger.info("PASS: Split sizes are 7000 / 1500 / 1500")

    for name in ["train", "val", "test"]:
        rate = splits[name]["target"].mean() * 100
        assert 2.0 < rate < 5.0, f"'{name}' failure rate {rate:.2f}% out of range"
    logger.info("PASS: Failure rates similar across splits")

    udi_sets = {
        n: set(splits[n]["failure_modes"]["UDI"].values)
        for n in ["train", "val", "test"]
    }
    assert len(udi_sets["train"] & udi_sets["val"]) == 0, "train/val UDI overlap"
    assert len(udi_sets["train"] & udi_sets["test"]) == 0, "train/test UDI overlap"
    assert len(udi_sets["val"] & udi_sets["test"]) == 0, "val/test UDI overlap"
    total_udi = sum(len(s) for s in udi_sets.values())
    assert total_udi == EXPECTED_ROWS, f"Total UDIs {total_udi} != {EXPECTED_ROWS}"
    logger.info("PASS: No row overlap between splits")

    for name in ["train", "val", "test"]:
        cols = set(splits[name]["features"].columns)
        leaked = cols & EXCLUDE_FROM_INPUT
        assert not leaked, f"Excluded columns in {name}: {leaked}"
        assert "UDI" not in cols, f"UDI found in {name} features"
    logger.info("PASS: No excluded columns in feature inputs")

    for name in ["train", "val", "test"]:
        for key in ["features", "features_scaled"]:
            df = splits[name][key]
            assert not df.isnull().any().any(), f"NaN in {name}/{key}"
            assert not np.isinf(df.select_dtypes(include=[np.number]).values).any(), (
                f"Inf in {name}/{key}"
            )
        assert not splits[name]["target"].isnull().any(), f"NaN in {name}/target"
    logger.info("PASS: No missing or infinite values")

    train_scaled = splits["train"]["features_scaled"][NUMERIC_COLS_TO_SCALE]
    means = train_scaled.mean()
    stds = train_scaled.std()
    for col in NUMERIC_COLS_TO_SCALE:
        assert abs(means[col]) < 0.01, f"Mean of {col}: {means[col]:.6f}"
        assert abs(stds[col] - 1.0) < 0.02, f"Std of {col}: {stds[col]:.6f}"
    logger.info("PASS: Scaled training numeric features have mean~0, std~1")

    for name in ["train", "val", "test"]:
        for col in TYPE_COLS:
            vals = set(splits[name]["features_scaled"][col].unique())
            assert vals.issubset({0, 1}), f"{name}/{col} not binary: {vals}"
    logger.info("PASS: One-hot columns remain 0/1 in scaled data")

    for name in ["train", "val", "test"]:
        scaled_csv = pd.read_csv(processed_dir / f"{name}_scaled.csv")
        unscaled_csv = pd.read_csv(processed_dir / f"{name}_unscaled.csv")
        fm_csv = pd.read_csv(processed_dir / f"{name}_failure_modes.csv")
        assert len(scaled_csv) == len(unscaled_csv) == len(fm_csv), (
            f"Row count mismatch in {name} files"
        )
        np.testing.assert_array_equal(
            scaled_csv[TARGET_COL_CLEAN].values,
            unscaled_csv[TARGET_COL_CLEAN].values,
            err_msg=f"Target mismatch: {name} scaled vs unscaled",
        )
        np.testing.assert_array_equal(
            fm_csv["UDI"].values,
            splits[name]["failure_modes"]["UDI"].values,
            err_msg=f"UDI order mismatch: {name} failure_modes",
        )
    logger.info("PASS: Row order consistent across scaled/unscaled/failure_modes")

    for name in ["train", "val", "test"]:
        n_feat = len(splits[name]["features"].columns)
        assert n_feat == 11, f"{name} has {n_feat} features, expected 11"
    logger.info("PASS: All splits have exactly 11 features")

    logger.info("ALL VERIFICATION CHECKS PASSED")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full preprocessing pipeline end-to-end."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )

    logger.info("=" * 60)
    logger.info("STEP 1: Load and check")
    logger.info("=" * 60)
    df = load_data()
    inspect_data(df)
    check_failure_disagreements(df)
    report_outliers(df)

    logger.info("=" * 60)
    logger.info("STEP 2: EDA plots")
    logger.info("=" * 60)
    for plot_fn in [
        plot_class_balance,
        plot_feature_distributions,
        plot_correlation_heatmap,
        plot_failure_rate_by_type,
        plot_failure_mode_counts,
        plot_torque_vs_speed,
    ]:
        plot_fn(df, FIGURES_DIR)
        plt.close("all")

    logger.info("=" * 60)
    logger.info("STEP 3: Feature engineering")
    logger.info("=" * 60)
    features, target, failure_modes = engineer_features(df)

    logger.info("=" * 60)
    logger.info("STEP 4: Split and scale")
    logger.info("=" * 60)
    splits = split_data(features, target, failure_modes)
    splits, scaler = scale_features(splits)
    class_weights = compute_class_weights_dict(splits["train"]["target"])

    logger.info("=" * 60)
    logger.info("STEP 5: Save outputs")
    logger.info("=" * 60)
    save_outputs(splits, scaler, class_weights)

    logger.info("=" * 60)
    logger.info("VERIFICATION")
    logger.info("=" * 60)
    verify_outputs(splits)

    logger.info("=" * 60)
    logger.info("PREPROCESSING COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
