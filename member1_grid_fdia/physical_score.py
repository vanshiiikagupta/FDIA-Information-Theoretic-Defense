
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

NOISE_STD = 0.01


def calculate_pcs(df):
    """Calculate voltage consistency score per snapshot."""
    data = df.copy()

    data["standardized_residual_sq"] = (
        (data["measured_voltage"] - data["true_voltage"])
        / NOISE_STD
    ) ** 2

    snapshot = data.groupby("sample_id").agg(
        mean_squared_residual=(
            "standardized_residual_sq", "mean"
        ),
        actual_attack=("label", "max"),
    ).reset_index()

    snapshot["pcs"] = np.sqrt(
        snapshot["mean_squared_residual"]
    )

    return snapshot


def calibrate_threshold(normal_df, quantile=0.99):
    """Choose a threshold using normal-only calibration data."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1")

    normal_scores = calculate_pcs(normal_df)["pcs"]
    return float(normal_scores.quantile(quantile))


def evaluate_pcs(snapshot, threshold):
    result = snapshot.copy()

    result["predicted_attack"] = (
        result["pcs"] > threshold
    ).astype(int)

    actual = result["actual_attack"]
    predicted = result["predicted_attack"]

    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1_score": f1_score(
            actual, predicted, zero_division=0
        ),
    }

    cm = confusion_matrix(actual, predicted, labels=[0, 1])
    return result, metrics, cm


def main():
    print("\n===== PHYSICAL CONSISTENCY SCORE =====")

    normal = pd.read_csv(
        DATA_DIR / "normal_telemetry.csv"
    )

    attacked = pd.read_csv(
        DATA_DIR / "fdia_telemetry.csv"
    )

    # Keep calibration snapshots separate from evaluation.
    calibration = normal[
        normal["sample_id"] < 200
    ]

    evaluation = attacked[
        attacked["sample_id"] >= 200
    ]

    threshold = calibrate_threshold(
        calibration,
        quantile=0.99,
    )

    scores = calculate_pcs(evaluation)
    results, metrics, cm = evaluate_pcs(
        scores, threshold
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        RESULTS_DIR / "pcs_predictions.csv",
        index=False,
    )

    print(f"\nPCS Threshold: {threshold:.4f}")
    print(f"Evaluation Snapshots: {len(results)}")

    print("\n===== PCS METRICS =====")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n===== CONFUSION MATRIX =====")
    print(cm)

    print("\nPCS results saved successfully!")


if __name__ == "__main__":
    main()
