
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

NOISE_STD = 0.01
THRESHOLD = 3.0


def detect_anomalies(df, threshold=THRESHOLD):
    """
    Baseline detector using standardized voltage residuals.

    This is a reference-voltage anomaly detector,
    not a full power-system state estimator.
    """
    result = df.copy()

    result["voltage_residual"] = (
        result["measured_voltage"] - result["true_voltage"]
    )

    result["normalized_residual"] = (
        result["voltage_residual"].abs() / NOISE_STD
    )

    result["predicted_attack"] = (
        result["normalized_residual"] > threshold
    ).astype(int)

    return result


def evaluate_detector(df):
    actual = df["label"]
    predicted = df["predicted_attack"]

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

    return metrics, confusion_matrix(
        actual, predicted, labels=[0, 1]
    )


def main():
    print("\n===== BASELINE FDIA ANOMALY DETECTION =====")

    input_path = DATA_DIR / "fdia_telemetry.csv"
    df = pd.read_csv(input_path)

    results = detect_anomalies(df)
    metrics, cm = evaluate_detector(results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        RESULTS_DIR / "baseline_predictions.csv",
        index=False,
    )

    print("\n===== DETECTION METRICS =====")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n===== CONFUSION MATRIX =====")
    print(cm)

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
