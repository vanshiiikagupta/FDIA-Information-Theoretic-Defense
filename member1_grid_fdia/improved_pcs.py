
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def fit_reference(train):
    normal = train[train["label"] == 0]

    reference = normal.groupby("bus_id")[
        "measured_voltage"
    ].agg(["mean", "std"])

    reference["std"] = reference["std"].clip(
        lower=0.001
    )

    return reference


def calculate_scores(df, reference):
    data = df.copy()

    data["reference"] = data["bus_id"].map(
        reference["mean"]
    )

    data["scale"] = data["bus_id"].map(
        reference["std"]
    )

    data["residual_sq"] = (
        (
            data["measured_voltage"]
            - data["reference"]
        ) / data["scale"]
    ) ** 2

    scores = data.groupby("scenario_id").agg(
        mean_residual=("residual_sq", "mean"),
        actual=("label", "first"),
    ).reset_index()

    scores["pcs"] = np.sqrt(
        scores["mean_residual"]
    )

    return scores


def main():
    print("\n===== IMPROVED STATISTICAL PCS =====")

    train = pd.read_csv(
        DATA_DIR / "benchmark_train.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "benchmark_validation.csv"
    )

    test = pd.read_csv(
        DATA_DIR / "benchmark_test.csv"
    )

    reference = fit_reference(train)

    train_scores = calculate_scores(
        train[train["label"] == 0],
        reference,
    )

    threshold = float(
        train_scores["pcs"].quantile(0.99)
    )

    scores = calculate_scores(
        validation, reference
    )

    scores["predicted"] = (
        scores["pcs"] > threshold
    ).astype(int)

    actual = scores["actual"]
    predicted = scores["predicted"]

    print(f"\nThreshold: {threshold:.4f}")

    print("\n===== VALIDATION METRICS =====")

    print("Accuracy:", round(
        accuracy_score(actual, predicted), 4
    ))

    print("Precision:", round(
        precision_score(
            actual, predicted, zero_division=0
        ), 4
    ))

    print("Recall:", round(
        recall_score(
            actual, predicted, zero_division=0
        ), 4
    ))

    print("F1-score:", round(
        f1_score(
            actual, predicted, zero_division=0
        ), 4
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        actual, predicted, labels=[0, 1]
    ))

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    reference.to_csv(
        RESULTS_DIR / "learned_reference.csv"
    )

    scores.to_csv(
        RESULTS_DIR / "improved_pcs_validation.csv",
        index=False,
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
