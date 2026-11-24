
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


def main():
    print("\n===== PHYSICS REFERENCE VALIDATION =====")

    reference = pd.read_csv(
        RESULTS_DIR / "physics_reference.csv"
    )

    normal = pd.read_csv(
        DATA_DIR / "operating_conditions.csv"
    )

    summary = normal.groupby("bus_id")[
        "voltage_pu"
    ].agg(["mean", "std", "min", "max"])

    summary["measurement_uncertainty"] = np.sqrt(
        summary["std"] ** 2 + 0.01 ** 2
    )

    print("\nVoltage reference and uncertainty:")
    print(summary.round(6).to_string())

    residual = normal["balance_residual_mw"].abs()

    print("\nPhysical consistency checks:")
    print("Reference buses:", len(reference))
    print("Maximum balance residual:", residual.max())
    print("All values finite:",
          np.isfinite(summary.to_numpy()).all())

    summary.to_csv(
        RESULTS_DIR / "physics_voltage_profile.csv"
    )

    print("\nPhysical reference assessment saved.")
    
    train = pd.read_csv(
        DATA_DIR / "benchmark_train.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "benchmark_validation.csv"
    )

    def calculate_scores(df):
        data = df.copy()

        data["reference"] = data["bus_id"].map(
            summary["mean"]
        )

        data["uncertainty"] = data["bus_id"].map(
            summary["measurement_uncertainty"]
        )

        data["residual_sq"] = (
            (data["measured_voltage"] - data["reference"])
            / data["uncertainty"]
        ) ** 2

        scores = data.groupby("scenario_id").agg(
            mean_residual=("residual_sq", "mean"),
            actual=("label", "first"),
        ).reset_index()

        scores["physics_pcs"] = np.sqrt(
            scores["mean_residual"]
        )

        return scores

    calibration = calculate_scores(
        train[train["label"] == 0]
    )

    threshold = float(
        calibration["physics_pcs"].quantile(0.99)
    )

    scores = calculate_scores(validation)

    scores["predicted"] = (
        scores["physics_pcs"] > threshold
    ).astype(int)

    actual = scores["actual"]
    predicted = scores["predicted"]

    print("\n===== PHYSICAL REFERENCE DETECTOR =====")
    print("Threshold:", round(threshold, 4))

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

    scores.to_csv(
        RESULTS_DIR / "physics_pcs_validation.csv",
        index=False,
    )

    print("\nValidation results saved successfully!")



if __name__ == "__main__":
    main()
