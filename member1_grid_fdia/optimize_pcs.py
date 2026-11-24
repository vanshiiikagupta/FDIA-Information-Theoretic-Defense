
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

from member1_grid_fdia.physical_score import calculate_pcs

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def main():
    print("\n===== PCS THRESHOLD OPTIMIZATION =====")

    normal = pd.read_csv(DATA_DIR / "normal_telemetry.csv")
    attacked = pd.read_csv(DATA_DIR / "fdia_telemetry.csv")

    # Calibration: normal-only snapshots 0-199
    calibration = calculate_pcs(
        normal[normal["sample_id"] < 200]
    )

    # Validation: labelled snapshots 200-399
    validation = calculate_pcs(
        attacked[
            (attacked["sample_id"] >= 200)
            & (attacked["sample_id"] < 400)
        ]
    )

    # Test: labelled snapshots 400-999
    test = calculate_pcs(
        attacked[attacked["sample_id"] >= 400]
    )

    quantiles = np.arange(0.80, 1.00, 0.01)

    records = []

    for q in quantiles:
        threshold = float(calibration["pcs"].quantile(q))

        predicted = (
            validation["pcs"] > threshold
        ).astype(int)

        actual = validation["actual_attack"]

        records.append({
            "quantile": round(float(q), 2),
            "threshold": threshold,
            "precision": precision_score(
                actual, predicted, zero_division=0
            ),
            "recall": recall_score(
                actual, predicted, zero_division=0
            ),
            "f1_score": f1_score(
                actual, predicted, zero_division=0
            ),
        })

    tuning = pd.DataFrame(records)

    best = tuning.sort_values(
        ["f1_score", "precision"],
        ascending=False,
    ).iloc[0]

    best_threshold = float(best["threshold"])

    test_predicted = (
        test["pcs"] > best_threshold
    ).astype(int)

    test_actual = test["actual_attack"]

    print("\n===== BEST VALIDATION THRESHOLD =====")
    print(f"Quantile: {best['quantile']:.2f}")
    print(f"Threshold: {best_threshold:.4f}")
    print(f"Validation F1: {best['f1_score']:.4f}")

    print("\n===== FINAL TEST RESULTS =====")
    print(
        "Accuracy:",
        round(accuracy_score(test_actual, test_predicted), 4),
    )
    print(
        "Precision:",
        round(precision_score(
            test_actual, test_predicted, zero_division=0
        ), 4),
    )
    print(
        "Recall:",
        round(recall_score(
            test_actual, test_predicted, zero_division=0
        ), 4),
    )
    print(
        "F1-score:",
        round(f1_score(
            test_actual, test_predicted, zero_division=0
        ), 4),
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tuning.to_csv(
        RESULTS_DIR / "pcs_threshold_tuning.csv",
        index=False,
    )

    print("\nThreshold tuning results saved!")


if __name__ == "__main__":
    main()
