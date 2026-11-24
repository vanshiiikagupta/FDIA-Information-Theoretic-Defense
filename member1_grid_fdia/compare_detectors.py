
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from member1_grid_fdia.physical_score import (
    calculate_pcs,
    calibrate_threshold,
    evaluate_pcs,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def get_metrics(actual, predicted):
    return {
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


def main():
    print("\n===== FAIR DETECTOR COMPARISON =====")

    normal = pd.read_csv(
        DATA_DIR / "normal_telemetry.csv"
    )

    attacked = pd.read_csv(
        DATA_DIR / "fdia_telemetry.csv"
    )

    calibration = normal[
        normal["sample_id"] < 200
    ]

    evaluation = attacked[
        attacked["sample_id"] >= 200
    ].copy()

    # Baseline: 3-sigma residual detector.
    evaluation["baseline_flag"] = (
        (
            evaluation["measured_voltage"]
            - evaluation["true_voltage"]
        ).abs() / 0.01 > 3.0
    ).astype(int)

    baseline = evaluation.groupby("sample_id").agg(
        actual_attack=("label", "max"),
        predicted_attack=("baseline_flag", "max"),
    ).reset_index()

    baseline_metrics = get_metrics(
        baseline["actual_attack"],
        baseline["predicted_attack"],
    )

    # PCS: calibrated snapshot-level detector.
    pcs_threshold = calibrate_threshold(
        calibration, quantile=0.99
    )

    pcs_scores = calculate_pcs(evaluation)
    pcs_results, pcs_metrics, pcs_cm = evaluate_pcs(
        pcs_scores, pcs_threshold
    )

    comparison = pd.DataFrame([
        {"detector": "Baseline", **baseline_metrics},
        {"detector": "PCS", **pcs_metrics},
    ])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        RESULTS_DIR / "detector_comparison.csv",
        index=False,
    )

    print("\n===== COMPARISON =====")
    print(comparison.to_string(index=False))

    print("\n===== BASELINE CONFUSION MATRIX =====")
    print(
        confusion_matrix(
            baseline["actual_attack"],
            baseline["predicted_attack"],
            labels=[0, 1],
        )
    )

    print("\n===== PCS CONFUSION MATRIX =====")
    print(pcs_cm)

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
