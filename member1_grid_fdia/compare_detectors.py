
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


    print("\n===== EXPANDED BENCHMARK COMPARISON =====")

    files = {
        "Improved Statistical PCS":
            "improved_pcs_validation.csv",

        "Physical Reference PCS":
            "physics_pcs_validation.csv",

        "Random Forest (Untuned)":
            "rf_validation.csv",
    }

    comparison_rows = []

    for name, filename in files.items():
        df = pd.read_csv(RESULTS_DIR / filename)

        actual = df["actual"]
        predicted = df["predicted"]

        metrics = get_metrics(actual, predicted)

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        comparison_rows.append({
            "detector": name,
            **metrics,
            "false_positive_rate": fp / (fp + tn),
            "false_negative_rate": fn / (fn + tp),
            "false_positives": fp,
            "false_negatives": fn,
        })

    final_comparison = pd.DataFrame(
        comparison_rows
    )

    print(final_comparison.round(4).to_string(index=False))

    final_comparison.to_csv(
        RESULTS_DIR / "expanded_detector_comparison.csv",
        index=False,
    )
    ax = final_comparison.set_index("detector")[
        ["accuracy", "precision", "recall", "f1_score"]
    ].plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title("Detector Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Detector")
    ax.set_ylim(0, 1.1)

    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "detector_performance.png",
        dpi=300
    )

    plt.close()

    print("Performance graph saved successfully!")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (name, filename) in zip(axes, files.items()):
        df = pd.read_csv(RESULTS_DIR / filename)

        cm = confusion_matrix(
            df["actual"],
            df["predicted"],
            labels=[0, 1]
        )

        ax.imshow(cm, cmap="Blues")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black"
                )

        ax.set_title(name)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1], ["Normal", "Anomalous"])
        ax.set_yticks([0, 1], ["Normal", "Anomalous"])

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrices.png",
        dpi=300
    )

    plt.close()

    print("Confusion matrices saved successfully!")
    ax = final_comparison.set_index("detector")[
        ["false_positives", "false_negatives"]
    ].plot(
        kind="bar",
        figsize=(10, 6),
        color=["#E76F51", "#457B9D"]
    )

    ax.set_title("Classification Error Comparison")
    ax.set_ylabel("Number of Incorrect Predictions")
    ax.set_xlabel("Detector")

    plt.xticks(rotation=15)
    plt.legend(["False Positives", "False Negatives"])
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "classification_errors.png",
        dpi=300
    )

    plt.close()

    print("Classification error graph saved successfully!")


    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
