
from pathlib import Path

import numpy as np
import pandas as pd

from member1_grid_fdia.grid_simulation import (
    create_grid,
    run_power_flow,
    extract_bus_measurements,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

NOISE_STD = 0.01
PCS_THRESHOLD = 1.4030


def evaluate_normal_conditions():
    reference_net = run_power_flow(create_grid())
    reference = extract_bus_measurements(reference_net)

    reference_voltages = reference.set_index(
        "bus_id"
    )["vm_pu"]

    operating = pd.read_csv(
        DATA_DIR / "operating_conditions.csv"
    )

    rng = np.random.default_rng(123)

    operating["measured_voltage"] = (
        operating["voltage_pu"]
        + rng.normal(
            0,
            NOISE_STD,
            size=len(operating),
        )
    )

    operating["reference_voltage"] = (
        operating["bus_id"].map(reference_voltages)
    )

    operating["normalized_residual_sq"] = (
        (
            operating["measured_voltage"]
            - operating["reference_voltage"]
        ) / NOISE_STD
    ) ** 2

    scores = operating.groupby("scenario_id").agg(
        mean_squared_residual=(
            "normalized_residual_sq", "mean"
        ),
        load_multiplier=("load_multiplier", "first"),
    ).reset_index()

    scores["pcs"] = np.sqrt(
        scores["mean_squared_residual"]
    )

    scores["false_alarm"] = (
        scores["pcs"] > PCS_THRESHOLD
    ).astype(int)

    return scores


def main():
    print("\n===== PCS ROBUSTNESS EVALUATION =====")

    scores = evaluate_normal_conditions()

    false_alarms = int(scores["false_alarm"].sum())
    total = len(scores)

    print("\nTotal normal scenarios:", total)
    print("False alarms:", false_alarms)
    print("False positive rate:", round(
        false_alarms / total, 4
    ))

    print("\nPCS statistics:")
    print(scores["pcs"].describe())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    scores.to_csv(
        RESULTS_DIR / "pcs_robustness.csv",
        index=False,
    )

    print("\nRobustness results saved!")


if __name__ == "__main__":
    main()

