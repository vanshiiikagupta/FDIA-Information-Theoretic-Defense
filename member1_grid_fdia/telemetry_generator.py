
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


def generate_telemetry(samples=1000, noise_level=0.01, seed=42):
    """
    Generate noisy sensor telemetry from IEEE 14-bus
    reference measurements.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    if noise_level < 0:
        raise ValueError("noise_level cannot be negative")

    rng = np.random.default_rng(seed)

    net = create_grid()
    net = run_power_flow(net)

    bus_data = extract_bus_measurements(net)

    records = []

    for sample_id in range(samples):
        for _, bus in bus_data.iterrows():
            true_voltage = float(bus["vm_pu"])

            measured_voltage = true_voltage + rng.normal(
                loc=0.0,
                scale=noise_level,
            )

            records.append({
                "sample_id": sample_id,
                "bus_id": int(bus["bus_id"]),
                "true_voltage": true_voltage,
                "measured_voltage": measured_voltage,
                "noise": measured_voltage - true_voltage,
                "label": 0,
            })

    return pd.DataFrame(records)


def main():
    print("\n===== SENSOR TELEMETRY GENERATION =====")

    telemetry = generate_telemetry(
        samples=1000,
        noise_level=0.01,
        seed=42,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = DATA_DIR / "normal_telemetry.csv"
    telemetry.to_csv(output_path, index=False)

    print("\nFirst 10 measurements:")
    print(telemetry.head(10).to_string(index=False))

    print("\nTotal measurements:", len(telemetry))
    print("Unique samples:", telemetry["sample_id"].nunique())
    print("Unique buses:", telemetry["bus_id"].nunique())
    print("Attack labels:", telemetry["label"].unique())

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
