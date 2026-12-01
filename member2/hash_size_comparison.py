
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Allow importing modules from the member2 folder
MEMBER2_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MEMBER2_DIR))

from universal_hash import universal_hash
from mutual_information import (
    discretize_sensor_data,
    calculate_mutual_information
)


def run_hash_size_experiment(df):

    # Fixed parameters for reproducibility
    a = 123456789
    b = 987654321

    hash_sizes = [8, 16, 32, 64]
    sensor_columns = [
        "voltage",
        "active_power",
        "reactive_power"
    ]

    # Prepare sensor records
    records = []

    for _, row in df.iterrows():
        telemetry = {
            "bus_id": int(row["bus_id"]),
            "voltage": float(row["voltage"]),
            "active_power": float(row["active_power"]),
            "reactive_power": float(row["reactive_power"])
        }

        records.append(
            json.dumps(
                telemetry,
                sort_keys=True,
                separators=(",", ":")
            )
        )

    results = []

    for bits in hash_sizes:

        # Generate hashes for the selected output size
        hashes = [
            universal_hash(record, a, b, bits)
            for record in records
        ]

        # Count hash collisions
        unique_hashes = len(set(hashes))
        collisions = len(hashes) - unique_hashes

        collision_rate = (
            collisions / len(hashes)
        ) * 100

        # Map all hash sizes into 64 common buckets
        hash_categories = [
            value * 64 // (2 ** bits)
            for value in hashes
        ]

        # Estimate mutual information for each sensor
        mi_results = {}

        for column in sensor_columns:

            sensor_categories = discretize_sensor_data(
                df[column]
            )

            mi = calculate_mutual_information(
                sensor_categories,
                hash_categories
            )

            mi_results[column] = mi

        results.append({
            "hash_bits": bits,
            "unique_hashes": unique_hashes,
            "collisions": collisions,
            "collision_rate_percent": collision_rate,
            "voltage_mi": mi_results["voltage"],
            "active_power_mi": mi_results["active_power"],
            "reactive_power_mi": mi_results["reactive_power"]
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

    # Load dataset
    dataset_path = (
        MEMBER2_DIR
        / "datasets"
        / "synthetic_sensor_data.csv"
    )

    df = pd.read_csv(dataset_path)

    # Run experiment
    results = run_hash_size_experiment(df)

    # Create results folder
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)

    # Save numerical results
    csv_path = output_dir / "hash_size_results.csv"
    results.to_csv(csv_path, index=False)

    print("HASH SIZE COMPARISON")
    print("--------------------------------")
    print(results.to_string(index=False))

    # Plot collision rate
    plt.figure(figsize=(8, 5))
    plt.plot(
        results["hash_bits"],
        results["collision_rate_percent"],
        marker="o"
    )
    plt.xlabel("Hash Output Size (bits)")
    plt.ylabel("Collision Rate (%)")
    plt.title("Hash Size vs Collision Rate")
    plt.xticks([8, 16, 32, 64])
    plt.grid(True)

    plt.savefig(
        output_dir / "collision_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # Plot mutual information
    plt.figure(figsize=(8, 5))

    for column in [
        "voltage_mi",
        "active_power_mi",
        "reactive_power_mi"
    ]:
        plt.plot(
            results["hash_bits"],
            results[column],
            marker="o",
            label=column
        )

    plt.xlabel("Hash Output Size (bits)")
    plt.ylabel("Mutual Information (bits)")
    plt.title("Hash Size vs Information Association")
    plt.xticks([8, 16, 32, 64])
    plt.legend()
    plt.grid(True)

    plt.savefig(
        output_dir / "mutual_information_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("\nExperiment completed successfully!")
    print("Results saved at:", output_dir)
