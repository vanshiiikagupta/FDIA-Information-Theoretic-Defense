
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mutual_info_score

from universal_hash import universal_hash


# Fixed parameters for reproducible experiments
A = 123456789
B = 987654321

OUTPUT_BITS = 16
HASH_BUCKETS = 64
SENSOR_BINS = 20


def discretize_sensor_data(values, bins=SENSOR_BINS):
    """
    Convert continuous sensor readings into discrete categories.
    """

    categories = pd.qcut(
        values,
        q=bins,
        labels=False,
        duplicates="drop"
    )

    return categories.astype(int).to_numpy()


def calculate_mutual_information(x, y):
    """
    Calculate empirical mutual information in bits.
    """

    mi_nats = mutual_info_score(x, y)

    # Convert from nats to bits
    mi_bits = mi_nats / np.log(2)

    return float(mi_bits)


def generate_telemetry_hashes(df):
    """
    Generate a universal hash for each complete sensor record.
    """

    hashes = []

    for _, row in df.iterrows():

        telemetry = {
            "bus_id": int(row["bus_id"]),
            "voltage": float(row["voltage"]),
            "active_power": float(row["active_power"]),
            "reactive_power": float(row["reactive_power"])
        }

        data = json.dumps(
            telemetry,
            sort_keys=True,
            separators=(",", ":")
        )

        fingerprint = universal_hash(
            data,
            A,
            B,
            output_bits=OUTPUT_BITS
        )

        hashes.append(fingerprint)

    return np.array(hashes)


def analyze_mutual_information(df):
    """
    Estimate MI between sensor variables and telemetry hash buckets.
    """

    sensor_columns = [
        "voltage",
        "active_power",
        "reactive_power"
    ]

    # Generate telemetry fingerprints
    hashes = generate_telemetry_hashes(df)

    # Group hash outputs into 64 categories
    hash_categories = (
        hashes * HASH_BUCKETS // (2 ** OUTPUT_BITS)
    )

    results = {}

    for column in sensor_columns:

        sensor_categories = discretize_sensor_data(
            df[column]
        )

        mi = calculate_mutual_information(
            sensor_categories,
            hash_categories
        )

        results[column] = mi

    return results


if __name__ == "__main__":

    # Load synthetic sensor dataset
    dataset_path = (
        Path(__file__).parent
        / "datasets"
        / "synthetic_sensor_data.csv"
    )

    df = pd.read_csv(dataset_path)

    print("MUTUAL INFORMATION ANALYSIS")
    print("--------------------------------")

    results = analyze_mutual_information(df)

    for sensor, mi in results.items():

        print(
            f"{sensor} vs telemetry hash: "
            f"{mi:.6f} bits"
        )

    print("\nMutual information analysis completed successfully!")
