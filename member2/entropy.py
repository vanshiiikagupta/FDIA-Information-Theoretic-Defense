
import numpy as np
import pandas as pd
from pathlib import Path


def calculate_entropy(data, bins=20):
    """
    Calculate Shannon entropy of numerical sensor data.

    Continuous values are grouped into histogram bins
    to estimate their probability distribution.
    """

    values = np.asarray(data, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return 0.0

    # Divide values into histogram bins
    counts, _ = np.histogram(values, bins=bins)

    # Convert counts into probabilities
    probabilities = counts[counts > 0] / len(values)

    # Shannon entropy formula
    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return float(entropy)


def analyze_sensor_entropy(df):
    """
    Calculate entropy for different sensor measurements.
    """

    sensor_columns = [
        "voltage",
        "active_power",
        "reactive_power"
    ]

    results = {}

    for column in sensor_columns:

        normal_data = df.loc[
            df["is_attack"] == 0, column
        ]

        attacked_data = df.loc[
            df["is_attack"] == 1, column
        ]

        normal_entropy = calculate_entropy(normal_data)
        attacked_entropy = calculate_entropy(attacked_data)

        results[column] = {
            "normal_entropy": normal_entropy,
            "attacked_entropy": attacked_entropy
        }

    return results


if __name__ == "__main__":

    # Load previously generated sensor dataset
    dataset_path = (
        Path(__file__).parent
        / "datasets"
        / "synthetic_sensor_data.csv"
    )

    df = pd.read_csv(dataset_path)

    print("SHANNON ENTROPY ANALYSIS")
    print("--------------------------------")

    results = analyze_sensor_entropy(df)

    for sensor, values in results.items():

        print(f"\nSensor: {sensor}")

        print(
            "Normal entropy:",
            round(values["normal_entropy"], 4),
            "bits"
        )

        print(
            "Attacked entropy:",
            round(values["attacked_entropy"], 4),
            "bits"
        )

    print("\nEntropy analysis completed successfully!")
