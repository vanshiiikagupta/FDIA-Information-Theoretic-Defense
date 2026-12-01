
import numpy as np
import pandas as pd
from pathlib import Path

from mutual_information import (
    generate_telemetry_hashes,
    discretize_sensor_data,
    calculate_mutual_information,
    HASH_BUCKETS,
    SENSOR_BINS
)


def calculate_shannon_entropy(categories):
    """
    Calculate empirical Shannon entropy in bits.
    """

    _, counts = np.unique(
        categories,
        return_counts=True
    )

    probabilities = counts / len(categories)

    return float(
        -np.sum(probabilities * np.log2(probabilities))
    )


def calculate_leakage_metrics(sensor_categories, hash_categories):
    """
    Calculate mutual information, leakage bounds
    and the proposed Information Leakage Risk Score.
    """

    # Calculate individual entropies
    sensor_entropy = calculate_shannon_entropy(
        sensor_categories
    )

    hash_entropy = calculate_shannon_entropy(
        hash_categories
    )

    # Calculate mutual information
    mutual_information = calculate_mutual_information(
        sensor_categories,
        hash_categories
    )

    # Empirical upper bound using observed entropies
    empirical_bound = min(
        sensor_entropy,
        hash_entropy
    )

    # Theoretical upper bound from finite alphabets
    theoretical_bound = min(
        np.log2(SENSOR_BINS),
        np.log2(HASH_BUCKETS)
    )

    # Validate the empirical information inequality
    bound_valid = (
        mutual_information <= empirical_bound + 1e-10
    )

    # Proposed normalized Information Leakage Risk Score
    if theoretical_bound > 0:
        ilrs = (
            mutual_information / theoretical_bound
        ) * 100
    else:
        ilrs = 0.0

    return {
        "sensor_entropy": sensor_entropy,
        "hash_entropy": hash_entropy,
        "mutual_information": mutual_information,
        "empirical_bound": empirical_bound,
        "theoretical_bound": theoretical_bound,
        "bound_valid": bound_valid,
        "ilrs": ilrs
    }


def analyze_information_leakage(df):
    """
    Analyze information leakage for each sensor variable.
    """

    sensor_columns = [
        "voltage",
        "active_power",
        "reactive_power"
    ]

    # Generate telemetry hashes
    hashes = generate_telemetry_hashes(df)

    # Convert hash outputs into discrete categories
    hash_categories = (
        hashes * HASH_BUCKETS // (2 ** 16)
    )

    results = {}

    for column in sensor_columns:

        # Discretize sensor measurements
        sensor_categories = discretize_sensor_data(
            df[column]
        )

        # Calculate leakage metrics
        results[column] = calculate_leakage_metrics(
            sensor_categories,
            hash_categories
        )

    return results


if __name__ == "__main__":

    # Load sensor dataset
    dataset_path = (
        Path(__file__).parent
        / "datasets"
        / "synthetic_sensor_data.csv"
    )

    df = pd.read_csv(dataset_path)

    print("INFORMATION LEAKAGE RISK ANALYSIS")
    print("----------------------------------------")

    results = analyze_information_leakage(df)

    for sensor, metrics in results.items():

        print(f"\nSensor: {sensor}")

        print(
            f"Sensor entropy: "
            f"{metrics['sensor_entropy']:.6f} bits"
        )

        print(
            f"Hash entropy: "
            f"{metrics['hash_entropy']:.6f} bits"
        )

        print(
            f"Mutual information: "
            f"{metrics['mutual_information']:.6f} bits"
        )

        print(
            f"Empirical upper bound: "
            f"{metrics['empirical_bound']:.6f} bits"
        )

        print(
            f"Theoretical upper bound: "
            f"{metrics['theoretical_bound']:.6f} bits"
        )

        print(
            f"Bound validation: "
            f"{'PASSED' if metrics['bound_valid'] else 'FAILED'}"
        )

        print(
            f"Proposed ILRS: "
            f"{metrics['ilrs']:.2f}%"
        )

    print("\nInformation leakage analysis completed!")
