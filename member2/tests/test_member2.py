
import sys
from pathlib import Path

import numpy as np

# Add member2 folder to Python import path
MEMBER2_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MEMBER2_DIR))

from synthetic_data import generate_sensor_data
from universal_hash import universal_hash
from hash_verification import (
    generate_fingerprint,
    verify_sensor_data
)
from entropy import calculate_entropy
from mutual_information import calculate_mutual_information
from leakage_bound import calculate_leakage_metrics


def test_synthetic_dataset_generation():
    df = generate_sensor_data(
        num_buses=3,
        num_timesteps=4,
        attack_ratio=0
    )

    assert len(df) == 12
    assert "voltage" in df.columns
    assert "is_attack" in df.columns
    assert (df["is_attack"] == 0).all()


def test_universal_hash_output_range():
    result = universal_hash(
        "sensor data",
        12345,
        67890,
        output_bits=16
    )

    assert isinstance(result, int)
    assert 0 <= result < 2**16


def test_universal_hash_reproducibility():
    first = universal_hash(
        "voltage=230",
        12345,
        67890,
        output_bits=32
    )

    second = universal_hash(
        "voltage=230",
        12345,
        67890,
        output_bits=32
    )

    assert first == second


def test_original_sensor_data_verification():
    data = {
        "bus_id": 1,
        "voltage": 230.5,
        "active_power": 50.0,
        "reactive_power": 20.0
    }

    fingerprint = generate_fingerprint(data)

    assert verify_sensor_data(data, fingerprint)


def test_manipulated_sensor_data_rejected():
    original = {
        "bus_id": 1,
        "voltage": 230.5,
        "active_power": 50.0,
        "reactive_power": 20.0
    }

    fingerprint = generate_fingerprint(original)

    manipulated = original.copy()
    manipulated["voltage"] = 250.5

    assert not verify_sensor_data(
        manipulated,
        fingerprint
    )


def test_constant_data_entropy():
    entropy = calculate_entropy([5, 5, 5, 5, 5])

    assert entropy == 0.0


def test_mutual_information_nonnegative():
    x = np.array([0, 0, 1, 1, 2, 2])
    y = np.array([0, 0, 1, 1, 2, 2])

    mi = calculate_mutual_information(x, y)

    assert mi >= 0
    assert mi > 0


def test_information_leakage_bound():
    sensor = np.array([0, 0, 1, 1, 2, 2])
    hashes = np.array([0, 0, 1, 1, 2, 2])

    result = calculate_leakage_metrics(
        sensor,
        hashes
    )

    assert result["bound_valid"]
    assert (
        result["mutual_information"]
        <= result["empirical_bound"] + 1e-10
    )

    assert 0 <= result["ilrs"] <= 100
