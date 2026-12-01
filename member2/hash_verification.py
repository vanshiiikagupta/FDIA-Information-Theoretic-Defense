
import hashlib
import hmac
import json
import secrets

from universal_hash import (
    generate_hash_parameters,
    universal_hash
)


# Generate a secret key for trusted fingerprint verification
SECRET_KEY = secrets.token_bytes(32)

# Generate universal hash parameters
a, b = generate_hash_parameters()


def prepare_sensor_data(sensor_data):
    """
    Convert sensor data into a consistent byte format.
    """
    serialized = json.dumps(
        sensor_data,
        sort_keys=True,
        separators=(",", ":")
    )

    return serialized.encode("utf-8")


def generate_fingerprint(sensor_data):
    """
    Generate universal hash and cryptographic fingerprints.
    """

    data = prepare_sensor_data(sensor_data)

    # Universal modular hash fingerprint
    universal_fingerprint = universal_hash(
        data, a, b, output_bits=64
    )

    # HMAC-SHA256 for authenticated integrity verification
    secure_fingerprint = hmac.new(
        SECRET_KEY,
        data,
        hashlib.sha256
    ).hexdigest()

    return {
        "universal_hash": universal_fingerprint,
        "secure_fingerprint": secure_fingerprint
    }


def verify_sensor_data(sensor_data, stored_fingerprint):
    """
    Verify whether sensor data has been modified.
    """

    new_fingerprint = generate_fingerprint(sensor_data)

    return hmac.compare_digest(
        new_fingerprint["secure_fingerprint"],
        stored_fingerprint["secure_fingerprint"]
    )


if __name__ == "__main__":

    # Original sensor measurement
    original_data = {
        "bus_id": 1,
        "voltage": 1.007451,
        "active_power": 50.25,
        "reactive_power": 21.94
    }

    # Generate trusted fingerprint
    stored_fingerprint = generate_fingerprint(original_data)

    print("SENSOR HASH VERIFICATION")
    print("--------------------------------")

    print("Original sensor data:", original_data)

    print("\nGenerated universal hash:")
    print(stored_fingerprint["universal_hash"])

    print("\nGenerated HMAC fingerprint:")
    print(stored_fingerprint["secure_fingerprint"])

    # Verify original data
    result = verify_sensor_data(
        original_data,
        stored_fingerprint
    )

    print("\nOriginal data verification:", result)

    # Simulate a False Data Injection Attack
    manipulated_data = original_data.copy()
    manipulated_data["voltage"] = 1.207451

    print("\nManipulated sensor data:", manipulated_data)

    # Verify manipulated data
    attack_result = verify_sensor_data(
        manipulated_data,
        stored_fingerprint
    )

    print("Manipulated data verification:", attack_result)

    if not attack_result:
        print("\nALERT: Sensor data manipulation detected!")