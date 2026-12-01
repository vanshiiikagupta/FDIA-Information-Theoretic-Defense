
import hashlib
import secrets


# Large prime number used in modular hashing
PRIME = (2 ** 127) - 1


def generate_hash_parameters():
    """
    Generate random parameters for universal hashing.
    """
    a = secrets.randbelow(PRIME - 1) + 1
    b = secrets.randbelow(PRIME)

    return a, b


def universal_hash(data, a, b, output_bits=32):
    """
    Apply a universal modular hash function to input data.
    """

    # Convert input data into bytes
    if isinstance(data, str):
        data = data.encode("utf-8")

    # Preprocess data using SHA-256
    digest = hashlib.sha256(data).digest()

    # Convert digest into an integer
    x = int.from_bytes(digest, byteorder="big") % PRIME

    # Calculate output range
    m = 2 ** output_bits

    # Universal modular hash formula
    hash_value = ((a * x + b) % PRIME) % m

    return hash_value


if __name__ == "__main__":

    # Generate hash parameters
    a, b = generate_hash_parameters()

    # Original sensor reading
    sensor_data = "Voltage=1.007451"

    # Generate fingerprints of different sizes
    print("Universal Modular Hashing Demo")
    print("--------------------------------")

    for bits in [8, 16, 32, 64]:

        fingerprint = universal_hash(
            sensor_data,
            a,
            b,
            output_bits=bits
        )

        print(f"{bits}-bit fingerprint: {fingerprint}")

    print("\nHashing completed successfully!")
