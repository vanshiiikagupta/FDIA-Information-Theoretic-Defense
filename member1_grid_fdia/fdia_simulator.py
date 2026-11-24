
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def generate_fdia_dataset(
    input_path=None,
    attack_fraction=0.2,
    seed=42,
):
    """
    Create a synthetic labelled anomaly dataset.

    Each selected snapshot receives an artificial
    voltage measurement perturbation.
    """
    if not 0 <= attack_fraction <= 1:
        raise ValueError("attack_fraction must be between 0 and 1")

    if input_path is None:
        input_path = DATA_DIR / "normal_telemetry.csv"

    df = pd.read_csv(input_path)

    required = {"sample_id", "bus_id", "measured_voltage", "label"}
    if not required.issubset(df.columns):
        raise ValueError("Input telemetry columns are incomplete")

    rng = np.random.default_rng(seed)

    df = df.copy()
    df["original_voltage"] = df["measured_voltage"]
    df["attack_delta"] = 0.0
    df["label"] = 0

    sample_ids = df["sample_id"].unique()

    n_attacked = int(len(sample_ids) * attack_fraction)

    attacked_samples = rng.choice(
        sample_ids,
        size=n_attacked,
        replace=False,
    )

    for sample_id in attacked_samples:
        indices = df.index[df["sample_id"] == sample_id].to_numpy()

        selected = rng.choice(indices)

        delta = rng.choice([-1, 1]) * rng.uniform(0.03, 0.08)

        df.loc[selected, "measured_voltage"] += delta
        df.loc[selected, "attack_delta"] = delta
        df.loc[selected, "label"] = 1

    return df


def main():
    print("\n===== SYNTHETIC FDIA DATASET GENERATION =====")

    df = generate_fdia_dataset(
        attack_fraction=0.2,
        seed=42,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = DATA_DIR / "fdia_telemetry.csv"
    df.to_csv(output_path, index=False)

    print("\nFirst 10 records:")
    print(df.head(10).to_string(index=False))

    print("\nTotal measurements:", len(df))
    print("Normal measurements:", (df["label"] == 0).sum())
    print("Altered measurements:", (df["label"] == 1).sum())

    print("\nAltered examples:")
    print(
        df[df["label"] == 1]
        .head(5)
        .to_string(index=False)
    )

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
