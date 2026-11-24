
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def main():
    print("\n===== PHYSICAL REFERENCE PROFILE =====")

    df = pd.read_csv(
        DATA_DIR / "operating_conditions.csv"
    )

    parameters = [
        "voltage_pu",
        "angle_degree",
        "p_mw",
        "q_mvar",
    ]

    reference = df.groupby("bus_id")[
        parameters
    ].agg(["mean", "std", "min", "max"])

    reference.columns = [
        f"{parameter}_{stat}"
        for parameter, stat in reference.columns
    ]

    reference = reference.reset_index()

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    output = RESULTS_DIR / "physics_reference.csv"

    reference.to_csv(output, index=False)

    print("\nReference buses:", len(reference))
    print("Reference parameters:", len(parameters))
    print("Operating scenarios:",
          df["scenario_id"].nunique())

    print("\nReference profile:")
    print(reference.round(4).to_string(index=False))

    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
