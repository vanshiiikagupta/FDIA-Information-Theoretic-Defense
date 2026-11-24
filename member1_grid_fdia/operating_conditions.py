
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp

from member1_grid_fdia.grid_simulation import create_grid
from member1_grid_fdia.physics_consistency import (
    calculate_power_balance,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def generate_operating_conditions(
    scenarios=100,
    load_variation=0.15,
    seed=42,
):
    """
    Simulate different legitimate load conditions
    on the IEEE 14-bus test network.
    """
    rng = np.random.default_rng(seed)

    records = []

    for scenario_id in range(scenarios):
        net = create_grid()

        multiplier = rng.uniform(
            1 - load_variation,
            1 + load_variation,
        )

        net.load["p_mw"] *= multiplier
        net.load["q_mvar"] *= multiplier

        try:
            pp.runpp(
                net,
                calculate_voltage_angles=True,
                numba=False,
            )

            if not net.converged:
                continue

            balance = calculate_power_balance(net)

            for bus_id, bus in net.res_bus.iterrows():
                records.append({
                    "scenario_id": scenario_id,
                    "load_multiplier": multiplier,
                    "bus_id": int(bus_id),
                    "voltage_pu": float(bus["vm_pu"]),
                    "angle_degree": float(bus["va_degree"]),
                    "p_mw": float(bus["p_mw"]),
                    "q_mvar": float(bus["q_mvar"]),
                    "balance_residual_mw": balance[
                        "balance_residual_mw"
                    ],
                })

        except pp.LoadflowNotConverged:
            print(
                f"Scenario {scenario_id}: "
                "power flow did not converge"
            )

    return pd.DataFrame(records)


def main():
    print("\n===== MULTIPLE OPERATING CONDITIONS =====")

    df = generate_operating_conditions(
        scenarios=100,
        load_variation=0.15,
        seed=42,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    output = DATA_DIR / "operating_conditions.csv"
    df.to_csv(output, index=False)

    print("\nFirst 10 records:")
    print(df.head(10).to_string(index=False))

    print("\nTotal scenarios:", df["scenario_id"].nunique())
    print("Total measurements:", len(df))

    print(
        "Maximum absolute balance residual:",
        df["balance_residual_mw"].abs().max(),
    )

    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
