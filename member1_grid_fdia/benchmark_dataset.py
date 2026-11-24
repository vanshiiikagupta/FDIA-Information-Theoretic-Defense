
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp

from member1_grid_fdia.grid_simulation import create_grid

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def generate_benchmark(scenarios=600, seed=2026):
    rng = np.random.default_rng(seed)
    records = []

    # Load the IEEE 14-bus network only once
    base_net = create_grid()

    for scenario_id in range(scenarios):
        net = copy.deepcopy(base_net)

        if scenario_id % 50 == 0:
            print(
                f"Processing scenario {scenario_id}/{scenarios}",
                flush=True,
            )

        # Independently vary legitimate loads
        multipliers = rng.uniform(
            0.85, 1.15, size=len(net.load)
        )

        net.load["p_mw"] *= multipliers
        net.load["q_mvar"] *= multipliers

        try:
            pp.runpp(
                net,
                calculate_voltage_angles=True,
                numba=False,
            )
        except pp.LoadflowNotConverged:
            print(f"Scenario {scenario_id} did not converge")
            continue

        if not net.converged:
            continue

        voltages = net.res_bus["vm_pu"].to_numpy()
        angles = net.res_bus["va_degree"].to_numpy()
        active_power = net.res_bus["p_mw"].to_numpy()
        reactive_power = net.res_bus["q_mvar"].to_numpy()

        measured = voltages + rng.normal(
            0, 0.01, size=len(voltages)
        )

        # Controlled synthetic anomaly
        is_anomaly = int(scenario_id % 2 == 1)
        altered_bus = -1

        if is_anomaly:
            altered_bus = int(
                rng.integers(len(voltages))
            )

            measured[altered_bus] += (
                rng.choice([-1, 1])
                * rng.uniform(0.03, 0.08)
            )

        for bus_id in range(len(voltages)):
            records.append({
                "scenario_id": scenario_id,
                "bus_id": bus_id,
                "load_multiplier_mean": float(
                    np.mean(multipliers)
                ),
                "true_voltage": float(voltages[bus_id]),
                "simulated_angle_degree": float(angles[bus_id]),
                "simulated_p_mw": float(active_power[bus_id]),
                "simulated_q_mvar": float(reactive_power[bus_id]),
                "measured_voltage": float(measured[bus_id]),
                "label": is_anomaly,
                "altered_bus": altered_bus,
            })

    return pd.DataFrame(records)


def main():
    print("\n===== EXPANDED FDIA BENCHMARK =====")

    df = generate_benchmark(
        scenarios=600,
        seed=2026,
    )

    if df.empty:
        raise RuntimeError(
            "No scenarios converged. Dataset is empty."
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    output = DATA_DIR / "physics_benchmark.csv"
    df.to_csv(output, index=False)

    print("\nTotal scenarios:", df["scenario_id"].nunique())
    print("Total measurements:", len(df))

    print("\nScenario labels:")
    print(
        df.groupby("scenario_id")["label"]
        .first()
        .value_counts()
    )

    print("\nFirst 10 records:")
    print(df.head(10).to_string(index=False))

    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
