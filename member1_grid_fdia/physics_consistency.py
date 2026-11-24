
from pathlib import Path

import numpy as np
import pandas as pd

from member1_grid_fdia.grid_simulation import (
    create_grid,
    run_power_flow,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def calculate_power_balance(net):
    """
    Check active power balance in the IEEE 14-bus network.

    Total generation - total load should approximately
    equal network active power losses.
    """
    generation = (
        net.res_ext_grid["p_mw"].sum()
        + net.res_gen["p_mw"].sum()
    )

    load = net.res_load["p_mw"].sum()

    line_losses = net.res_line["pl_mw"].sum()
    transformer_losses = net.res_trafo["pl_mw"].sum()

    total_losses = line_losses + transformer_losses

    residual = generation - load - total_losses

    return {
        "generation_mw": float(generation),
        "load_mw": float(load),
        "losses_mw": float(total_losses),
        "balance_residual_mw": float(residual),
    }


def calculate_voltage_statistics(net):
    """
    Summarize the voltage profile of the network.
    """
    voltages = net.res_bus["vm_pu"].to_numpy()

    return {
        "minimum_voltage": float(np.min(voltages)),
        "maximum_voltage": float(np.max(voltages)),
        "mean_voltage": float(np.mean(voltages)),
        "voltage_std": float(np.std(voltages)),
    }


def main():
    print("\n===== PHYSICS CONSISTENCY VALIDATION =====")

    net = create_grid()
    net = run_power_flow(net)

    balance = calculate_power_balance(net)
    voltage = calculate_voltage_statistics(net)

    print("\n===== POWER BALANCE =====")
    for key, value in balance.items():
        print(f"{key}: {value:.6f}")

    print("\n===== VOLTAGE STATISTICS =====")
    for key, value in voltage.items():
        print(f"{key}: {value:.6f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame([{**balance, **voltage}])

    result.to_csv(
        RESULTS_DIR / "physics_consistency.csv",
        index=False,
    )

    print("\nPhysics consistency results saved!")


if __name__ == "__main__":
    main()
