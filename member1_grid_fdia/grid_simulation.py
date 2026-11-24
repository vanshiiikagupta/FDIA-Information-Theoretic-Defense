
from pathlib import Path

import pandapower as pp
import pandapower.networks as pn
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def create_grid():
    """Load the standard IEEE 14-bus test network."""
    net = pn.case14()
    return net


def run_power_flow(net):
    """Calculate the normal operating state of the grid."""
    pp.runpp(net, calculate_voltage_angles=True)

    if not net.converged:
        raise RuntimeError("Power flow calculation did not converge.")

    return net


def extract_bus_measurements(net):
    """Extract bus voltage, angle, and power measurements."""
    bus_data = net.res_bus[
        ["vm_pu", "va_degree", "p_mw", "q_mvar"]
    ].copy()

    bus_data = bus_data.reset_index()
    bus_data = bus_data.rename(columns={"index": "bus_id"})

    return bus_data


def extract_line_measurements(net):
    """Extract transmission line measurements."""
    line_data = net.res_line[
        ["p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"]
    ].copy()

    line_data = line_data.reset_index()
    line_data = line_data.rename(columns={"index": "line_id"})

    return line_data


def save_measurements(bus_data, line_data):
    """Save normal operating measurements as CSV files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    bus_data.to_csv(DATA_DIR / "normal_bus_data.csv", index=False)
    line_data.to_csv(DATA_DIR / "normal_line_data.csv", index=False)


def main():
    print("\n===== IEEE 14-BUS POWER GRID SIMULATION =====")

    net = create_grid()
    print(f"Total Buses: {len(net.bus)}")
    print(f"Total Transmission Lines: {len(net.line)}")

    net = run_power_flow(net)
    print("\nPower Flow Converged Successfully!")

    bus_data = extract_bus_measurements(net)
    line_data = extract_line_measurements(net)

    print("\n===== BUS MEASUREMENTS =====")
    print(bus_data.to_string(index=False))

    print("\n===== LINE MEASUREMENTS =====")
    print(line_data.head().to_string(index=False))

    save_measurements(bus_data, line_data)

    print("\nCSV files saved successfully!")
    print("Location:", DATA_DIR)


if __name__ == "__main__":
    main()
