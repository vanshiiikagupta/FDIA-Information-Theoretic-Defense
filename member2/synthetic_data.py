
import numpy as np
import pandas as pd
from pathlib import Path


def generate_sensor_data(num_buses=14, num_timesteps=200, attack_ratio=0.08):
    """
    Generate synthetic SCADA sensor measurements
    for a 14-bus power grid.
    """

    np.random.seed(42)

    records = []

    for time in range(num_timesteps):
        for bus in range(1, num_buses + 1):

            # Generate normal sensor measurements
            voltage = np.random.normal(1.0, 0.015)
            active_power = np.random.normal(50, 5)
            reactive_power = np.random.normal(20, 3)

            # Copy normal readings
            measured_voltage = voltage
            measured_active_power = active_power
            measured_reactive_power = reactive_power

            is_attack = 0
            attack_type = "Normal"

            # Randomly introduce False Data Injection Attacks
            if np.random.random() < attack_ratio:

                is_attack = 1
                attack_type = "FDIA"

                measured_voltage += np.random.choice([-1, 1]) * np.random.uniform(0.05, 0.15)
                measured_active_power += np.random.choice([-1, 1]) * np.random.uniform(5, 15)
                measured_reactive_power += np.random.choice([-1, 1]) * np.random.uniform(3, 8)

            records.append({
                "timestamp": time,
                "bus_id": bus,
                "true_voltage": voltage,
                "true_active_power": active_power,
                "true_reactive_power": reactive_power,
                "voltage": measured_voltage,
                "active_power": measured_active_power,
                "reactive_power": measured_reactive_power,
                "is_attack": is_attack,
                "attack_type": attack_type
            })

    return pd.DataFrame(records)


if __name__ == "__main__":

    # Generate sensor dataset
    df = generate_sensor_data()

    # Create datasets folder
    output_dir = Path(__file__).parent / "datasets"
    output_dir.mkdir(exist_ok=True)

    # Save dataset as CSV
    output_file = output_dir / "synthetic_sensor_data.csv"
    df.to_csv(output_file, index=False)

    print("Synthetic SCADA dataset generated successfully!")
    print("Total sensor readings:", len(df))
    print("Normal readings:", (df["is_attack"] == 0).sum())
    print("Attacked readings:", (df["is_attack"] == 1).sum())
    print("Dataset saved at:", output_file)

    print("\nFirst five records:")
    print(df.head())
