
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def main():
    print("\n===== BENCHMARK DATASET SPLIT =====")

    df = pd.read_csv(
        DATA_DIR / "expanded_benchmark.csv"
    )

    scenarios = df.groupby("scenario_id")[
        "label"
    ].first().reset_index()

    train, remaining = train_test_split(
        scenarios,
        test_size=0.4,
        random_state=42,
        stratify=scenarios["label"],
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=42,
        stratify=remaining["label"],
    )

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    for name, split in splits.items():
        subset = df[
            df["scenario_id"].isin(
                split["scenario_id"]
            )
        ]

        subset.to_csv(
            DATA_DIR / f"benchmark_{name}.csv",
            index=False,
        )

        print(f"\n{name.upper()} DATASET")
        print("Scenarios:", len(split))
        print("Measurements:", len(subset))
        print("Normal:", (split["label"] == 0).sum())
        print("Anomalous:", (split["label"] == 1).sum())

    train_ids = set(train["scenario_id"])
    val_ids = set(validation["scenario_id"])
    test_ids = set(test["scenario_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("\nNo scenario overlap detected!")
    print("Dataset splitting completed successfully!")


if __name__ == "__main__":
    main()
