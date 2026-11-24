
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def prepare_features(df):
    X = df.pivot(
        index="scenario_id",
        columns="bus_id",
        values="measured_voltage",
    ).sort_index()

    y = df.groupby("scenario_id")["label"].first()
    y = y.reindex(X.index)

    return X, y


def main():
    print("\n===== RANDOM FOREST BENCHMARK =====")

    train = pd.read_csv(
        DATA_DIR / "benchmark_train.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "benchmark_validation.csv"
    )

    X_train, y_train = prepare_features(train)
    X_val, y_val = prepare_features(validation)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predicted = model.predict(X_val)

    print("\nTraining scenarios:", len(X_train))
    print("Validation scenarios:", len(X_val))
    print("Number of features:", X_train.shape[1])

    print("\n===== VALIDATION METRICS =====")

    print("Accuracy:", round(
        accuracy_score(y_val, predicted), 4
    ))

    print("Precision:", round(
        precision_score(
            y_val, predicted, zero_division=0
        ), 4
    ))

    print("Recall:", round(
        recall_score(
            y_val, predicted, zero_division=0
        ), 4
    ))

    print("F1-score:", round(
        f1_score(
            y_val, predicted, zero_division=0
        ), 4
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_val, predicted, labels=[0, 1]
    ))

    results = pd.DataFrame({
        "scenario_id": X_val.index,
        "actual": y_val.to_numpy(),
        "predicted": predicted,
    })

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(
        RESULTS_DIR / "rf_validation.csv",
        index=False,
    )

    print("\nValidation results saved successfully!")


if __name__ == "__main__":
    main()
