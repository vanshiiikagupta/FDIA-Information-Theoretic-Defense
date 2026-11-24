from pathlib import Path

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def test_dataset_exists():
    assert (DATA_DIR / "expanded_benchmark.csv").is_file()


def test_dataset_missing_values():
    df = pd.read_csv(DATA_DIR / "expanded_benchmark.csv")
    assert df.isna().sum().sum() == 0


def test_dataset_duplicates():
    df = pd.read_csv(DATA_DIR / "expanded_benchmark.csv")
    assert df.duplicated().sum() == 0


def test_dataset_split():
    train = pd.read_csv(DATA_DIR / "benchmark_train.csv")
    val = pd.read_csv(DATA_DIR / "benchmark_validation.csv")
    test = pd.read_csv(DATA_DIR / "benchmark_test.csv")

    a = set(train["scenario_id"])
    b = set(val["scenario_id"])
    c = set(test["scenario_id"])

    assert a.isdisjoint(b)
    assert a.isdisjoint(c)
    assert b.isdisjoint(c)


@pytest.mark.parametrize("filename", [
    "improved_pcs_validation.csv",
    "physics_pcs_validation.csv",
    "rf_validation.csv",
])
def test_prediction_results(filename):
    df = pd.read_csv(RESULTS_DIR / filename)

    assert len(df) == 120
    assert df["scenario_id"].is_unique
    assert df[["actual", "predicted"]].notna().all().all()
    assert set(df["actual"]).issubset({0, 1})
    assert set(df["predicted"]).issubset({0, 1})


@pytest.mark.parametrize("filename", [
    "detector_performance.png",
    "confusion_matrices.png",
    "classification_errors.png",
])
def test_generated_graphs(filename):
    path = RESULTS_DIR / filename

    assert path.is_file()
    assert path.stat().st_size > 0