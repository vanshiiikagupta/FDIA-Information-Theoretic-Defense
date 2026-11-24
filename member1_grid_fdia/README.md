# Member 1 – Grid Simulation and Detection

## Overview

This module is part of the Information-Theoretic Mitigation
of False Data Injection Attacks project.

It focuses on IEEE 14-bus grid simulation, synthetic telemetry
generation, consistency-based detection, and comparative
performance evaluation.

## Implemented Components

- IEEE 14-bus power grid simulation using Pandapower
- Normal sensor telemetry generation
- Synthetic anomalous measurement dataset
- Residual-based baseline detection
- Statistical Physical Consistency Score (PCS)
- Simulation-derived physical reference assessment
- Operating condition and robustness experiments
- Random Forest benchmark
- Comparative performance evaluation
- Result visualization
- Data integrity and output validation tests

## Technologies Used

- Python
- Pandapower
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pytest

## Dataset

The expanded synthetic benchmark contains 600 scenarios
with 14 bus measurements per scenario, resulting in
8,400 measurement records.

| Dataset | Scenarios | Records |
|---------|-----------|---------|
| Training | 360 | 5040 |
| Validation | 120 | 1680 |
| Testing | 120 | 1680 |

The dataset is balanced between normal and anomalous
scenarios. The three dataset partitions do not overlap.

## Validation Results

| Detector | Accuracy | Precision | Recall | F1-score |
|----------|----------|-----------|--------|----------|
| Improved Statistical PCS | 92.50% | 98.11% | 86.67% | 92.04% |
| Physical Reference PCS | 91.67% | 100% | 83.33% | 90.91% |
| Random Forest (Untuned) | 75.83% | 82.98% | 65.00% | 72.90% |

## Model Selection

Improved Statistical PCS was selected from the three
evaluated approaches based on its highest validation
F1-score and accuracy.

Physical Reference PCS achieved the highest precision
on the validation dataset.

Random Forest was evaluated as an untuned machine
learning benchmark.

## Visualizations

The following graphs are available in the results folder:

- detector_performance.png
- confusion_matrices.png
- classification_errors.png

## Testing

Ten automated tests were implemented using Pytest.

The tests cover:

- Dataset availability
- Missing values
- Duplicate records
- Dataset partition independence
- Prediction output validity
- Generated visualization files

Test result: 10/10 tests passed in 1.59 seconds.

## Execution

Run the following commands from the repository root.

Generate comparison results and visualizations:

```bash
python -m member1_grid_fdia.compare_detectors
```

Run automated tests:

```bash
python -m pytest member1_grid_fdia/test_member1.py -v
```

## Limitations

- The experiments use synthetic simulated measurements.
- Random Forest was evaluated without hyperparameter tuning.
- Independent held-out performance evaluation is pending.
- The consistency scores are simplified experimental
  indicators rather than complete power-system state estimators.
- Results do not establish real-world deployment readiness.

## Integration Scope

This module provides the simulation, experimental detection
results, and comparative analysis for the overall project.

Cryptographic verification, information-theoretic analysis,
and final adaptive hybrid integration are handled separately
by the other team members.