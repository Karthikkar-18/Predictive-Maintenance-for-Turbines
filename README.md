# Predictive Maintenance for Wind Turbines

A binary fault-classification model that flags wind turbine generator failures **before** they happen, using an Artificial Neural Network (ANN) trained on 40 anonymized sensor-derived features. The goal is to shift maintenance from reactive/scheduled to predictive, cutting downtime and repair costs.

## Problem Statement

Unplanned turbine failures are expensive to fix and cost even more in lost generation. Routine (scheduled) maintenance, on the other hand, is cheap but often unnecessary. This project frames the trade-off as a **cost-sensitive classification problem**:

| Outcome | Meaning | Assumed Cost |
|---|---|---|
| True Positive (TP) | Failure correctly predicted → repair | 15 |
| False Positive (FP) | Healthy turbine flagged → unnecessary inspection | 5 |
| False Negative (FN) | Missed failure → turbine breaks down | 40 |

Because a missed failure (FN) is far more expensive than a false alarm (FP), the model is evaluated and tuned against this **maintenance cost metric**, not plain accuracy — a turbine dataset like this is highly imbalanced, so accuracy alone is a misleading signal.

## Dataset

| File | Rows | Columns | Description |
|---|---|---|---|
| `Train.csv` | 40,000 | 41 | Training data |
| `Test.csv` | 10,000 | 41 | Held-out test data |

- **Features:** `V1`–`V40` — 40 anonymized, continuous sensor-derived measurements (SCADA-style signals such as vibration, temperature, and power-related readings, scaled/anonymized in the source dataset).
- **Target:** binary label — `0` = normal operation, `1` = failure/fault.
- **Class imbalance:** ~5.5% positive class (failures) in the training set, which is representative of real-world turbine failure rates and is explicitly handled in the modeling pipeline (see below).
- **Missing values:** a small number of missing entries in `V1` and `V2`, imputed with the column mean.

## Approach

1. **Data cleaning** — mean imputation for missing values in `V1`/`V2` (train and test handled identically); an `sklearn` `Pipeline` with `SimpleImputer` is used for the final production model so imputation is learned from training data only.
2. **Train/test split** — 80/20 split on the training file, in addition to the separate held-out `Test.csv`.
3. **Model architecture** — a fully connected ANN (Keras/TensorFlow):
   - Dense(256, ReLU) → Dropout(0.5)
   - Dense(128, ReLU) → Dropout(0.5)
   - Dense(64, ReLU) → Dropout(0.5)
   - Dense(32, ReLU) → Dropout(0.5)
   - Dense(1, Sigmoid)
   - Optimizer: Adam, Loss: binary cross-entropy, trained for 50 epochs (batch size 64) with a validation split.
4. **Class imbalance handling** — compared three strategies via 5-fold cross-validation:
   - Baseline (no resampling)
   - **SMOTE** oversampling of the minority (failure) class
   - Random undersampling of the majority (healthy) class
5. **Decision threshold tuning** — beyond the default 0.5 sigmoid cutoff, an alternate 0.42 threshold is evaluated, since lowering the threshold trades some false positives for fewer (costlier) false negatives.
6. **Evaluation** — accuracy, precision, recall, F1, confusion matrices, and the custom maintenance-cost score (cost of the model's predictions relative to the theoretical minimum cost).
7. **Final pipeline** — imputation + ANN packaged into a single `sklearn` `Pipeline`, fit on the full training set and scored on `Test.csv`.

## Repository Structure

```
.
├── Predictive_maintenance_for_wind_turbine.ipynb   # End-to-end analysis & modeling notebook
├── Train.csv                                       # Training data (40,000 rows)
├── Test.csv                                        # Held-out test data (10,000 rows)
└── README.md
```

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
keras
tensorflow
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn keras tensorflow
```

## Usage

1. Place `Train.csv` and `Test.csv` in the same directory as the notebook.
2. Run `Predictive_maintenance_for_wind_turbine.ipynb` top to bottom.
3. The final cell block fits the production pipeline (imputer + ANN) on the full training set and reports cost/accuracy/precision/recall/F1 on `Test.csv`.

## Results Summary

The notebook reports, for each configuration (baseline / SMOTE / undersampling, and threshold 0.5 / 0.42):
- A confusion matrix heatmap
- Accuracy, precision, recall, and F1 score
- The maintenance-cost efficiency metric (ratio of theoretical minimum cost to actual incurred cost — closer to 1.0 is better)

This lets you pick the resampling strategy and threshold that minimizes real-world maintenance cost rather than just maximizing accuracy, which matters given the class imbalance in the failure label.

## Possible Extensions

- Feature importance / SHAP analysis to identify which sensor signals drive failure predictions
- Hyperparameter tuning (layer sizes, dropout rate, learning rate) via grid/random search or Keras Tuner
- Comparison against tree-based baselines (XGBoost, LightGBM), which often perform well on tabular sensor data
- Time-series framing (if timestamps are available) to predict failures N days ahead rather than at a single snapshot
- Model monitoring/drift detection for deployment in a live SCADA pipeline
