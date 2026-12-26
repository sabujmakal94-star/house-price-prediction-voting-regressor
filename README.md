# House Price Prediction using Voting Regressor

> **Data Science Masterclass — Project 6**

Predicting residential housing prices using an ensemble **`VotingRegressor`** combining linear (`Ridge`), bagged (`RandomForestRegressor`), and boosted (`GradientBoostingRegressor`, `XGBRegressor`) base estimators under both uniform and performance-weighted averaging.

## Dataset Overview
- **File:** `data/residential_housing_data.csv` (2,800 residential properties, 14 raw features + 2 engineered features `house_age`, `total_sqft`)
- **Target:** `house_price` ($)

## Verified Model Results

| Model | Test RMSE ($) | Test MAE ($) | MAPE (%) | Test R² | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|
| XGBoost | 42,462.34 | 31,310.01 | 4.09% | 0.98149 | 0.98286 |
| **Voting Regressor (Weighted)** | **43,222.06** | **31,924.79** | **4.12%** | **0.98082** | **0.98252** |
| Voting Regressor (Uniform) | 44,437.53 | 32,753.48 | 4.24% | 0.97973 | 0.98190 |
| GradientBoosting | 44,525.09 | 33,089.71 | 4.28% | 0.97965 | 0.98140 |
| RandomForest | 51,871.88 | 39,770.48 | 5.44% | 0.97238 | 0.97328 |
| Ridge | 65,318.16 | 49,494.12 | 7.34% | 0.95620 | 0.95963 |

Weights used in Weighted Voting: `Ridge=0.5`, `RandomForest=1.5`, `GradientBoosting=2.5`, `XGBoost=3.0`.

## Visualizations

![Voting Model Comparison](outputs/voting_model_comparison.png)
![Voting Diagnostics and Correlation](outputs/voting_diagnostics.png)

## Project Structure

```text
├── data/residential_housing_data.csv
├── notebooks/house_price_voting_regressor.ipynb
├── outputs/
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
