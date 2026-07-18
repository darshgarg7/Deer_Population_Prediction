# Deer Population Prediction

This project trains a stacked ensemble on annual Minnesota deer population, harvest, and weather data. It now runs end to end from the command line and writes the predictions, metrics, charts, and reusable fitted model to disk.

## Current results & Forecast to 2030

The included dataset has only 14 annual observations (2010–2023), so the evaluation uses a chronological walk-forward backtest instead of a random train/test split. On the final three years, the current run produced:

| Metric | Result |
|---|---:|
| MAE | 58,240 deer |
| RMSE | 90,859 deer |
| MAPE | 5.59% |

You can view the detailed verification metrics and predictions in **[results/metrics.json](./results/metrics.json)** and **[results/summary.txt](./results/summary.txt)**. The chronological errors per validation year are in **[results/backtest_predictions.csv](./results/backtest_predictions.csv)**.

### Forecast until 2030
Assuming recent 3-year average weather and harvest inputs, the recursive out-of-sample forecast is:

| Year | Forecasted Population |
|---|---|
| 2024 | 1,157,376 deer |
| 2025 | 1,189,775 deer |
| 2026 | 1,206,645 deer |
| 2027 | 1,216,200 deer |
| 2028 | 1,221,471 deer |
| 2029 | 1,224,378 deer |
| 2030 | 1,225,981 deer |

These predictions represent a baseline scenario; treat them as exploratory estimates rather than precise wildlife-management quotas.

![Observed deer population and walk-forward predictions](results/actual_vs_predicted.png)

## Run it

Python 3.9 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python population_prediction.py
```

The command prints a short result summary and creates:

```text
results/
├── summary.txt
├── metrics.json
├── backtest_predictions.csv
├── future_forecast.csv
├── feature_importance.csv
├── actual_vs_predicted.png
└── feature_importance.png

models/
└── deer_population_model.joblib
```

Run the tests with:

```bash
pytest -q
```

## How the model works

The pipeline starts by passing features through `FeatureEngineer` which computes population lags, rolling averages, rolling standard deviations, prior year growth, and environmental interactions. All features use only values known before the year being predicted, preventing look-ahead data leakage.

### The Stacking Architecture
The final predictor is a custom ensemble stack:

* **Base Estimators:**
  * **Previous-Year Persistence Baseline:** Always outputs the population of the previous year (represented by the `Prev_Population` feature).
  * **Random Forest Regressor**
  * **Gradient Boosting Regressor**
  * **XGBoost Regressor**
* **Meta-Estimator:**
  * A non-negative, intercept-free `LinearRegression` model (`positive=True, fit_intercept=False`) that learns the optimal combination weights of the base models.

### Chronological validation via `ChronologicalStackingRegressor`
Standard stacking estimators (like `sklearn.ensemble.StackingRegressor`) use random K-fold cross-validation, which introduces severe look-ahead bias on time-series data (e.g. using year 2022 to predict year 2015).

To prevent this:
1. `ChronologicalStackingRegressor` splits the training data chronologically using an expanding window.
2. For each year $t$ in the validation period, base estimators are trained strictly on data prior to year $t$ to predict year $t$'s population.
3. This creates a leakage-free matrix of out-of-sample base model predictions.
4. The meta-estimator trains on this chronological matrix to learn combining weights.
5. Finally, the base estimators are refit on the entire historical dataset for forecasting the future.

## Forecast with known future inputs

Without extra inputs, the script creates a recent-average scenario. For a more meaningful forecast, provide a CSV containing one or more future rows with these columns:

```csv
Year,Harvest,MaxTemp,MinTemp,Precipitation,Snow,SnowDepth
2024,192000,61.8,42.6,0.09,0.18,1.7
```

Then run:

```bash
python population_prediction.py --future-data future_inputs.csv
```

For multiple years, rows are forecast recursively: each predicted population becomes part of the history for the next row. To generate a multi-year baseline scenario instead, use `--forecast-years`, for example:

```bash
python population_prediction.py --forecast-years 3
```

Use `python population_prediction.py --help` to see all output-path and backtest options.

## Hyperparameter tuning

Base estimator hyperparameters can be optimized using Optuna. The tuning process uses chronological cross-validation (`TimeSeriesSplit`) rather than standard random cross-validation to ensure that hyperparameters are not selected based on look-ahead data leakage.

To run the tuning script:

```bash
pip install optuna
python tune_hyperparameters.py
```

## CI/CD Integration

The repository includes a GitHub Actions workflow configuration in `.github/workflows/test.yml`. It automatically runs the unit test suite (`pytest`) on every commit and pull request to verify that data loading, chronological lags, pipeline steps, and model prediction shapes remain stable.

## Project layout

```text
population_prediction.py   # Main pipeline: training, backtest, forecasting, plotting
tune_hyperparameters.py    # Optuna-based hyperparameter tuning using TimeSeriesSplit
test_model.py              # Unit tests for data loading, lag safety, and model contract
final_data.csv             # Historical annual Minnesota deer dataset (14 observations)
requirements.txt           # Runtime and test dependencies
.github/workflows/test.yml # GitHub Actions automated CI workflow
```

## Data limitations & Chronological Stacking

Fourteen annual rows is an extremely small dataset for machine learning. Standard validation techniques (such as random K-fold CV) fail here because:
1. They introduce target leakage (using future years to predict past years).
2. They drastically overestimate model performance.

To solve this, a **Chronological Stacking** architecture was chosen:
* **Feature Engineering:** Features are engineered chronologically; lag features use only information available *before* the predicted year.
* **Meta-Learner training:** The stack uses expanding-window training so that base estimators (Random Forest, Gradient Boosting, XGBoost, and a persistence baseline) are only trained on past history when producing predictions for the linear meta-model.
* **Metrics:** Due to the small three-year holdout window (2021-2023), the R² score can be unstable because the actual population values are highly clustered. Metrics like MAE and MAPE (5.59%) are more robust indicators of model accuracy here.
