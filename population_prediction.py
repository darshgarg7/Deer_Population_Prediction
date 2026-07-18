"""Train, backtest, and run the deer population stacked ensemble.

The dataset is an annual time series, so every evaluation and target-derived
feature in this module is chronological. Running this file writes human-readable
results to ``results/`` and a reusable model bundle to ``models/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Callable, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y
from xgboost import XGBRegressor


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "final_data.csv"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "deer_population_model.joblib"

# Keep custom estimator class paths stable when this file is launched as a
# script. Without the alias, pickle records ``__main__.FeatureEngineer`` and a
# saved bundle cannot be loaded from another Python process.
if __name__ == "__main__":
    sys.modules.setdefault("population_prediction", sys.modules[__name__])

RAW_FEATURES = [
    "Year",
    "Harvest",
    "MaxTemp",
    "MinTemp",
    "Precipitation",
    "Snow",
    "SnowDepth",
]
HISTORY_FEATURES = [
    "Prev_Population",
    "Moving_Avg",
    "Rolling_Std",
    "Prev_Year_Growth",
    "Lag_4",
]
ENGINEERED_FEATURES = [
    "Interaction_Temperature_Precipitation",
    "MaxTemp_Squared",
    "MaxTemp_Precipitation",
    "Precipitation_Squared",
]
MODEL_FEATURES = RAW_FEATURES + HISTORY_FEATURES + ENGINEERED_FEATURES


def load_dataset(filepath: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate the annual population dataset."""
    path = Path(filepath).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path, comment="#")
    required = {"Population", *RAW_FEATURES}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    data = data[list(required)].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    invalid_rows = data[data[list(required)].isna().any(axis=1)]
    if not invalid_rows.empty:
        row_numbers = ", ".join(str(index + 2) for index in invalid_rows.index[:5])
        raise ValueError(f"Dataset contains missing or non-numeric values near CSV row(s): {row_numbers}")
    if data["Year"].duplicated().any():
        years = data.loc[data["Year"].duplicated(keep=False), "Year"].astype(int).tolist()
        raise ValueError(f"Dataset contains duplicate years: {years}")
    if len(data) < 8:
        raise ValueError("At least 8 annual observations are required for the stacked backtest.")

    data["Year"] = data["Year"].astype(int)
    return data.sort_values("Year").reset_index(drop=True)


def add_population_history_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build target lags using only populations known before each row's year."""
    if "Population" not in data:
        raise ValueError("Population is required to create historical lag features.")

    population = pd.to_numeric(data["Population"], errors="raise").astype(float)
    features = data.drop(columns="Population").copy()
    prior_population = population.shift(1)
    features["Prev_Population"] = prior_population
    features["Moving_Avg"] = prior_population.rolling(window=3, min_periods=1).mean()
    features["Rolling_Std"] = prior_population.rolling(window=3, min_periods=2).std()
    features["Prev_Year_Growth"] = population.pct_change(fill_method=None).shift(1)
    features["Lag_4"] = population.shift(4)
    return features, population.rename("Population")


def add_future_history_features(
    future_row: pd.DataFrame, population_history: Sequence[float]
) -> pd.DataFrame:
    """Attach lag values for a future row from observed/predicted history."""
    if len(future_row) != 1:
        raise ValueError("Future history features must be created one year at a time.")
    if not population_history:
        raise ValueError("Population history cannot be empty.")

    history = np.asarray(population_history, dtype=float)
    features = future_row.copy()
    features["Prev_Population"] = history[-1]
    features["Moving_Avg"] = history[-3:].mean()
    features["Rolling_Std"] = history[-3:].std(ddof=1) if len(history) >= 2 else 0.0
    features["Prev_Year_Growth"] = (
        history[-1] / history[-2] - 1.0
        if len(history) >= 2 and history[-2] != 0
        else 0.0
    )
    features["Lag_4"] = history[-4] if len(history) >= 4 else history[0]
    return features


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add environmental interactions and consistently fill early lag gaps."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        engineered = self._engineer_features(X, y)
        self.columns_ = list(engineered.columns)
        medians = engineered.median(numeric_only=True).reindex(self.columns_)
        self.fill_values_ = medians.fillna(0.0)
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | None = None, **fit_params):
        engineered = self._engineer_features(X, y)
        self.columns_ = list(engineered.columns)
        medians = engineered.median(numeric_only=True).reindex(self.columns_)
        self.fill_values_ = medians.fillna(0.0)
        return engineered.reindex(columns=self.columns_).fillna(self.fill_values_)

    def transform(self, X: pd.DataFrame):
        check_is_fitted(self, ["columns_", "fill_values_"])
        engineered = self._engineer_features(X)
        return engineered.reindex(columns=self.columns_).fillna(self.fill_values_)

    @staticmethod
    def _engineer_features(
        X: pd.DataFrame | tuple[pd.DataFrame, pd.Series], y: pd.Series | None = None
    ) -> pd.DataFrame:
        if isinstance(X, tuple):
            X, tuple_y = X
            y = tuple_y if y is None else y
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("Input dataset is empty.")

        features = X.copy()
        missing_raw = sorted(set(RAW_FEATURES).difference(features.columns))
        if missing_raw:
            raise ValueError(f"Input is missing required features: {', '.join(missing_raw)}")

        # Backward-compatible convenience for callers that provide raw X and y.
        if not set(HISTORY_FEATURES).issubset(features.columns):
            if y is not None:
                temporary = features.copy()
                temporary["Population"] = pd.Series(np.asarray(y), index=features.index)
                features, _ = add_population_history_features(temporary)
            else:
                for column in HISTORY_FEATURES:
                    if column not in features:
                        features[column] = np.nan

        features["Interaction_Temperature_Precipitation"] = (
            features["MaxTemp"] * features["Precipitation"]
        )
        features["MaxTemp_Squared"] = features["MaxTemp"] ** 2
        features["MaxTemp_Precipitation"] = features["MaxTemp"] * features["Precipitation"]
        features["Precipitation_Squared"] = features["Precipitation"] ** 2
        return features[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")


class ChronologicalStackingRegressor(RegressorMixin, BaseEstimator):
    """A leakage-safe stack trained with expanding-window meta-features.

    Scikit-learn's standard ``StackingRegressor`` uses ordinary K-fold splits.
    Annual time-series data needs an expanding window so that a base learner
    never sees future years while producing predictions for the meta-learner.
    """

    def __init__(self, estimators, final_estimator=None, min_train_size: int = 4):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.min_train_size = min_train_size

    def fit(self, X, y):
        X_checked, y_checked = check_X_y(X, y, dtype=float)
        if len(self.estimators) < 2:
            raise ValueError("A stacked ensemble requires at least two base estimators.")
        if len(X_checked) < 4:
            raise ValueError("At least four observations are required to fit the stack.")

        first_meta_index = min(max(2, self.min_train_size), len(X_checked) - 2)
        meta_rows = []
        for row_index in range(first_meta_index, len(X_checked)):
            row_predictions = []
            for _, estimator in self.estimators:
                fold_estimator = clone(estimator)
                fold_estimator.fit(X_checked[:row_index], y_checked[:row_index])
                row_predictions.append(float(fold_estimator.predict(X_checked[row_index : row_index + 1])[0]))
            meta_rows.append(row_predictions)

        self.final_estimator_ = clone(
            self.final_estimator
            if self.final_estimator is not None
            else LinearRegression(positive=True, fit_intercept=False)
        )
        self.final_estimator_.fit(np.asarray(meta_rows), y_checked[first_meta_index:])

        self.estimators_ = []
        self.named_estimators_ = {}
        for name, estimator in self.estimators:
            fitted = clone(estimator).fit(X_checked, y_checked)
            self.estimators_.append((name, fitted))
            self.named_estimators_[name] = fitted
        self.n_features_in_ = X_checked.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, ["estimators_", "final_estimator_", "n_features_in_"])
        X_checked = check_array(X, dtype=float)
        base_predictions = np.column_stack(
            [estimator.predict(X_checked) for _, estimator in self.estimators_]
        )
        return np.asarray(self.final_estimator_.predict(base_predictions), dtype=float)


class PreviousPopulationRegressor(RegressorMixin, BaseEstimator):
    """A persistence baseline used as one member of the ensemble stack."""

    def __init__(self, feature_index: int = MODEL_FEATURES.index("Prev_Population")):
        self.feature_index = feature_index

    def fit(self, X, y):
        X_checked, _ = check_X_y(X, y, dtype=float)
        self.n_features_in_ = X_checked.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "n_features_in_")
        X_checked = check_array(X, dtype=float)
        return np.asarray(X_checked[:, self.feature_index], dtype=float)


FeatureEngineer.__module__ = "population_prediction"
ChronologicalStackingRegressor.__module__ = "population_prediction"
PreviousPopulationRegressor.__module__ = "population_prediction"


def create_stacked_model(random_state: int = 42) -> ChronologicalStackingRegressor:
    """Create the deterministic persistence + tree-model stack."""
    estimators = [
        ("population_persistence", PreviousPopulationRegressor()),
        (
            "random_forest",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=1,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "gradient_boosting",
            GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=2,
                loss="huber",
                random_state=random_state,
            ),
        ),
        (
            "xgboost",
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=200,
                learning_rate=0.03,
                max_depth=2,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=5.0,
                random_state=random_state,
                n_jobs=1,
            ),
        ),
    ]
    return ChronologicalStackingRegressor(
        estimators=estimators,
        # Non-negative, intercept-free weights remain stable with very few
        # annual meta-training rows and keep the result easy to inspect.
        final_estimator=LinearRegression(positive=True, fit_intercept=False),
        min_train_size=5,
    )


def create_pipeline(model=None) -> Pipeline:
    """Create the feature engineering, scaling, and ensemble pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineer", FeatureEngineer()),
            ("model", model if model is not None else create_stacked_model()),
        ]
    )


class Preprocessor:
    """Compatibility wrapper for loading data and constructing safe lags."""

    def __init__(self, filepath: str | Path = DEFAULT_DATA_PATH):
        self.filepath = filepath

    def load_and_preprocess_data(self) -> tuple[pd.DataFrame, pd.Series]:
        return add_population_history_features(load_dataset(self.filepath))


def calculate_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float | None]:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    nonzero = actual_array != 0
    mape = (
        float(np.mean(np.abs((actual_array[nonzero] - predicted_array[nonzero]) / actual_array[nonzero])) * 100)
        if nonzero.any()
        else None
    )
    return {
        "mae": float(mean_absolute_error(actual_array, predicted_array)),
        "rmse": float(mean_squared_error(actual_array, predicted_array) ** 0.5),
        "mape_percent": mape,
        "r2": float(r2_score(actual_array, predicted_array)) if len(actual_array) >= 2 else None,
    }


def train_and_evaluate_model(X_train, y_train, X_test, y_test, pipeline):
    """Fit once and return predictions (kept as a small public helper)."""
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    LOGGER.info("Evaluation metrics: %s", calculate_metrics(y_test, predictions))
    return predictions


def walk_forward_backtest(
    X: pd.DataFrame,
    y: pd.Series,
    test_years: int = 3,
    pipeline_factory: Callable[[], Pipeline] = create_pipeline,
) -> pd.DataFrame:
    """Refit through each prior year and predict the next held-out year."""
    if test_years < 1 or test_years >= len(X) - 4:
        raise ValueError(f"test_years must be between 1 and {len(X) - 5} for this dataset.")

    rows = []
    first_test_index = len(X) - test_years
    for row_index in range(first_test_index, len(X)):
        pipeline = pipeline_factory()
        pipeline.fit(X.iloc[:row_index], y.iloc[:row_index])
        prediction = max(0.0, float(pipeline.predict(X.iloc[[row_index]])[0]))
        actual = float(y.iloc[row_index])
        rows.append(
            {
                "Year": int(X.iloc[row_index]["Year"]),
                "ActualPopulation": actual,
                "PredictedPopulation": prediction,
                "Error": prediction - actual,
                "AbsoluteError": abs(prediction - actual),
                "PercentError": abs(prediction - actual) / actual * 100 if actual else np.nan,
            }
        )
    return pd.DataFrame(rows)


def make_baseline_future_data(data: pd.DataFrame, forecast_years: int = 1) -> pd.DataFrame:
    """Create a documented recent-average scenario when future inputs are absent."""
    if forecast_years < 1:
        raise ValueError("forecast_years must be at least 1.")
    recent = data.tail(min(3, len(data)))
    averages = {column: float(recent[column].mean()) for column in RAW_FEATURES if column != "Year"}
    last_year = int(data["Year"].max())
    rows = []
    for offset in range(1, forecast_years + 1):
        rows.append({"Year": last_year + offset, **averages})
    return pd.DataFrame(rows, columns=RAW_FEATURES)


def load_future_data(filepath: str | Path, last_historical_year: int) -> pd.DataFrame:
    path = Path(filepath).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Future-input file not found: {path}")
    future = pd.read_csv(path, comment="#")
    missing = sorted(set(RAW_FEATURES).difference(future.columns))
    if missing:
        raise ValueError(f"Future-input file is missing columns: {', '.join(missing)}")
    future = future[RAW_FEATURES].copy()
    for column in RAW_FEATURES:
        future[column] = pd.to_numeric(future[column], errors="coerce")
    if future.isna().any().any():
        raise ValueError("Future-input file contains missing or non-numeric values.")
    future["Year"] = future["Year"].astype(int)
    future = future.sort_values("Year").reset_index(drop=True)
    if future["Year"].duplicated().any() or (future["Year"] <= last_historical_year).any():
        raise ValueError("Future years must be unique and later than the historical dataset.")
    expected_years = list(range(last_historical_year + 1, last_historical_year + len(future) + 1))
    if future["Year"].tolist() != expected_years:
        raise ValueError(
            f"Future years must be consecutive and start at {last_historical_year + 1}: {expected_years}"
        )
    return future


def forecast_future(
    pipeline: Pipeline, historical_data: pd.DataFrame, future_data: pd.DataFrame
) -> pd.DataFrame:
    """Forecast future rows recursively, using each prediction as later history."""
    population_history = historical_data["Population"].astype(float).tolist()
    rows = []
    for _, raw_row in future_data.iterrows():
        raw_frame = raw_row[RAW_FEATURES].to_frame().T
        model_frame = add_future_history_features(raw_frame, population_history)
        prediction = max(0.0, float(pipeline.predict(model_frame)[0]))
        population_history.append(prediction)
        output_row = {column: float(raw_row[column]) for column in RAW_FEATURES}
        output_row["Year"] = int(raw_row["Year"])
        output_row["PredictedPopulation"] = prediction
        rows.append(output_row)
    return pd.DataFrame(rows)


def save_plots(
    data: pd.DataFrame,
    backtest: pd.DataFrame,
    feature_importance: pd.DataFrame,
    results_dir: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(data["Year"], data["Population"], marker="o", label="Observed population")
    axis.plot(
        backtest["Year"],
        backtest["PredictedPopulation"],
        marker="o",
        linewidth=2.5,
        label="Walk-forward prediction",
    )
    axis.axvspan(backtest["Year"].min() - 0.25, backtest["Year"].max() + 0.25, alpha=0.08, color="tab:orange")
    axis.set(title="Minnesota deer population: observed vs. backtest", xlabel="Year", ylabel="Population")
    axis.ticklabel_format(style="plain", axis="y")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    plot_data = feature_importance.sort_values("Importance").tail(12)
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.barh(plot_data["Feature"], plot_data["Importance"], color="tab:green")
    axis.set(title="Stacked ensemble permutation importance", xlabel="Increase in MAE when shuffled")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=160)
    plt.close(fig)


def run_pipeline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    test_years: int = 3,
    forecast_years: int = 1,
    future_data_path: str | Path | None = None,
) -> dict:
    """Execute the complete workflow and return its serializable summary."""
    data = load_dataset(data_path)
    X, y = add_population_history_features(data)
    output_dir = Path(results_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_model_path = Path(model_path).expanduser().resolve()
    saved_model_path.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Running a %s-year walk-forward backtest", test_years)
    backtest = walk_forward_backtest(X, y, test_years=test_years)
    metrics = calculate_metrics(backtest["ActualPopulation"], backtest["PredictedPopulation"])

    LOGGER.info("Fitting the final stacked ensemble on all %s observations", len(data))
    final_pipeline = create_pipeline()
    final_pipeline.fit(X, y)

    if future_data_path is None:
        future_inputs = make_baseline_future_data(data, forecast_years=forecast_years)
        forecast_scenario = "recent_3_year_average_inputs"
    else:
        future_inputs = load_future_data(future_data_path, int(data["Year"].max()))
        forecast_scenario = "user_supplied_inputs"
    forecast = forecast_future(final_pipeline, data, future_inputs)

    importance_result = permutation_importance(
        final_pipeline,
        X,
        y,
        scoring="neg_mean_absolute_error",
        n_repeats=12,
        random_state=42,
    )
    feature_importance = pd.DataFrame(
        {"Feature": X.columns, "Importance": importance_result.importances_mean}
    ).sort_values("Importance", ascending=False)

    backtest.to_csv(output_dir / "backtest_predictions.csv", index=False, float_format="%.3f")
    forecast.to_csv(output_dir / "future_forecast.csv", index=False, float_format="%.3f")
    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False, float_format="%.6f")
    save_plots(data, backtest, feature_importance, output_dir)

    summary = {
        "data_path": str(Path(data_path).expanduser().resolve()),
        "observations": len(data),
        "historical_period": [int(data["Year"].min()), int(data["Year"].max())],
        "backtest_period": [int(backtest["Year"].min()), int(backtest["Year"].max())],
        "backtest_metrics": metrics,
        "forecast_scenario": forecast_scenario,
        "forecast": [
            {
                "year": int(row["Year"]),
                "predicted_population": float(row["PredictedPopulation"]),
            }
            for _, row in forecast.iterrows()
        ],
        "important_note": (
            "Only 14 annual observations are available. Treat forecasts as exploratory scenarios, "
            "not precise wildlife-management estimates."
        ),
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    summary_lines = [
        "Deer population stacked-ensemble results",
        f"Historical data: {summary['historical_period'][0]}-{summary['historical_period'][1]} ({len(data)} years)",
        f"Walk-forward backtest: {summary['backtest_period'][0]}-{summary['backtest_period'][1]}",
        f"MAE: {metrics['mae']:,.0f} deer",
        f"RMSE: {metrics['rmse']:,.0f} deer",
        f"MAPE: {metrics['mape_percent']:.2f}%",
        f"R2: {metrics['r2']:.3f}",
        "",
        f"Forecast scenario: {forecast_scenario}",
    ]
    summary_lines.extend(
        f"{int(row['Year'])}: {row['PredictedPopulation']:,.0f} deer" for _, row in forecast.iterrows()
    )
    summary_lines.extend(["", summary["important_note"]])
    (output_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    bundle = {
        "pipeline": final_pipeline,
        "trained_through_year": int(data["Year"].max()),
        "population_history": data[["Year", "Population"]].copy(),
        "raw_features": RAW_FEATURES,
        "model_features": MODEL_FEATURES,
    }
    joblib.dump(bundle, saved_model_path)
    return {**summary, "results_dir": str(output_dir), "model_path": str(saved_model_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Historical CSV path")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Artifact directory")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Saved model bundle path")
    parser.add_argument("--test-years", type=int, default=3, help="Number of final years to backtest")
    parser.add_argument("--forecast-years", type=int, default=1, help="Years to forecast with baseline inputs")
    parser.add_argument(
        "--future-data",
        type=Path,
        default=None,
        help="Optional CSV of future Year/Harvest/weather inputs; overrides --forecast-years",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    arguments = build_parser().parse_args(argv)
    summary = run_pipeline(
        data_path=arguments.data,
        results_dir=arguments.results_dir,
        model_path=arguments.model_path,
        test_years=arguments.test_years,
        forecast_years=arguments.forecast_years,
        future_data_path=arguments.future_data,
    )

    metrics = summary["backtest_metrics"]
    print("\nDeer population model complete")
    print(f"Backtest MAE:  {metrics['mae']:,.0f} deer")
    print(f"Backtest RMSE: {metrics['rmse']:,.0f} deer")
    print(f"Backtest MAPE: {metrics['mape_percent']:.2f}%")
    for forecast in summary["forecast"]:
        print(f"{forecast['year']} scenario forecast: {forecast['predicted_population']:,.0f} deer")
    print(f"Results: {summary['results_dir']}")
    print(f"Model:   {summary['model_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
