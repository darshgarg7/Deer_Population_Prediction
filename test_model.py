import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from population_prediction import (
    ChronologicalStackingRegressor,
    FeatureEngineer,
    add_future_history_features,
    add_population_history_features,
    calculate_metrics,
    create_pipeline,
    forecast_future,
    load_dataset,
    make_baseline_future_data,
    walk_forward_backtest,
)


@pytest.fixture
def annual_data():
    years = np.arange(2010, 2022)
    return pd.DataFrame(
        {
            "Year": years,
            "Population": 700_000 + (years - 2010) * 25_000 + np.sin(years) * 15_000,
            "Harvest": 175_000 + (years - 2010) * 800,
            "MaxTemp": 58 + (years - 2010) * 0.2,
            "MinTemp": 39 + (years - 2010) * 0.15,
            "Precipitation": 0.10 + (years - 2010) * 0.001,
            "Snow": 0.20 - (years - 2010) * 0.002,
            "SnowDepth": 1.5 + np.cos(years) * 0.2,
        }
    )


def test_project_dataset_loads_in_chronological_order():
    data = load_dataset()
    assert len(data) == 14
    assert data["Year"].tolist() == sorted(data["Year"].tolist())
    assert data["Population"].notna().all()


def test_population_features_use_only_prior_years(annual_data):
    X, _ = add_population_history_features(annual_data)
    assert X.loc[4, "Prev_Population"] == pytest.approx(annual_data.loc[3, "Population"])
    assert X.loc[4, "Lag_4"] == pytest.approx(annual_data.loc[0, "Population"])

    changed = annual_data.copy()
    changed.loc[6, "Population"] *= 10
    changed_X, _ = add_population_history_features(changed)
    pd.testing.assert_series_equal(X.loc[6], changed_X.loc[6])


def test_feature_engineering_fills_early_lag_gaps(annual_data):
    X, y = add_population_history_features(annual_data)
    transformed = FeatureEngineer().fit_transform(X, y)
    assert transformed.isna().sum().sum() == 0
    assert "MaxTemp_Precipitation" in transformed.columns
    assert "Year" in transformed.columns


def test_default_pipeline_contains_chronological_stack():
    pipeline = create_pipeline()
    model = pipeline.named_steps["model"]
    assert isinstance(model, ChronologicalStackingRegressor)
    assert [name for name, _ in model.estimators] == [
        "population_persistence",
        "random_forest",
        "gradient_boosting",
        "xgboost",
    ]


def test_pipeline_fits_and_predicts(annual_data):
    X, y = add_population_history_features(annual_data)
    # A cheap estimator isolates the preprocessing contract in this unit test.
    pipeline = create_pipeline(GradientBoostingRegressor(random_state=42))
    pipeline.fit(X.iloc[:-1], y.iloc[:-1])
    prediction = pipeline.predict(X.iloc[[-1]])
    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


def test_walk_forward_backtest_is_chronological(annual_data):
    X, y = add_population_history_features(annual_data)
    backtest = walk_forward_backtest(
        X,
        y,
        test_years=2,
        pipeline_factory=lambda: create_pipeline(GradientBoostingRegressor(random_state=42)),
    )
    assert backtest["Year"].tolist() == [2020, 2021]
    assert (backtest["AbsoluteError"] >= 0).all()
    metrics = calculate_metrics(backtest["ActualPopulation"], backtest["PredictedPopulation"])
    assert set(metrics) == {"mae", "rmse", "mape_percent", "r2"}


def test_future_forecast_uses_latest_population_history(annual_data):
    X, y = add_population_history_features(annual_data)
    pipeline = create_pipeline(GradientBoostingRegressor(random_state=42)).fit(X, y)
    future_inputs = make_baseline_future_data(annual_data, forecast_years=2)
    forecast = forecast_future(pipeline, annual_data, future_inputs)
    assert forecast["Year"].tolist() == [2022, 2023]
    assert (forecast["PredictedPopulation"] > 0).all()

    row = add_future_history_features(future_inputs.iloc[[0]], y.tolist())
    assert row.iloc[0]["Prev_Population"] == pytest.approx(y.iloc[-1])


def test_invalid_backtest_window_is_rejected(annual_data):
    X, y = add_population_history_features(annual_data)
    with pytest.raises(ValueError, match="test_years"):
        walk_forward_backtest(X, y, test_years=len(X))
