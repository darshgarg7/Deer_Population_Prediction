"""Script to tune hyperparameters for the stacked ensemble estimators using Optuna.

This script demonstrates how hyperparameter tuning is conducted on the 14-year dataset
using chronological validation (TimeSeriesSplit) to prevent data leakage.
"""

import logging
import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

from population_prediction import load_dataset, add_population_history_features, FeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def objective(trial):
    # Load dataset
    data = load_dataset()
    X, y = add_population_history_features(data)
    
    # Preprocess/engineer features
    engineer = FeatureEngineer()
    X_engineered = engineer.fit_transform(X, y)
    
    # TimeSeriesSplit (expanding window) to avoid time-travel leakage
    tscv = TimeSeriesSplit(n_splits=3)
    
    model_type = trial.suggest_categorical("model_type", ["random_forest", "gradient_boosting", "xgboost"])
    
    if model_type == "random_forest":
        n_estimators = trial.suggest_int("rf_n_estimators", 50, 300, step=50)
        max_depth = trial.suggest_int("rf_max_depth", 3, 8)
        min_samples_leaf = trial.suggest_int("rf_min_samples_leaf", 1, 3)
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )
    elif model_type == "gradient_boosting":
        n_estimators = trial.suggest_int("gb_n_estimators", 50, 250, step=50)
        learning_rate = trial.suggest_float("gb_learning_rate", 0.01, 0.1, log=True)
        max_depth = trial.suggest_int("gb_max_depth", 2, 5)
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            loss="huber",
            random_state=42
        )
    else:
        n_estimators = trial.suggest_int("xgb_n_estimators", 50, 300, step=50)
        learning_rate = trial.suggest_float("xgb_learning_rate", 0.01, 0.1, log=True)
        max_depth = trial.suggest_int("xgb_max_depth", 2, 5)
        reg_lambda = trial.suggest_float("xgb_reg_lambda", 1.0, 10.0)
        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            reg_lambda=reg_lambda,
            random_state=42,
            n_jobs=1
        )
        
    errors = []
    for train_idx, val_idx in tscv.split(X_engineered):
        X_train, X_val = X_engineered.iloc[train_idx], X_engineered.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Fit on training fold
        model.fit(X_train, y_train)
        
        # Evaluate on validation fold
        preds = model.predict(X_val)
        errors.append(mean_absolute_error(y_val, preds))
        
    return np.mean(errors)

def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    print("Running 30 Optuna trials to tune base estimator hyperparameters...")
    study.optimize(objective, n_trials=30)
    
    print("\nBest trial:")
    trial = study.best_trial
    print(f"  Validation MAE: {trial.value:,.2f} deer")
    print("  Parameters: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

if __name__ == "__main__":
    main()
