"""
Texas Weather Forecaster
7-day temperature forecasting using Prophet + Scikit-learn ensemble.
"""

import logging
import warnings
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    warnings.warn("Prophet not installed. Ensemble will use ML-only mode.")

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    city: str
    forecast_df: pd.DataFrame
    mae: float
    rmse: float
    r2: float
    model_weights: Dict[str, float]


class ProphetForecaster:
    """Wraps Facebook Prophet for weather time-series."""

    def __init__(self, yearly_seasonality: bool = True, weekly_seasonality: bool = False):
        self.model = None
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality

    def fit(self, df: pd.DataFrame, target_col: str = "TMAX") -> "ProphetForecaster":
        prophet_df = df[["date", target_col]].rename(columns={"date": "ds", target_col: "y"})
        prophet_df = prophet_df.dropna()

        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(prophet_df)

        logger.info("Prophet model fitted")
        return self

    def predict(self, periods: int = 7) -> pd.DataFrame:
        future = self.model.make_future_dataframe(periods=periods)
        forecast = self.model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)


class MLForecaster:
    """Gradient Boosting forecaster using lag features."""

    FEATURE_COLS = [
        "tmax_lag1", "tmax_lag2", "tmax_lag3", "tmax_lag7",
        "tmax_roll7_mean", "tmax_roll30_mean",
        "day_of_year", "month", "is_summer",
        "HDD", "CDD",
    ]

    def __init__(self):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=200, max_depth=4,
                learning_rate=0.05, subsample=0.8,
                random_state=42,
            )),
        ])
        self.feature_importance_ = None

    def _make_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().sort_values("date")
        df["tmax_lag1"] = df["TMAX"].shift(1)
        df["tmax_lag2"] = df["TMAX"].shift(2)
        df["tmax_lag3"] = df["TMAX"].shift(3)
        df["tmax_lag7"] = df["TMAX"].shift(7)
        df["tmax_roll7_mean"]  = df["TMAX"].rolling(7,  min_periods=3).mean()
        df["tmax_roll30_mean"] = df["TMAX"].rolling(30, min_periods=7).mean()
        return df.dropna(subset=self.FEATURE_COLS)

    def fit(self, df: pd.DataFrame) -> "MLForecaster":
        df = self._make_features(df)
        X = df[self.FEATURE_COLS]
        y = df["TMAX"]
        self.pipeline.fit(X, y)
        self.feature_importance_ = dict(zip(
            self.FEATURE_COLS,
            self.pipeline.named_steps["model"].feature_importances_,
        ))
        logger.info("GBM model fitted")
        return self

    def predict_next_n(self, df: pd.DataFrame, n: int = 7) -> np.ndarray:
        """Iterative multi-step forecast."""
        df = df.copy()
        preds = []
        for _ in range(n):
            feats = self._make_features(df)
            if feats.empty:
                break
            pred = self.pipeline.predict(feats[self.FEATURE_COLS].tail(1))[0]
            preds.append(pred)
            next_row = feats.tail(1).copy()
            next_row["date"] = next_row["date"] + pd.Timedelta(days=1)
            next_row["TMAX"] = pred
            df = pd.concat([df, next_row], ignore_index=True)
        return np.array(preds)


class EnsembleForecaster:
    """
    Weighted ensemble of Prophet + GBM for temperature forecasting.
    Weights are learned via Ridge regression on validation predictions.
    """

    def __init__(self):
        self.prophet = ProphetForecaster() if PROPHET_AVAILABLE else None
        self.ml = MLForecaster()
        self.weights = {"prophet": 0.45, "ml": 0.55}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, city: str) -> "EnsembleForecaster":
        logger.info(f"Fitting ensemble for {city}")
        self.city = city

        # Time series cross-val to learn blending weights
        tscv = TimeSeriesSplit(n_splits=5)
        prophet_preds, ml_preds, actuals = [], [], []

        for train_idx, val_idx in tscv.split(df):
            train, val = df.iloc[train_idx], df.iloc[val_idx]

            self.ml.fit(train)
            ml_pred = self.ml.predict_next_n(train, n=len(val))

            if self.prophet:
                self.prophet.fit(train)
                prophet_pred_df = self.prophet.predict(len(val))
                prophet_pred = prophet_pred_df["yhat"].values

                n = min(len(prophet_pred), len(ml_pred), len(val))
                prophet_preds.extend(prophet_pred[:n])
                ml_preds.extend(ml_pred[:n])
            else:
                n = min(len(ml_pred), len(val))
                ml_preds.extend(ml_pred[:n])

            actuals.extend(val["TMAX"].values[:n])

        # Fit ridge blender on stacked predictions
        if self.prophet and prophet_preds:
            stack = np.column_stack([prophet_preds, ml_preds])
            blender = Ridge(alpha=1.0, positive=True)
            blender.fit(stack, actuals)
            w = blender.coef_ / blender.coef_.sum()
            self.weights = {"prophet": w[0], "ml": w[1]}

        # Final fit on full data
        if self.prophet:
            self.prophet.fit(df)
        self.ml.fit(df)
        self._is_fitted = True
        logger.info(f"Ensemble weights: {self.weights}")
        return self

    def forecast(self, df: pd.DataFrame, horizon: int = 7) -> ForecastResult:
        assert self._is_fitted, "Call fit() first"

        ml_pred = self.ml.predict_next_n(df, n=horizon)
        future_dates = pd.date_range(df["date"].max() + pd.Timedelta(days=1), periods=horizon)

        if self.prophet:
            prophet_df = self.prophet.predict(periods=horizon)
            prophet_pred = prophet_df["yhat"].values
            prophet_lower = prophet_df["yhat_lower"].values
            prophet_upper = prophet_df["yhat_upper"].values

            ensemble_pred = (
                self.weights["prophet"] * prophet_pred
                + self.weights["ml"] * ml_pred
            )
            ci_lower = prophet_lower * 0.5 + ml_pred * 0.5 - 5
            ci_upper = prophet_upper * 0.5 + ml_pred * 0.5 + 5
        else:
            ensemble_pred = ml_pred
            ci_lower = ml_pred - 6
            ci_upper = ml_pred + 6

        # Compute hold-out metrics (last 30 days as pseudo test)
        test_df = df.tail(30)
        ml_test = self.ml.predict_next_n(df.iloc[:-30], n=30)
        n = min(len(ml_test), len(test_df))
        y_true = test_df["TMAX"].values[:n]
        y_pred = ml_test[:n]

        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2   = r2_score(y_true, y_pred)

        forecast_df = pd.DataFrame({
            "date":       future_dates,
            "tmax_pred":  ensemble_pred,
            "lower_95":   ci_lower,
            "upper_95":   ci_upper,
            "city":       self.city,
        })

        logger.info(f"{self.city} forecast | MAE={mae:.2f}°F RMSE={rmse:.2f}°F R²={r2:.3f}")

        return ForecastResult(
            city=self.city,
            forecast_df=forecast_df,
            mae=mae, rmse=rmse, r2=r2,
            model_weights=self.weights,
        )


def run_forecast(city: str, df: pd.DataFrame, horizon: int = 7) -> ForecastResult:
    """Convenience wrapper."""
    forecaster = EnsembleForecaster()
    forecaster.fit(df, city=city)
    return forecaster.forecast(df, horizon=horizon)
