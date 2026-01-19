import json
import numpy as np
import pandas as pd
import streamlit as st
import torch
from pathlib import Path
from typing import Optional, Tuple, Any
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from chronos import ChronosPipeline


def load_config(config_path: str = "models/config.json") -> dict:
    """Load model configuration from JSON file."""
    path = Path(config_path)
    if not path.exists():
        return {
            "freq": "W-MON",
            "seasonal_periods": 52,
            "default_horizon": 13
        }
    
    with open(config_path, 'r') as f:
        return json.load(f)


def get_available_models() -> dict:
    """Get dictionary of available model names and their display names."""
    return {
        "ses": "SES (Simple Exponential Smoothing)",
        "holt": "Holt (Double Exponential Smoothing)",
        "holt_winters": "Holt-Winters (Triple Exponential Smoothing)",
        "arima": "ARIMA",
        "prophet": "Prophet",
        "intermittent": "Intermittent (Croston's Method)",
        "chronos": "GenAI Amazon Chronos"
    }


def model_supports_confidence_intervals(model_name: str) -> bool:
    """Check if a model supports confidence intervals."""
    return model_name in ["arima", "holt_winters", "prophet", "chronos"]


@st.cache_resource
def load_chronos_pipeline():
    """Load the Chronos pipeline (cached for performance)."""
    chronos_config_path = Path("models/chronos_config.json")
    if chronos_config_path.exists():
        with open(chronos_config_path, 'r') as f:
            chronos_config = json.load(f)
        pipeline_id = chronos_config.get("pipeline_id", "amazon/chronos-t5-base")
    else:
        pipeline_id = "amazon/chronos-t5-base"
    
    pipeline = ChronosPipeline.from_pretrained(
        pipeline_id,
        device_map="cpu",
        torch_dtype=torch.float32
    )
    return pipeline


def fit_croston(data: pd.Series, alpha: float = 0.1) -> dict:
    """
    Fit Croston's method for intermittent demand forecasting.
    
    Args:
        data: Time series of demand values
        alpha: Smoothing parameter (0 < alpha < 1)
        
    Returns:
        Dictionary with fitted parameters
    """
    demand = data.values
    n = len(demand)
    
    z = np.zeros(n)
    p = np.zeros(n)
    
    first_nonzero = np.argmax(demand > 0)
    z[first_nonzero] = demand[first_nonzero]
    p[first_nonzero] = 1
    
    last_demand_period = first_nonzero
    
    for t in range(first_nonzero + 1, n):
        if demand[t] > 0:
            z[t] = alpha * demand[t] + (1 - alpha) * z[t-1]
            p[t] = alpha * (t - last_demand_period) + (1 - alpha) * p[t-1]
            last_demand_period = t
        else:
            z[t] = z[t-1]
            p[t] = p[t-1]
    
    final_z = z[-1] if z[-1] > 0 else demand[demand > 0].mean() if any(demand > 0) else 1
    final_p = p[-1] if p[-1] > 0 else 1
    
    forecast_value = final_z / final_p
    
    return {
        'forecast_value': forecast_value,
        'z': final_z,
        'p': final_p,
        'alpha': alpha
    }


def train_model(
    weekly_sales: pd.Series,
    model_name: str,
    seasonal_periods: int = 52
) -> Tuple[Optional[Any], Optional[str]]:
    """
    Train a time series model on the provided data.
    
    Args:
        weekly_sales: Weekly sales time series
        model_name: Name of the model to train
        seasonal_periods: Seasonal period for Holt-Winters
        
    Returns:
        Tuple of (fitted model, error message if any)
    """
    try:
        if model_name == "ses":
            model = SimpleExpSmoothing(weekly_sales, initialization_method="estimated")
            fitted_model = model.fit()
            
        elif model_name == "holt":
            model = ExponentialSmoothing(
                weekly_sales,
                trend='add',
                seasonal=None,
                initialization_method="estimated"
            )
            fitted_model = model.fit()
            
        elif model_name == "holt_winters":
            if len(weekly_sales) < seasonal_periods * 2:
                return None, f"Not enough data for Holt-Winters. Need at least {seasonal_periods * 2} weeks, have {len(weekly_sales)}."
            
            model = ExponentialSmoothing(
                weekly_sales,
                trend='add',
                seasonal='add',
                seasonal_periods=seasonal_periods,
                initialization_method="estimated"
            )
            fitted_model = model.fit()
            
        elif model_name == "arima":
            model = ARIMA(weekly_sales, order=(1, 1, 1))
            fitted_model = model.fit()
            
        elif model_name == "prophet":
            prophet_df = pd.DataFrame({
                'ds': weekly_sales.index,
                'y': weekly_sales.values
            })
            model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
            fitted_model = model.fit(prophet_df)
            
        elif model_name == "intermittent":
            fitted_model = fit_croston(weekly_sales)
            
        elif model_name == "chronos":
            pipeline = load_chronos_pipeline()
            fitted_model = {
                'pipeline': pipeline,
                'context': weekly_sales.values
            }
            
        else:
            return None, f"Unknown model type: {model_name}"
        
        return fitted_model, None
        
    except Exception as e:
        return None, f"Error training {model_name}: {str(e)}"


def generate_forecast(
    model: Any,
    model_name: str,
    horizon: int,
    last_date: pd.Timestamp,
    with_confidence: bool = False
) -> Tuple[pd.Series, Optional[pd.DataFrame]]:
    """
    Generate forecast from a fitted model.
    
    Args:
        model: Fitted statsmodels model
        model_name: Name of the model type
        horizon: Number of periods to forecast
        last_date: Last date in the historical data
        with_confidence: Whether to include confidence intervals
        
    Returns:
        Tuple of (forecast series, confidence intervals DataFrame or None)
    """
    forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=7),
        periods=horizon,
        freq='W-MON'
    )
    
    try:
        if model_name == "intermittent":
            forecast_value = model['forecast_value']
            forecast_values = pd.Series([forecast_value] * horizon, index=forecast_dates, name='forecast')
            return forecast_values, None
            
        elif model_name == "chronos":
            pipeline = model['pipeline']
            context = torch.tensor(model['context'], dtype=torch.float32)
            
            forecast_result = pipeline.predict(
                context=context,
                prediction_length=horizon,
                num_samples=20
            )
            
            median_forecast = np.median(forecast_result.numpy(), axis=1)[0]
            forecast_values = pd.Series(median_forecast, index=forecast_dates, name='forecast')
            
            conf_int = None
            if with_confidence:
                lower = np.percentile(forecast_result.numpy(), 10, axis=1)[0]
                upper = np.percentile(forecast_result.numpy(), 90, axis=1)[0]
                conf_int = pd.DataFrame({
                    'lower': lower,
                    'upper': upper
                }, index=forecast_dates)
            
            return forecast_values, conf_int
            
        elif model_name == "prophet":
            future = pd.DataFrame({'ds': forecast_dates})
            prediction = model.predict(future)
            forecast_values = pd.Series(prediction['yhat'].values, index=forecast_dates, name='forecast')
            
            conf_int = None
            if with_confidence:
                conf_int = pd.DataFrame({
                    'lower': prediction['yhat_lower'].values,
                    'upper': prediction['yhat_upper'].values
                }, index=forecast_dates)
            
            return forecast_values, conf_int
            
        elif model_name == "arima":
            forecast_result = model.get_forecast(steps=horizon)
            forecast_values = forecast_result.predicted_mean
            
            if isinstance(forecast_values, np.ndarray):
                forecast_values = pd.Series(forecast_values, index=forecast_dates)
            else:
                forecast_values.index = forecast_dates
            
            conf_int = None
            if with_confidence:
                try:
                    ci = forecast_result.conf_int(alpha=0.05)
                    conf_int = pd.DataFrame({
                        'lower': ci.iloc[:, 0].values,
                        'upper': ci.iloc[:, 1].values
                    }, index=forecast_dates)
                except:
                    pass
                    
        else:
            forecast_values = model.forecast(horizon)
            
            if isinstance(forecast_values, np.ndarray):
                forecast_values = pd.Series(forecast_values, index=forecast_dates)
            else:
                forecast_values.index = forecast_dates
            
            conf_int = None
            if with_confidence and model_name == "holt_winters":
                try:
                    sim = model.simulate(horizon, repetitions=1000)
                    conf_int = pd.DataFrame({
                        'lower': sim.quantile(0.025, axis=1).values,
                        'upper': sim.quantile(0.975, axis=1).values
                    }, index=forecast_dates)
                except:
                    pass
        
        forecast_values.name = 'forecast'
        return forecast_values, conf_int
        
    except Exception as e:
        forecast_values = pd.Series([0] * horizon, index=forecast_dates, name='forecast')
        return forecast_values, None
