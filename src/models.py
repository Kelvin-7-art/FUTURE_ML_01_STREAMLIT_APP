import json
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from typing import Optional, Tuple, Any

from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.arima.model import ARIMA

# ----------------------------
# Optional deps (DON'T hard-import on Streamlit Cloud)
# ----------------------------
try:
    from prophet import Prophet  # type: ignore
    _PROPHET_AVAILABLE = True
except Exception:
    Prophet = None  # type: ignore
    _PROPHET_AVAILABLE = False

try:
    import torch  # type: ignore
    _TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False

try:
    from chronos import ChronosPipeline  # type: ignore
    _CHRONOS_AVAILABLE = True
except Exception:
    ChronosPipeline = None  # type: ignore
    _CHRONOS_AVAILABLE = False


def load_config(config_path: str = "models/config.json") -> dict:
    """Load model configuration from JSON file."""
    path = Path(config_path)
    if not path.exists():
        return {"freq": "W-MON", "seasonal_periods": 52, "default_horizon": 13}

    with open(config_path, "r") as f:
        return json.load(f)


def get_available_models() -> dict:
    """Get dictionary of available model names and their display names."""
    models = {
        "ses": "SES (Simple Exponential Smoothing)",
        "holt": "Holt (Double Exponential Smoothing)",
        "holt_winters": "Holt-Winters (Triple Exponential Smoothing)",
        "arima": "ARIMA",
        "intermittent": "Intermittent (Croston's Method)",
    }

    # Only show these if installed (prevents Cloud crashes)
    if _PROPHET_AVAILABLE:
        models["prophet"] = "Prophet"
    if _TORCH_AVAILABLE and _CHRONOS_AVAILABLE:
        models["chronos"] = "GenAI Amazon Chronos"

    return models


def model_supports_confidence_intervals(model_name: str) -> bool:
    """Check if a model supports confidence intervals."""
    return model_name in ["arima", "holt_winters", "prophet", "chronos"]


def _require_prophet():
    if not _PROPHET_AVAILABLE:
        raise ModuleNotFoundError(
            "Prophet is not installed in this environment. "
            "Remove Prophet from the dropdown or add it to requirements."
        )
    return Prophet  # type: ignore


def _require_chronos():
    if not (_TORCH_AVAILABLE and _CHRONOS_AVAILABLE):
        raise ModuleNotFoundError(
            "Chronos requires torch + chronos-forecasting, which are not installed in this environment. "
            "Disable Chronos for deployment or add the required packages."
        )
    return torch, ChronosPipeline  # type: ignore


@st.cache_resource
def load_chronos_pipeline():
    """Load the Chronos pipeline (cached for performance). Only called if deps exist."""
    _torch, _ChronosPipeline = _require_chronos()

    chronos_config_path = Path("models/chronos_config.json")
    pipeline_id = "amazon/chronos-t5-base"
    if chronos_config_path.exists():
        with open(chronos_config_path, "r") as f:
            chronos_config = json.load(f)
        pipeline_id = chronos_config.get("pipeline_id", pipeline_id)

    # Keep on CPU for Streamlit Cloud compatibility
    pipeline = _ChronosPipeline.from_pretrained(
        pipeline_id,
        device_map="cpu",
        torch_dtype=_torch.float32,
    )
    return pipeline


def fit_croston(data: pd.Series, alpha: float = 0.1) -> dict:
    """
    Fit Croston's method for intermittent demand forecasting.
    Returns a lightweight bundle you can serialize.
    """
    demand = data.values.astype(float)
    n = len(demand)

    if n == 0:
        return {"forecast_value": 0.0, "z": 0.0, "p": 1.0, "alpha": alpha}

    nz_idx = np.where(demand > 0)[0]
    if len(nz_idx) == 0:
        return {"forecast_value": 0.0, "z": 0.0, "p": 1.0, "alpha": alpha}

    z = np.zeros(n, dtype=float)
    p = np.zeros(n, dtype=float)

    first = nz_idx[0]
    z[first] = demand[first]
    p[first] = 1.0
    last_demand_period = first

    for t in range(first + 1, n):
        if demand[t] > 0:
            z[t] = alpha * demand[t] + (1 - alpha) * z[t - 1]
            p[t] = alpha * (t - last_demand_period) + (1 - alpha) * p[t - 1]
            last_demand_period = t
        else:
            z[t] = z[t - 1]
            p[t] = p[t - 1]

    final_z = z[-1] if z[-1] > 0 else float(demand[nz_idx].mean())
    final_p = p[-1] if p[-1] > 0 else 1.0
    forecast_value = final_z / max(final_p, 1e-9)

    return {"forecast_value": float(forecast_value), "z": float(final_z), "p": float(final_p), "alpha": float(alpha)}


def train_model(
    weekly_sales: pd.Series,
    model_name: str,
    seasonal_periods: int = 52,
) -> Tuple[Optional[Any], Optional[str]]:
    """Train a time series model on the provided data."""
    try:
        if model_name == "ses":
            model = SimpleExpSmoothing(weekly_sales, initialization_method="estimated")
            fitted_model = model.fit()

        elif model_name == "holt":
            model = ExponentialSmoothing(
                weekly_sales,
                trend="add",
                seasonal=None,
                initialization_method="estimated",
            )
            fitted_model = model.fit()

        elif model_name == "holt_winters":
            if len(weekly_sales) < seasonal_periods * 2:
                return None, (
                    f"Not enough data for Holt-Winters. Need at least {seasonal_periods * 2} weeks, "
                    f"have {len(weekly_sales)}."
                )
            model = ExponentialSmoothing(
                weekly_sales,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_periods,
                initialization_method="estimated",
            )
            fitted_model = model.fit()

        elif model_name == "arima":
            model = ARIMA(weekly_sales, order=(1, 1, 1))
            fitted_model = model.fit()

        elif model_name == "prophet":
            _Prophet = _require_prophet()
            prophet_df = pd.DataFrame({"ds": weekly_sales.index, "y": weekly_sales.values})
            m = _Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
            m.fit(prophet_df)
            fitted_model = m

        elif model_name == "intermittent":
            fitted_model = fit_croston(weekly_sales)

        elif model_name == "chronos":
            # Chronos is pretrained: we store pipeline id + context (history)
            _torch, _ = _require_chronos()
            pipeline = load_chronos_pipeline()
            fitted_model = {"pipeline": pipeline, "context": weekly_sales.values.astype(np.float32)}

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
    with_confidence: bool = False,
) -> Tuple[pd.Series, Optional[pd.DataFrame]]:
    """Generate forecast from a fitted model."""
    forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=7),
        periods=horizon,
        freq="W-MON",
    )

    try:
        # ----------------------------
        # Intermittent (Croston)
        # ----------------------------
        if model_name == "intermittent":
            forecast_value = float(model.get("forecast_value", 0.0))
            forecast_values = pd.Series([forecast_value] * horizon, index=forecast_dates, name="forecast")
            return forecast_values, None

        # ----------------------------
        # Chronos (GenAI)
        # ----------------------------
        if model_name == "chronos":
            _torch, _ = _require_chronos()
            pipeline = model["pipeline"]
            context_np = np.asarray(model["context"], dtype=np.float32)
            context = _torch.tensor(context_np, dtype=_torch.float32)

            # Chronos returns a list of samples; each sample is a tuple where [0] is the forecast tensor
            samples = pipeline.predict(
                context=context,
                prediction_length=horizon,
                temperature=1.0,
                top_k=50,
                top_p=1.0,
                num_samples=20,
                limit_prediction_length=False,
            )

            # Stack to shape: (num_samples, horizon)
            sample_stack = _torch.stack([s[0].detach().cpu() for s in samples], dim=0)

            # Median forecast across samples -> (horizon,)
            median_fc = _torch.median(sample_stack, dim=0).values.numpy()
            forecast_values = pd.Series(median_fc, index=forecast_dates, name="forecast")

            conf_int = None
            if with_confidence:
                lower = _torch.quantile(sample_stack, 0.10, dim=0).numpy()
                upper = _torch.quantile(sample_stack, 0.90, dim=0).numpy()
                conf_int = pd.DataFrame({"lower": lower, "upper": upper}, index=forecast_dates)

            return forecast_values, conf_int

        # ----------------------------
        # Prophet
        # ----------------------------
        if model_name == "prophet":
            _require_prophet()
            future = pd.DataFrame({"ds": forecast_dates})
            pred = model.predict(future)
            forecast_values = pd.Series(pred["yhat"].values, index=forecast_dates, name="forecast")

            conf_int = None
            if with_confidence:
                conf_int = pd.DataFrame(
                    {"lower": pred["yhat_lower"].values, "upper": pred["yhat_upper"].values},
                    index=forecast_dates,
                )

            return forecast_values, conf_int

        # ----------------------------
        # ARIMA (statsmodels)
        # ----------------------------
        if model_name == "arima":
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
                    conf_int = pd.DataFrame(
                        {"lower": ci.iloc[:, 0].values, "upper": ci.iloc[:, 1].values},
                        index=forecast_dates,
                    )
                except Exception:
                    conf_int = None

            forecast_values.name = "forecast"
            return forecast_values, conf_int

        # ----------------------------
        # SES / Holt / Holt-Winters (statsmodels)
        # ----------------------------
        forecast_values = model.forecast(horizon)
        if isinstance(forecast_values, np.ndarray):
            forecast_values = pd.Series(forecast_values, index=forecast_dates)
        else:
            forecast_values.index = forecast_dates

        conf_int = None
        if with_confidence and model_name == "holt_winters":
            # Simulate intervals (not guaranteed available for all versions)
            try:
                sim = model.simulate(horizon, repetitions=500)
                # sim can be ndarray or DataFrame depending on statsmodels version
                if hasattr(sim, "quantile"):
                    lower = sim.quantile(0.025, axis=1).values
                    upper = sim.quantile(0.975, axis=1).values
                else:
                    # sim: (horizon, reps)
                    lower = np.quantile(sim, 0.025, axis=1)
                    upper = np.quantile(sim, 0.975, axis=1)
                conf_int = pd.DataFrame({"lower": lower, "upper": upper}, index=forecast_dates)
            except Exception:
                conf_int = None

        forecast_values.name = "forecast"
        return forecast_values, conf_int

    except Exception:
        forecast_values = pd.Series([0.0] * horizon, index=forecast_dates, name="forecast")
        return forecast_values, None
