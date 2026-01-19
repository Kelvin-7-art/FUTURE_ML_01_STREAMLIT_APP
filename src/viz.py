import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from typing import Optional


def create_forecast_plot(
    history: pd.Series,
    forecast: pd.Series,
    confidence_intervals: Optional[pd.DataFrame] = None,
    title: str = "Sales Forecast"
) -> plt.Figure:
    """
    Create a line chart showing historical data and forecast.
    
    Args:
        history: Historical sales time series
        forecast: Forecast time series
        confidence_intervals: DataFrame with 'lower' and 'upper' columns
        title: Chart title
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(
        history.index, 
        history.values, 
        label='Historical Sales', 
        color='#2E86AB',
        linewidth=2
    )
    
    ax.plot(
        forecast.index, 
        forecast.values, 
        label='Forecast', 
        color='#E94F37',
        linewidth=2,
        linestyle='--'
    )
    
    if confidence_intervals is not None:
        ax.fill_between(
            forecast.index,
            confidence_intervals['lower'],
            confidence_intervals['upper'],
            alpha=0.3,
            color='#E94F37',
            label='95% Confidence Interval'
        )
    
    if len(history) > 0:
        ax.axvline(
            x=history.index[-1], 
            color='gray', 
            linestyle=':', 
            alpha=0.7,
            label='Forecast Start'
        )
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Sales ($)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    plt.tight_layout()
    return fig


def format_currency(value: float) -> str:
    """Format a number as currency."""
    if value >= 1_000_000:
        return f"${value/1_000_000:.2f}M"
    elif value >= 1_000:
        return f"${value/1_000:.1f}K"
    else:
        return f"${value:.2f}"


def create_forecast_table(forecast: pd.Series) -> pd.DataFrame:
    """
    Create a formatted DataFrame for the forecast table.
    
    Args:
        forecast: Forecast time series
        
    Returns:
        Formatted DataFrame
    """
    df = pd.DataFrame({
        'Week Starting': forecast.index.strftime('%Y-%m-%d'),
        'Week Number': range(1, len(forecast) + 1),
        'Forecasted Sales': forecast.values
    })
    
    df['Forecasted Sales'] = df['Forecasted Sales'].apply(lambda x: f"${x:,.2f}")
    
    return df


def calculate_trend(series: pd.Series, periods: int = 4) -> str:
    """
    Calculate the trend direction based on recent periods.
    
    Args:
        series: Time series data
        periods: Number of periods to consider
        
    Returns:
        Trend description string
    """
    if len(series) < periods * 2:
        return "Insufficient data for trend analysis"
    
    recent = series.iloc[-periods:].mean()
    previous = series.iloc[-periods*2:-periods].mean()
    
    change_pct = ((recent - previous) / previous) * 100 if previous != 0 else 0
    
    if change_pct > 5:
        return f"Upward trend (+{change_pct:.1f}% vs previous period)"
    elif change_pct < -5:
        return f"Downward trend ({change_pct:.1f}% vs previous period)"
    else:
        return f"Stable trend ({change_pct:+.1f}% vs previous period)"
