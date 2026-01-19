import pandas as pd
import streamlit as st
from pathlib import Path
from typing import Optional, Union
from io import BytesIO


@st.cache_data
def load_superstore_data(filepath: str = "Sample - Superstore.csv") -> Optional[pd.DataFrame]:
    """
    Load the Superstore CSV file.
    
    Args:
        filepath: Path to the Superstore CSV file
        
    Returns:
        DataFrame with parsed Order Date
    """
    path = Path(filepath)
    if not path.exists():
        return None
    
    df = pd.read_csv(filepath, encoding='latin-1')
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='mixed')
    return df


def load_superstore_from_upload(uploaded_file: BytesIO) -> Optional[pd.DataFrame]:
    """
    Load Superstore data from an uploaded file.
    
    Args:
        uploaded_file: Uploaded file object from Streamlit
        
    Returns:
        DataFrame with parsed Order Date
    """
    try:
        try:
            df = pd.read_csv(uploaded_file, encoding='utf-8')
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding='latin-1')
        
        if 'Order Date' not in df.columns or 'Sales' not in df.columns:
            return None
            
        df['Order Date'] = pd.to_datetime(df['Order Date'], format='mixed')
        return df
    except Exception:
        return None


@st.cache_data
def prepare_weekly_sales(df: pd.DataFrame) -> pd.Series:
    """
    Aggregate sales data to weekly totals using W-MON frequency.
    
    Args:
        df: DataFrame with 'Order Date' and 'Sales' columns
        
    Returns:
        Weekly sales time series
    """
    if df is None:
        return None
    
    df = df.set_index('Order Date')
    weekly_sales = df['Sales'].resample('W-MON').sum()
    
    date_range = pd.date_range(
        start=weekly_sales.index.min(),
        end=weekly_sales.index.max(),
        freq='W-MON'
    )
    weekly_sales = weekly_sales.reindex(date_range, fill_value=0)
    weekly_sales.name = 'weekly_sales'
    
    return weekly_sales


def get_data_info(weekly_sales: pd.Series) -> dict:
    """
    Get summary statistics about the weekly sales data.
    
    Args:
        weekly_sales: Weekly sales time series
        
    Returns:
        Dictionary with data info
    """
    if weekly_sales is None:
        return None
    
    return {
        'start_date': weekly_sales.index.min(),
        'end_date': weekly_sales.index.max(),
        'num_weeks': len(weekly_sales),
        'total_sales': weekly_sales.sum(),
        'avg_weekly_sales': weekly_sales.mean(),
        'last_week_sales': weekly_sales.iloc[-1] if len(weekly_sales) > 0 else 0
    }
