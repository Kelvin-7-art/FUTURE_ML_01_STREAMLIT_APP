import streamlit as st
import pandas as pd

from src.data import load_superstore_from_upload, prepare_weekly_sales, get_data_info
from src.models import (
    load_config,
    get_available_models,
    model_supports_confidence_intervals,
    train_model,
    generate_forecast
)
from src.viz import (
    create_forecast_plot,
    format_currency,
    create_forecast_table,
    calculate_trend
)

st.set_page_config(
    page_title="Superstore Forecast Dashboard",
    page_icon="S",
    layout="wide"
)

st.title("Superstore Forecast Dashboard")
st.markdown("""
**Machine Learning Task 1 - Future Interns**

Upload your Superstore dataset, select a forecasting model, and train it to generate sales predictions.
""")

st.divider()

config = load_config()

if 'trained_model' not in st.session_state:
    st.session_state.trained_model = None
if 'model_name' not in st.session_state:
    st.session_state.model_name = None
if 'training_complete' not in st.session_state:
    st.session_state.training_complete = False

with st.sidebar:
    st.header("Data Source")
    
    uploaded_file = st.file_uploader(
        "Upload Superstore CSV",
        type=['csv'],
        help="Upload a CSV file with 'Order Date' and 'Sales' columns"
    )
    
    if uploaded_file is None:
        st.warning("Please upload a dataset to begin")
    else:
        st.success("Dataset uploaded!")
    
    st.divider()

if uploaded_file is None:
    st.info("""
    ### Getting Started
    
    1. **Upload your dataset** using the file uploader in the sidebar
    2. **Select a forecasting model** from the dropdown
    3. **Click Train/Test** to train the model on your data
    4. **View forecasts** and business insights
    
    **Dataset Requirements:**
    - CSV format
    - Must contain 'Order Date' column (date of each order)
    - Must contain 'Sales' column (sales amount)
    """)
    st.stop()

df = load_superstore_from_upload(uploaded_file)
if df is None:
    st.error("""
    ### Invalid File Format
    
    The uploaded file could not be processed.
    
    **Requirements:**
    - CSV format
    - Must contain 'Order Date' column
    - Must contain 'Sales' column
    """)
    st.stop()

st.subheader("Data Preview")
col_preview1, col_preview2 = st.columns([2, 1])

with col_preview1:
    st.markdown("**First 10 rows of uploaded data:**")
    preview_df = df.head(10)[['Order Date', 'Sales']].copy()
    preview_df['Order Date'] = preview_df['Order Date'].dt.strftime('%Y-%m-%d')
    preview_df['Sales'] = preview_df['Sales'].apply(lambda x: f"${x:,.2f}")
    st.dataframe(preview_df, width='stretch', hide_index=True)

with col_preview2:
    st.markdown("**Dataset Statistics:**")
    st.metric("Total Records", f"{len(df):,}")
    st.metric("Date Range", f"{df['Order Date'].min().strftime('%Y-%m-%d')} to {df['Order Date'].max().strftime('%Y-%m-%d')}")
    st.metric("Total Sales", format_currency(df['Sales'].sum()))

weekly_sales = prepare_weekly_sales(df)
data_info = get_data_info(weekly_sales)

if weekly_sales is None or len(weekly_sales) == 0:
    st.error("Failed to process the sales data. Please check the data file format.")
    st.stop()

st.divider()

with st.sidebar:
    st.header("Model Settings")
    
    available_models = get_available_models()
    
    selected_model_key = st.selectbox(
        "Select Forecasting Model",
        options=list(available_models.keys()),
        format_func=lambda x: available_models[x]
    )
    
    horizon = st.slider(
        "Forecast Horizon (weeks)",
        min_value=1,
        max_value=26,
        value=config.get("default_horizon", 13)
    )
    
    show_confidence = False
    if model_supports_confidence_intervals(selected_model_key):
        show_confidence = st.checkbox("Show Confidence Intervals", value=False)
    
    st.divider()
    
    train_button = st.button("Train / Test Model", type="primary", use_container_width=True)
    
    if train_button:
        with st.spinner(f"Training {available_models[selected_model_key]}..."):
            model, error = train_model(
                weekly_sales=weekly_sales,
                model_name=selected_model_key,
                seasonal_periods=config.get("seasonal_periods", 52)
            )
            
            if error:
                st.error(error)
                st.session_state.trained_model = None
                st.session_state.training_complete = False
            else:
                st.session_state.trained_model = model
                st.session_state.model_name = selected_model_key
                st.session_state.training_complete = True
                st.success("Model trained successfully!")
    
    st.divider()
    st.markdown("### Data Summary")
    st.markdown(f"**Period:** {data_info['start_date'].strftime('%Y-%m-%d')} to {data_info['end_date'].strftime('%Y-%m-%d')}")
    st.markdown(f"**Total Weeks:** {data_info['num_weeks']}")
    st.markdown(f"**Avg Weekly Sales:** {format_currency(data_info['avg_weekly_sales'])}")

if not st.session_state.training_complete or st.session_state.trained_model is None:
    st.info("""
    ### Ready to Train
    
    Your data has been loaded and processed into weekly sales.
    
    **Next Steps:**
    1. Select a forecasting model from the sidebar
    2. Adjust the forecast horizon if needed
    3. Click **Train / Test Model** to train and generate forecasts
    """)
    
    st.subheader("Historical Sales Data")
    st.line_chart(weekly_sales)
    st.stop()

forecast, confidence_intervals = generate_forecast(
    model=st.session_state.trained_model,
    model_name=st.session_state.model_name,
    horizon=horizon,
    last_date=weekly_sales.index[-1],
    with_confidence=show_confidence
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Last Week Sales",
        value=format_currency(data_info['last_week_sales'])
    )

with col2:
    st.metric(
        label="Forecast Next Week",
        value=format_currency(forecast.iloc[0]),
        delta=f"{((forecast.iloc[0] - data_info['last_week_sales']) / data_info['last_week_sales'] * 100):+.1f}%" if data_info['last_week_sales'] > 0 else None
    )

with col3:
    st.metric(
        label=f"Total Forecast ({horizon} weeks)",
        value=format_currency(forecast.sum())
    )

st.subheader("Sales History & Forecast")

fig = create_forecast_plot(
    history=weekly_sales,
    forecast=forecast,
    confidence_intervals=confidence_intervals if show_confidence else None,
    title=f"Weekly Sales Forecast - {horizon} Weeks Ahead ({available_models[st.session_state.model_name]})"
)
st.pyplot(fig)

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Forecast Details")
    forecast_df = create_forecast_table(forecast)
    st.dataframe(forecast_df, width='stretch', hide_index=True)

with col_right:
    st.subheader("Download Forecast")
    
    download_df = pd.DataFrame({
        'Week Starting': forecast.index.strftime('%Y-%m-%d'),
        'Forecasted Sales': forecast.values
    })
    
    csv = download_df.to_csv(index=False)
    st.download_button(
        label="Download Forecast CSV",
        data=csv,
        file_name=f"superstore_forecast_{horizon}_weeks.csv",
        mime="text/csv",
        use_container_width=True
    )

st.divider()
st.subheader("Manager Summary")

trend_analysis = calculate_trend(weekly_sales)

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Forecast Interpretation")
    st.markdown(f"""
    This forecast predicts weekly sales for the next **{horizon} weeks** using 
    the **{available_models.get(st.session_state.model_name, "Selected Model")}** model.
    
    **Key Findings:**
    - **Recent Trend:** {trend_analysis}
    - **Next Week Projection:** {format_currency(forecast.iloc[0])}
    - **Total Projected Revenue:** {format_currency(forecast.sum())} over {horizon} weeks
    - **Average Weekly Forecast:** {format_currency(forecast.mean())}
    """)

with col2:
    st.markdown("#### Business Recommendations")
    
    avg_forecast = forecast.mean()
    avg_historical = weekly_sales.iloc[-13:].mean() if len(weekly_sales) >= 13 else weekly_sales.mean()
    change_pct = ((avg_forecast - avg_historical) / avg_historical * 100) if avg_historical > 0 else 0
    
    if change_pct > 10:
        inventory_rec = "**Inventory:** Consider increasing stock levels by 10-15% to meet anticipated demand."
        staffing_rec = "**Staffing:** Plan for additional shifts during peak weeks."
        cashflow_rec = "**Cash Flow:** Expect higher revenues; prepare for increased supplier payments."
    elif change_pct < -10:
        inventory_rec = "**Inventory:** Reduce order quantities to avoid overstock. Consider promotions for slow-moving items."
        staffing_rec = "**Staffing:** Optimize shift scheduling to reduce labor costs."
        cashflow_rec = "**Cash Flow:** Monitor expenses closely; build cash reserves."
    else:
        inventory_rec = "**Inventory:** Maintain current stock levels with regular replenishment."
        staffing_rec = "**Staffing:** Continue current scheduling patterns."
        cashflow_rec = "**Cash Flow:** Stable revenue expected; maintain standard operations."
    
    st.markdown(f"""
    {inventory_rec}
    
    {staffing_rec}
    
    {cashflow_rec}
    """)

st.markdown("#### Seasonality Notes")
st.info(f"""
**52-Week Yearly Seasonality:** Retail sales typically follow annual patterns with peaks during 
holiday seasons (Q4) and fluctuations throughout the year. This model accounts for a 
{config.get('seasonal_periods', 52)}-week seasonal cycle.

**Planning Considerations:**
- Compare forecasts against the same period last year
- Account for major holidays and promotional events
- Monitor external factors (economic conditions, market trends)
- Review and adjust forecasts monthly based on actual performance
""")

st.divider()
st.caption("Superstore Forecast Dashboard | Machine Learning Task 1 | Built with Streamlit")
