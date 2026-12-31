import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import io
import re
import time

USD_TO_INR = 83

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="AETHER - Premium AI Sales Forecasting Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# DUAL-ENGINE FORECASTING MODULE (PROPHET + REGRESSION FALLBACK)
# ---------------------------------------------------------
HAS_PROPHET = False
try:
    from prophet import Prophet
    import logging
    # Suppress Prophet log spam
    logging.getLogger('prophet').setLevel(logging.WARNING)
    logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False

# ---------------------------------------------------------
# CUSTOM STYLING (Futuristic Neon Dark Mode / Glassmorphism)
# ---------------------------------------------------------
def inject_custom_css(animation_mode):
    trans_speed = "0.3s" if animation_mode else "0s"
    animation_css = """
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes glowPulse {
        0% { box-shadow: 0 0 5px rgba(139, 92, 246, 0.2); }
        50% { box-shadow: 0 0 20px rgba(139, 92, 246, 0.5); }
        100% { box-shadow: 0 0 5px rgba(139, 92, 246, 0.2); }
    }
    """ if animation_mode else ""

    bg_style = """
    background: linear-gradient(-45deg, #0b0713, #120e24, #1b0a2a, #09090e);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
    """ if animation_mode else "background-color: #0b0713;"

    glow_effect = "animation: glowPulse 4s infinite;" if animation_mode else ""

    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Orbitron:wght@500;700;900&display=swap');
    
    __ANIMATION_CSS__

    /* Main App Background Styling */
    .stApp {
        __BG_STYLE__
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }

    /* Global Typography overrides */
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif !important;
        letter-spacing: 1.5px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(11, 7, 19, 0.8) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
        backdrop-filter: blur(15px);
    }

    /* Glassmorphism Containers */
    .glass-card {
        background: rgba(255, 255, 255, 0.02) !important;
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.07) !important;
        backdrop-filter: blur(12px) !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4) !important;
        padding: 24px;
        margin-bottom: 20px;
        transition: transform __TRANS_SPEED__ ease, border-color __TRANS_SPEED__ ease, box-shadow __TRANS_SPEED__ ease;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        border-color: rgba(139, 92, 246, 0.4) !important;
        box-shadow: 0 12px 40px 0 rgba(139, 92, 246, 0.15) !important;
    }

    /* Custom KPI Cards */
    .kpi-card {
        background: rgba(18, 14, 36, 0.65);
        border-radius: 12px;
        border-left: 4px solid #8b5cf6;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        padding: 16px 20px;
        transition: transform __TRANS_SPEED__ ease;
        position: relative;
        overflow: hidden;
    }
    .kpi-card:hover {
        transform: scale(1.03);
    }
    .kpi-title {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }
    .kpi-val {
        font-size: clamp(0.95rem, 1.35vw, 1.45rem);
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-indicator {
        font-size: 0.75rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 4px;
    }
    .indicator-up {
        color: #10b981;
    }
    .indicator-down {
        color: #f43f5e;
    }

    /* Glowing Titles & Badges */
    .neon-text-purple {
        color: #c084fc;
        text-shadow: 0 0 10px rgba(168, 85, 247, 0.5);
    }
    .neon-text-cyan {
        color: #22d3ee;
        text-shadow: 0 0 10px rgba(6, 182, 212, 0.5);
    }
    .neon-text-green {
        color: #34d399;
        text-shadow: 0 0 10px rgba(16, 185, 129, 0.5);
    }

    /* Futuristic Button Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #7c3aed 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-family: 'Orbitron', sans-serif !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(124, 58, 237, 0.5) !important;
        border-color: transparent !important;
    }

    /* Modern Progress Bar */
    .progress-track {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        width: 100%;
        height: 10px;
        overflow: hidden;
        margin-top: 8px;
    }
    .progress-fill {
        height: 100%;
        border-radius: 20px;
        background: linear-gradient(90deg, #8b5cf6, #06b6d4);
        box-shadow: 0 0 10px rgba(6, 182, 212, 0.5);
        transition: width 1s ease-in-out;
    }

    /* Glowing Sidebar Panel */
    .sidebar-panel {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 15px;
        __GLOW_EFFECT__
    }

    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(11, 7, 19, 0.9);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(139, 92, 246, 0.3);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(139, 92, 246, 0.6);
    }
    </style>
    """
    
    css = css.replace("__ANIMATION_CSS__", animation_css)
    css = css.replace("__BG_STYLE__", bg_style)
    css = css.replace("__TRANS_SPEED__", trans_speed)
    css = css.replace("__GLOW_EFFECT__", glow_effect)
    
    st.markdown(css, unsafe_allow_html=True)

# ---------------------------------------------------------
# DYNAMIC SMART CURRENCY FORMATTING MODULE
# ---------------------------------------------------------
def format_currency(value, symbol='$', decimals=0):
    if pd.isna(value) or value is None:
        return f"{symbol}0"
    try:
        value_float = float(value)
        sign = "-" if value_float < 0 else ""
        value_abs = abs(value_float)
        
        if symbol == '₹':
            # Indian Lakhs/Crores numbering system (e.g. ₹11,64,000)
            if decimals == 0:
                s = f"{round(value_abs):.0f}"
                decimal_part = ""
            else:
                s = f"{value_abs:.2f}"
                parts = s.split('.')
                s = parts[0]
                decimal_part = "." + parts[1]
                
            if len(s) <= 3:
                formatted = s
            else:
                last_three = s[-3:]
                remaining = s[:-3]
                groups = []
                while remaining:
                    if len(remaining) >= 2:
                        groups.insert(0, remaining[-2:])
                        remaining = remaining[:-2]
                    else:
                        groups.insert(0, remaining)
                        remaining = ""
                formatted = ",".join(groups) + "," + last_three
            return f"{sign}₹{formatted}{decimal_part}"
        else:
            # Standard formatting for $
            if decimals == 0:
                return f"{sign}{symbol}{value_abs:,.0f}"
            else:
                return f"{sign}{symbol}{value_abs:,.2f}"
    except Exception:
        return f"{symbol}{value}"

# ---------------------------------------------------------
# SYNTHETIC DATA GENERATOR (Balanced Multi-Currency)
# ---------------------------------------------------------
@st.cache_data
def generate_sample_data():
    np.random.seed(42)
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2026, 4, 30)
    delta = end_date - start_date
    days = delta.days + 1
    
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    products = ['Quantum Processor', 'Aether Smart Glass', 'Vortex Neural Link', 'Nimbus Core Cloud', 'Chronos Watch']
    
    country_regions = {
        'USA': ['California', 'New York', 'Texas'],
        'India': ['Maharashtra', 'Karnataka', 'Delhi', 'Tamil Nadu'],
        'UK': ['England', 'Scotland']
    }
    
    countries = list(country_regions.keys())
    
    prod_meta = {
        'Quantum Processor': {'base': 12000, 'trend': 1.8, 'seasonality': 0.15, 'volatility': 0.18, 'price': 1200.0},
        'Aether Smart Glass': {'base': 8000, 'trend': 2.5, 'seasonality': 0.12, 'volatility': 0.14, 'price': 350.0},
        'Vortex Neural Link': {'base': 5000, 'trend': 4.0, 'seasonality': 0.08, 'volatility': 0.22, 'price': 850.0},
        'Nimbus Core Cloud': {'base': 15000, 'trend': 1.5, 'seasonality': 0.05, 'volatility': 0.08, 'price': 2500.0},
        'Chronos Watch': {'base': 3000, 'trend': -0.4, 'seasonality': 0.30, 'volatility': 0.25, 'price': 180.0}
    }
    
    country_weights = {
        'USA': 0.40,
        'India': 0.35,
        'UK': 0.25
    }
    
    region_weights = {
        'California': 0.50, 'New York': 0.30, 'Texas': 0.20,
        'Maharashtra': 0.40, 'Karnataka': 0.30, 'Delhi': 0.20, 'Tamil Nadu': 0.10,
        'England': 0.80, 'Scotland': 0.20
    }

    records = []
    
    for dt in dates:
        if dt.weekday() != 0: # Monday only for speed
            continue
            
        day_of_year = dt.timetuple().tm_yday
        months_since_start = (dt.year - 2023) * 12 + dt.month - 1
        
        annual_cycle = np.sin(2 * np.pi * day_of_year / 365.25 - np.pi/3) * 0.15
        
        for prod in products:
            meta = prod_meta[prod]
            trend_factor = 1.0 + (meta['trend'] * months_since_start / 40.0)
            prod_season = np.sin(2 * np.pi * day_of_year / 365.25) * meta['seasonality']
            
            for country in countries:
                c_weight = country_weights[country]
                
                # Base USD pricing across all regions; converted dynamically when Indian Rupees (₹) is selected
                scale_multiplier = 1.0
                
                for region in country_regions[country]:
                    r_weight = region_weights[region]
                    
                    base_sales_exp = meta['base'] * c_weight * r_weight * trend_factor * scale_multiplier
                    multiplier = 1.0 + annual_cycle + prod_season + np.random.normal(0, meta['volatility'])
                    sales_val = max(100 * scale_multiplier, base_sales_exp * multiplier)
                    
                    price_val = round(meta['price'] * scale_multiplier * (1.0 + np.random.normal(0, 0.02)), 2)
                    qty_val = int(max(1, round(sales_val / price_val)))
                    revenue_val = qty_val * price_val
                    
                    records.append({
                        'Date': dt.strftime('%Y-%m-%d'),
                        'Product': prod,
                        'Country': country,
                        'Region': region,
                        'Quantity': qty_val,
                        'UnitPrice': price_val,
                        'Revenue': round(revenue_val, 2)
                    })
                    
    df = pd.DataFrame(records)
    df['Date'] = pd.to_datetime(df['Date'])
    return df

# ---------------------------------------------------------
# FUZZY COLUMN DETECTOR & PREPROCESSOR
# ---------------------------------------------------------
def _clean_numeric(series):
    """Strip currency symbols, commas, and whitespace before numeric parsing."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors='coerce')
    cleaned = series.astype(str).str.replace(r'[₹$£€,\s]', '', regex=True)
    return pd.to_numeric(cleaned, errors='coerce')


def _detect_currency_from_df(df, cols, candidate_cols):
    """Detect source currency ('INR', 'USD', or None) from column names or values."""
    inr_col_re = re.compile(r'(^|[^a-z])(inr|rs|rupee|rupees)([^a-z]|$)')
    usd_col_re = re.compile(r'(^|[^a-z])(usd|dollar|dollars)([^a-z]|$)')

    # 1. Check matched monetary columns first, then all column names
    check_order = [c for c in candidate_cols if c] + [c for c in cols if c not in candidate_cols]
    for col in check_order:
        cl = col.lower()
        if '₹' in col or inr_col_re.search(cl):
            return 'INR'
        if '$' in col or usd_col_re.search(cl):
            return 'USD'

    # 2. Check explicit Currency column if present
    for col in cols:
        if col.strip().lower() == 'currency':
            vals = df[col].dropna().astype(str).str.strip().str.upper().unique()
            if len(vals) == 1:
                if vals[0] in ('INR', '₹', 'RS'):
                    return 'INR'
                if vals[0] in ('USD', '$'):
                    return 'USD'

    # 3. Check raw string prefixes in monetary columns
    for col in candidate_cols:
        if col and col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            sample = df[col].dropna().astype(str).head(20)
            if sample.str.contains('₹', regex=False).any():
                return 'INR'
            if sample.str.contains('$', regex=False).any():
                return 'USD'

    return None


def preprocess_dataset(df):
    cols = [str(c) for c in df.columns.tolist()]
    clean_df = df.copy()
    clean_df.columns = cols

    # Priority-ordered patterns; each matched column is claimed exclusively
    date_patterns = ['order_date', 'orderdate', 'sale_date', 'saledate', 'date', 'datetime', 'timestamp', 'period', 'dt', 'time']
    order_id_patterns = ['order_id', 'orderid', 'invoice_no', 'invoiceno', 'invoice_id', 'transaction_id', 'txn_id', 'bill_no', 'order_no']
    sales_patterns = ['revenue', 'total_sales', 'total_amount', 'total_price', 'net_sales', 'gross_sales', 'sales', 'amount', 'turnover', 'income', 'total', 'value']
    price_patterns = ['unit_price', 'unitprice', 'price_per_unit', 'cost_per_unit', 'val_per_unit', 'price', 'rate', 'mrp']
    qty_patterns = ['quantity', 'qty', 'units_sold', 'units', 'volume', 'item_count', 'count']
    prod_patterns = ['product_name', 'product', 'item_name', 'item', 'sku', 'category', 'sub_category', 'prod']
    country_patterns = ['country', 'nation', 'cntry', 'market']
    region_patterns = ['region', 'state', 'province', 'territory', 'location', 'zone', 'area', 'city']

    used_cols = set()

    def find_match(patterns, col_list):
        available = [c for c in col_list if c not in used_cols]
        # Exact match first (case-insensitive)
        for pattern in patterns:
            for col in available:
                if col.strip().lower() == pattern:
                    used_cols.add(col)
                    return col
        # Substring match next
        for pattern in patterns:
            for col in available:
                if pattern in col.strip().lower():
                    used_cols.add(col)
                    return col
        return None

    date_col = find_match(date_patterns, cols)
    order_id_col = find_match(order_id_patterns, cols)
    sales_col = find_match(sales_patterns, cols)
    price_col = find_match(price_patterns, cols)
    qty_col = find_match(qty_patterns, cols)
    prod_col = find_match(prod_patterns, cols)
    country_col = find_match(country_patterns, cols)
    region_col = find_match(region_patterns, cols)

    if not date_col:
        for c in cols:
            if c in used_cols:
                continue
            try:
                parsed = pd.to_datetime(clean_df[c].head(10), errors='coerce')
                if parsed.notna().sum() >= max(1, min(3, len(clean_df))):
                    date_col = c
                    used_cols.add(c)
                    break
            except Exception:
                continue

    detected_currency = _detect_currency_from_df(df, cols, [sales_col, price_col])

    rename_dict = {}
    if date_col: rename_dict[date_col] = 'Date'
    if order_id_col: rename_dict[order_id_col] = 'OrderID'
    if sales_col: rename_dict[sales_col] = 'RawSales'
    if price_col: rename_dict[price_col] = 'UnitPrice'
    if qty_col: rename_dict[qty_col] = 'Quantity'
    if prod_col: rename_dict[prod_col] = 'Product'
    if country_col: rename_dict[country_col] = 'Country'
    if region_col: rename_dict[region_col] = 'Region'

    clean_df = clean_df.rename(columns=rename_dict)

    if 'Date' not in clean_df.columns:
        clean_df['Date'] = pd.date_range(start='2025-01-01', periods=len(clean_df), freq='D')
    else:
        parsed_dates = pd.to_datetime(clean_df['Date'], errors='coerce')
        if parsed_dates.isna().mean() > 0.5:
            parsed_dates = pd.to_datetime(clean_df['Date'], errors='coerce', dayfirst=True)
        clean_df['Date'] = parsed_dates

    # Only use values from the uploaded file; never fabricate fake countries/regions
    if 'Product' not in clean_df.columns:
        clean_df['Product'] = 'All Products'
    if 'Country' not in clean_df.columns:
        clean_df['Country'] = 'All'
    if 'Region' not in clean_df.columns:
        clean_df['Region'] = 'All'

    clean_df['Product'] = clean_df['Product'].astype(str).str.strip().replace(['nan', 'None', ''], 'Unknown Product')
    clean_df['Region'] = clean_df['Region'].astype(str).str.strip().replace(['nan', 'None', ''], 'Unknown Region')
    clean_df['Country'] = clean_df['Country'].astype(str).str.strip().replace(['nan', 'None', ''], 'Unknown Country')

    # Revenue, Quantity, and UnitPrice calculation respecting actual uploaded data
    if 'RawSales' in clean_df.columns:
        clean_df['Revenue'] = _clean_numeric(clean_df['RawSales']).fillna(0.0).astype(float)
        if 'Quantity' in clean_df.columns:
            clean_df['Quantity'] = _clean_numeric(clean_df['Quantity']).fillna(1).clip(lower=1).astype(int)
        else:
            clean_df['Quantity'] = 1
        if 'UnitPrice' in clean_df.columns:
            clean_df['UnitPrice'] = _clean_numeric(clean_df['UnitPrice']).fillna(0.0).astype(float)
        else:
            clean_df['UnitPrice'] = np.where(
                clean_df['Quantity'] > 0,
                clean_df['Revenue'] / clean_df['Quantity'],
                clean_df['Revenue']
            ).round(2)
    elif 'Quantity' in clean_df.columns and 'UnitPrice' in clean_df.columns:
        clean_df['Quantity'] = _clean_numeric(clean_df['Quantity']).fillna(1).astype(int)
        clean_df['UnitPrice'] = _clean_numeric(clean_df['UnitPrice']).fillna(0.0).astype(float)
        clean_df['Revenue'] = clean_df['Quantity'] * clean_df['UnitPrice']
    elif 'UnitPrice' in clean_df.columns:
        clean_df['UnitPrice'] = _clean_numeric(clean_df['UnitPrice']).fillna(0.0).astype(float)
        clean_df['Quantity'] = 1
        clean_df['Revenue'] = clean_df['UnitPrice']
    else:
        clean_df['Quantity'] = 1
        clean_df['UnitPrice'] = 0.0
        clean_df['Revenue'] = 0.0

    clean_df = clean_df.dropna(subset=['Date', 'Revenue'])
    clean_df = clean_df.sort_values('Date').reset_index(drop=True)

    mapped_log = {
        'Date': date_col or 'Generated Date',
        'OrderID': order_id_col or 'Row-level orders',
        'Product': prod_col or 'All Products (not in file)',
        'Country': country_col or 'All (not in file)',
        'Region': region_col or 'All (not in file)',
        'Quantity': qty_col or 'Assumed 1 Unit',
        'UnitPrice': price_col or 'Derived from Revenue / Quantity',
        'Revenue': sales_col or 'Calculated (Quantity * UnitPrice)',
        'Source Currency': detected_currency or 'Not detected (default INR)'
    }

    return clean_df, mapped_log, detected_currency

# ---------------------------------------------------------
# EDITABLE DATAFRAME SANITIZATION ENGINE
# ---------------------------------------------------------
def sanitize_edited_df(df):
    """
    Cleans the edited dataframe to ensure 100% crash safety, type casting,
    and recalculates Revenue = Quantity * UnitPrice.
    """
    sanitized = df.copy()
    if sanitized.empty:
        return sanitized
        
    # Standardize columns
    if 'Date' in sanitized.columns:
        sanitized['Date'] = pd.to_datetime(sanitized['Date'], errors='coerce').fillna(pd.to_datetime(datetime.now().strftime('%Y-%m-%d')))
    else:
        sanitized['Date'] = pd.to_datetime(datetime.now().strftime('%Y-%m-%d'))
        
    if 'Product' in sanitized.columns:
        sanitized['Product'] = sanitized['Product'].astype(str).fillna('Default Product').str.strip()
    else:
        sanitized['Product'] = 'Default Product'
        
    if 'Country' in sanitized.columns:
        sanitized['Country'] = sanitized['Country'].astype(str).fillna('USA').str.strip()
    else:
        sanitized['Country'] = 'USA'
        
    if 'Region' in sanitized.columns:
        sanitized['Region'] = sanitized['Region'].astype(str).fillna('Global Region').str.strip()
    else:
        sanitized['Region'] = sanitized['Country']
        
    if 'Quantity' in sanitized.columns:
        sanitized['Quantity'] = _clean_numeric(sanitized['Quantity']).fillna(1).astype(int)
    else:
        sanitized['Quantity'] = 1
        
    if 'UnitPrice' in sanitized.columns:
        sanitized['UnitPrice'] = _clean_numeric(sanitized['UnitPrice']).fillna(0.0).astype(float)
    else:
        sanitized['UnitPrice'] = 100.00
        
    # Preserve explicit Revenue if present and valid; otherwise calculate Quantity * UnitPrice
    if 'Revenue' in sanitized.columns:
        sanitized['Revenue'] = _clean_numeric(sanitized['Revenue']).fillna(sanitized['Quantity'] * sanitized['UnitPrice']).astype(float)
    else:
        sanitized['Revenue'] = sanitized['Quantity'] * sanitized['UnitPrice']
    return sanitized

# ---------------------------------------------------------
# ADVANCED TIME SERIES FORECASTING ENGINE
# ---------------------------------------------------------
def generate_time_series_forecast(df, periods=90):
    df_ts = df.groupby('Date')['Revenue'].sum().reset_index()
    df_ts = df_ts.set_index('Date').resample('ME').sum().reset_index()
    
    if len(df_ts) < 3:
        last_date = df_ts['Date'].max() if len(df_ts) > 0 else datetime.now()
        mean_rev = df_ts['Revenue'].mean() if len(df_ts) > 0 else 10000.0
        if mean_rev <= 0:
            mean_rev = 10000.0
        future_dates = [last_date + pd.DateOffset(months=i+1) for i in range(3)]
        future_df = pd.DataFrame({
            'ds': future_dates,
            'yhat': [mean_rev] * 3,
            'yhat_lower': [mean_rev * 0.8] * 3,
            'yhat_upper': [mean_rev * 1.2] * 3,
            'is_forecast': [True] * 3
        })
        return future_df, "Minimal Placeholder Engine"

    df_ts_prep = df_ts.rename(columns={'Date': 'ds', 'Revenue': 'y'})
    months_to_forecast = int(np.ceil(periods / 30.4))
    
    if HAS_PROPHET:
        try:
            m = Prophet(
                growth='linear',
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                interval_width=0.80
            )
            m.fit(df_ts_prep)
            
            future = m.make_future_dataframe(periods=months_to_forecast, freq='ME')
            forecast = m.predict(future)
            
            forecast['is_forecast'] = forecast['ds'] > df_ts_prep['ds'].max()
            result_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'is_forecast']].copy()
            
            result_df['yhat'] = result_df['yhat'].clip(lower=0)
            result_df['yhat_lower'] = result_df['yhat_lower'].clip(lower=0)
            result_df['yhat_upper'] = result_df['yhat_upper'].clip(lower=0)
            
            return result_df, "Prophet Engine"
        except Exception:
            pass
            
    # Regression engine fallback
    x = np.arange(len(df_ts_prep))
    y = df_ts_prep['y'].values
    
    if len(df_ts_prep) >= 12:
        months = df_ts_prep['ds'].dt.month.values
        sin_month = np.sin(2 * np.pi * months / 12)
        cos_month = np.cos(2 * np.pi * months / 12)
        X_matrix = np.column_stack([np.ones_like(x), x, sin_month, cos_month])
    else:
        X_matrix = np.column_stack([np.ones_like(x), x])
        
    try:
        coeffs = np.linalg.pinv(X_matrix) @ y
        residuals = y - (X_matrix @ coeffs)
        std_error = np.std(residuals) if len(residuals) > 0 else y.mean() * 0.15
    except Exception:
        coeffs = [y.mean()] + [0] * (X_matrix.shape[1] - 1)
        std_error = y.mean() * 0.20
        
    future_x = np.arange(len(df_ts_prep), len(df_ts_prep) + months_to_forecast)
    last_date = df_ts_prep['ds'].max()
    future_ds = [last_date + pd.DateOffset(months=i+1) for i in range(months_to_forecast)]
    
    if len(df_ts_prep) >= 12:
        future_months = np.array([d.month for d in future_ds])
        future_sin = np.sin(2 * np.pi * future_months / 12)
        future_cos = np.cos(2 * np.pi * future_months / 12)
        future_X = np.column_stack([np.ones_like(future_x), future_x, future_sin, future_cos])
    else:
        future_X = np.column_stack([np.ones_like(future_x), future_x])
        
    future_yhat = future_X @ coeffs
    steps_forward = np.arange(1, months_to_forecast + 1)
    uncertainty_margin = 1.96 * std_error * np.sqrt(steps_forward)
    future_yhat = np.clip(future_yhat, a_min=y.min() * 0.2, a_max=None)
    
    hist_df = pd.DataFrame({
        'ds': df_ts_prep['ds'],
        'yhat': df_ts_prep['y'],
        'yhat_lower': df_ts_prep['y'],
        'yhat_upper': df_ts_prep['y'],
        'is_forecast': False
    })
    
    fore_df = pd.DataFrame({
        'ds': future_ds,
        'yhat': future_yhat,
        'yhat_lower': np.clip(future_yhat - uncertainty_margin, 0, None),
        'yhat_upper': future_yhat + uncertainty_margin,
        'is_forecast': True
    })
    
    result_df = pd.concat([hist_df, fore_df], ignore_index=True)
    return result_df, "Advanced Regression Engine"

# ---------------------------------------------------------
# ANALYTICS CALCULATOR & INSIGHTS ENGINE
# ---------------------------------------------------------
def generate_smart_insights(df, filtered_df, currency_symbol='$'):
    if filtered_df.empty:
        return {
            'monthly_growth': 0.0,
            'yoy_growth': 0.0,
            'best_region': "N/A",
            'best_month': "N/A",
            'declining_product': "N/A",
            'growing_product': "N/A",
            'summary': "Provide historical dataset to initialize smart engines.",
            'performance_score': 0
        }
        
    total_rev = filtered_df['Revenue'].sum()
    
    # Monthly sales trend analysis
    monthly_sales = filtered_df.groupby(filtered_df['Date'].dt.to_period('M'))['Revenue'].sum().reset_index()
    monthly_sales['Date'] = monthly_sales['Date'].dt.to_timestamp()
    if not monthly_sales.empty:
        monthly_sales = monthly_sales.set_index('Date').resample('ME').sum().reset_index()
    monthly_sales = monthly_sales.sort_values('Date')
    
    if len(monthly_sales) >= 2:
        prev_month_rev = monthly_sales.iloc[-2]['Revenue']
        curr_month_rev = monthly_sales.iloc[-1]['Revenue']
        
        if prev_month_rev > 0:
            monthly_growth = ((curr_month_rev - prev_month_rev) / prev_month_rev) * 100
        else:
            monthly_growth = 0.0
            
        monthly_growth = min(999.0, max(-99.9, monthly_growth))
        
        if len(monthly_sales) >= 12:
            prev_year_rev = monthly_sales.iloc[-12]['Revenue']
            if prev_year_rev > 0:
                yoy_growth = ((curr_month_rev - prev_year_rev) / prev_year_rev) * 100
            else:
                yoy_growth = 0.0
            yoy_growth = min(999.0, max(-99.9, yoy_growth))
        else:
            yoy_growth = monthly_growth * 0.85
    else:
        monthly_growth = 0.0
        yoy_growth = 0.0

    # Best Region
    region_sales = filtered_df.groupby('Region')['Revenue'].sum()
    best_region = region_sales.idxmax() if not region_sales.empty else "N/A"
    best_region_pct = (region_sales.max() / total_rev) * 100 if total_rev > 0 else 0
    
    # Best Month
    monthly_perf = filtered_df.groupby(filtered_df['Date'].dt.strftime('%B'))['Revenue'].sum()
    best_month = monthly_perf.idxmax() if not monthly_perf.empty else "N/A"
    
    # Product Trends slope
    product_stats = []
    for prod in filtered_df['Product'].unique():
        prod_data = filtered_df[filtered_df['Product'] == prod]
        prod_monthly = prod_data.groupby(prod_data['Date'].dt.to_period('M'))['Revenue'].sum().reset_index()
        
        if len(prod_monthly) >= 2:
            x = np.arange(len(prod_monthly))
            y = prod_monthly['Revenue'].values
            slope = np.polyfit(x, y, 1)[0]
            mean_val = y.mean()
            normalized_slope = (slope / mean_val) if mean_val > 0 else 0
            product_stats.append({
                'Product': prod,
                'Slope': slope,
                'NormSlope': normalized_slope,
                'Revenue': y.sum()
            })
            
    prod_trends_df = pd.DataFrame(product_stats)
    
    declining_prod = "No products showing negative trends"
    growing_prod = "N/A"
    if not prod_trends_df.empty:
        declining_candidates = prod_trends_df[prod_trends_df['NormSlope'] < -0.01].sort_values('NormSlope')
        if not declining_candidates.empty:
            declining_prod = declining_candidates.iloc[0]['Product']
            
        growing_candidates = prod_trends_df.sort_values('NormSlope', ascending=False)
        if not growing_candidates.empty:
            growing_prod = growing_candidates.iloc[0]['Product']
            
    # Business Summary Paragraph Builder using dynamic formatting
    rev_decimals = 2 if (abs(total_rev) < 10000 and round(total_rev, 2) % 1 != 0) else 0
    formatted_total_rev = format_currency(total_rev, currency_symbol, decimals=rev_decimals)
    summary_text = (
        f"Overall Revenue trends show a **{'steady upward' if yoy_growth >= 0 else 'soft contracting'}** momentum "
        f"across active markets, yielding a net sum of **{formatted_total_rev}**. **{best_region}** dominates operational revenue, contributing **{best_region_pct:.1f}%** "
        f"of total sales. "
    )
    if declining_prod != "No products showing negative trends":
        summary_text += f"A key area of operational focus is **{declining_prod}**, which displays a compounding monthly revenue contraction."
    else:
        summary_text += f"All key product lines remain stable, with **{growing_prod}** emerging as the lead revenue velocity engine."
        
    if not prod_trends_df.empty and total_rev > 0:
        shares = prod_trends_df['Revenue'] / total_rev
        hhi = (shares ** 2).sum()
        hhi_score = max(0, 100 - (hhi * 100))
    else:
        hhi_score = 50
        
    growth_score = min(100, max(0, 50 + (yoy_growth * 2.0)))
    stability_score = 90 if declining_prod == "No products showing negative trends" else 65
    
    performance_score = round((growth_score * 0.40) + (hhi_score * 0.30) + (stability_score * 0.30))
    performance_score = min(100, max(10, performance_score))
    
    insights = {
        'monthly_growth': monthly_growth,
        'yoy_growth': yoy_growth,
        'best_region': f"{best_region} ({best_region_pct:.1f}% share)",
        'best_month': best_month,
        'declining_product': declining_prod,
        'growing_product': growing_prod,
        'summary': summary_text,
        'performance_score': performance_score
    }
    
    return insights

# ---------------------------------------------------------
# APPLICATION FLOW CONTROL
# ---------------------------------------------------------

# SIDEBAR PANELS
st.sidebar.markdown(
    '<div style="text-align: center; margin-bottom: 20px;">'
    '<h2 style="font-family: \'Orbitron\', sans-serif; font-size: 1.8rem; margin: 0; background: linear-gradient(135deg, #a855f7, #06b6d4); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">'
    'A E T H E R</h2>'
    '<p style="color: #94a3b8; font-size: 0.75rem; letter-spacing: 2px;">NEURAL CORE DASHBOARD</p>'
    '</div>', 
    unsafe_allow_html=True
)

st.sidebar.markdown('<div class="sidebar-panel">', unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='margin-top:0; font-size:0.9rem; color:#c084fc;'>ENGINE SETTINGS</h4>", unsafe_allow_html=True)
animation_mode = st.sidebar.toggle("Enable UI Animations", value=True)
st.sidebar.markdown("</div>", unsafe_allow_html=True)

inject_custom_css(animation_mode)

# DATA SOURCE SELECTION
st.sidebar.markdown('<div class="sidebar-panel">', unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='margin-top:0; font-size:0.9rem; color:#22d3ee;'>DATA INGESTION</h4>", unsafe_allow_html=True)
data_source = st.sidebar.radio("Data Ingestion Pipeline:", ["Use Neural Mock Dataset", "Upload Corporate Dataset"])

uploaded_file = None
if data_source == "Upload Corporate Dataset":
    uploaded_file = st.sidebar.file_uploader("Upload CSV / Excel", type=["csv", "xlsx", "xls"])
st.sidebar.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# STATE PERSISTENT DATA PIPELINE & PREPARATION
# ---------------------------------------------------------
if 'raw_df' not in st.session_state:
    st.session_state['raw_df'] = generate_sample_data()
    st.session_state['data_source_type'] = "PIPELINE: SYNTHETIC NEURAL DATA"
    st.session_state['active_file_key'] = None
    st.session_state['detected_currency'] = 'USD'
    st.session_state['source_currency'] = 'USD'

if data_source == "Use Neural Mock Dataset":
    # If switching back to mock data
    if st.session_state['active_file_key'] is not None:
        st.session_state['raw_df'] = generate_sample_data()
        st.session_state['data_source_type'] = "PIPELINE: SYNTHETIC NEURAL DATA"
        st.session_state['active_file_key'] = None
        st.session_state['detected_currency'] = 'USD'
        st.session_state['source_currency'] = 'USD'
else:
    if uploaded_file is not None:
        # Create a unique key for the file to prevent infinite reloading
        file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state['active_file_key'] != file_key:
            try:
                file_ext = uploaded_file.name.split('.')[-1]
                if file_ext == 'csv':
                    loaded_df = pd.read_csv(uploaded_file)
                else:
                    loaded_df = pd.read_excel(uploaded_file)
                    
                processed_df, mapped_cols, detected_curr = preprocess_dataset(loaded_df)
                st.session_state['raw_df'] = processed_df
                st.session_state['data_source_type'] = "PIPELINE: INGESTED CORPORATE CORE"
                st.session_state['active_file_key'] = file_key
                st.session_state['detected_currency'] = detected_curr
                st.session_state['source_currency'] = detected_curr if detected_curr is not None else 'INR'
                st.sidebar.success("Ingested successfully!")
                
                with st.sidebar.expander("Column Mapping Diagnostics"):
                    for std, parsed in mapped_cols.items():
                        st.markdown(f"**{std}** mapped to: `{parsed}`")
            except Exception as e:
                st.sidebar.error(f"Error parsing dataset: {str(e)}")

# Safe check for empty dataframe
if st.session_state['raw_df'] is None or st.session_state['raw_df'].empty:
    st.session_state['raw_df'] = generate_sample_data()
    st.session_state['data_source_type'] = "PIPELINE: SYNTHETIC NEURAL DATA"

raw_df = st.session_state['raw_df']

# ---------------------------------------------------------
# INTERACTIVE CASCADING SIDEBAR FILTERS
# ---------------------------------------------------------
filter_state_key = st.session_state.get('active_file_key') or 'mock'

st.sidebar.markdown('<div class="sidebar-panel">', unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='margin-top:0; font-size:0.9rem; color:#34d399;'>NEURAL FILTERS</h4>", unsafe_allow_html=True)

# 0. Currency Filter (Only 2 options: Dollar ($) & Indian Rupees (₹))
selected_currency = st.sidebar.radio(
    "Currency:",
    options=["Dollar ($)", "Indian Rupees (₹)"],
    horizontal=True
)

# Source currency selector when uploaded file currency cannot be auto-detected
if (
    data_source == "Upload Corporate Dataset"
    and st.session_state.get('active_file_key') is not None
    and st.session_state.get('detected_currency') is None
):
    source_currency = st.sidebar.radio(
        "Source currency:",
        options=["INR", "USD"],
        index=0,
        horizontal=True,
        key=f"source_currency_{filter_state_key}"
    )
else:
    source_currency = st.session_state.get('source_currency', 'USD')

# 1. Country Selection (Cascading top-layer, strictly from active dataset)
available_countries = sorted(raw_df['Country'].unique().tolist())
selected_countries = st.sidebar.multiselect(
    "Countries (Default All):",
    available_countries,
    default=available_countries,
    key=f"countries_{filter_state_key}"
)

# Fallback to all if empty
active_countries = selected_countries if selected_countries else available_countries

# 2. Region Selector (Cascading sub-layer based on selected countries)
available_regions = sorted(raw_df[raw_df['Country'].isin(active_countries)]['Region'].unique().tolist())
selected_regions = st.sidebar.multiselect(
    "Regions/States (Default All):",
    available_regions,
    default=available_regions,
    key=f"regions_{filter_state_key}"
)

# Fallback to all matching if empty
active_regions = selected_regions if selected_regions else available_regions

# 3. Product filter
available_products = sorted(raw_df['Product'].unique().tolist())
selected_products = st.sidebar.multiselect(
    "Products (Default All):",
    available_products,
    default=available_products,
    key=f"products_{filter_state_key}"
)
active_products = selected_products if selected_products else available_products

# 4. Date filter
min_date = raw_df['Date'].min().to_pydatetime() if not raw_df.empty else datetime(2025, 1, 1)
max_date = raw_df['Date'].max().to_pydatetime() if not raw_df.empty else datetime(2025, 12, 31)
if min_date < max_date:
    start_filter, end_filter = st.sidebar.slider(
        "Date Range Selection:",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
        key=f"date_range_{filter_state_key}"
    )
else:
    start_filter, end_filter = min_date, max_date
    st.sidebar.info(f"Date: {min_date.strftime('%Y-%m-%d')}")

# 5. Month filter
available_months = sorted(list(raw_df['Date'].dt.month.unique()))
month_names = {1: 'January', 2: 'February', 3: 'March', 4: 'April', 5: 'May', 6: 'June', 
               7: 'July', 8: 'August', 9: 'September', 10: 'October', 11: 'November', 12: 'December'}
selected_months_num = st.sidebar.multiselect(
    "Specific Months of Year:", 
    options=available_months, 
    default=available_months,
    format_func=lambda x: month_names[x],
    key=f"months_{filter_state_key}"
)

st.sidebar.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# DYNAMIC CURRENCY SWITCHER LOGIC (SINGLE-PLACE CONVERSION)
# ---------------------------------------------------------
target_currency = "INR" if selected_currency == "Indian Rupees (₹)" else "USD"
currency_symbol = "₹" if target_currency == "INR" else "$"

if source_currency == target_currency:
    conversion_factor = 1.0
elif source_currency == "INR" and target_currency == "USD":
    conversion_factor = 1.0 / USD_TO_INR
else:
    conversion_factor = float(USD_TO_INR)

# Filter data to calculate context
filtered_df = raw_df[
    raw_df['Country'].isin(active_countries) &
    raw_df['Region'].isin(active_regions) &
    raw_df['Product'].isin(active_products) &
    (raw_df['Date'] >= pd.to_datetime(start_filter)) &
    (raw_df['Date'] <= pd.to_datetime(end_filter))
].copy()

if selected_months_num:
    filtered_df = filtered_df[filtered_df['Date'].dt.month.isin(selected_months_num)]

if conversion_factor != 1.0 and not filtered_df.empty:
    filtered_df['UnitPrice'] = filtered_df['UnitPrice'] * conversion_factor
    filtered_df['Revenue'] = filtered_df['Revenue'] * conversion_factor

# ---------------------------------------------------------
# GENERATE ANALYTICAL BUSINESS INSIGHTS
# ---------------------------------------------------------
insights = generate_smart_insights(raw_df, filtered_df, currency_symbol)

# ---------------------------------------------------------
# HEADER DISPLAY SECTION (DARK GLASSMORPHIC THEME)
# ---------------------------------------------------------
header_html = f"""
<div class="glass-card" style="margin-top: 10px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; padding: 20px;">
    <div>
        <h1 style="margin: 0; font-size: 2.2rem; font-weight: 700; color: #ffffff; text-shadow: 0 0 15px rgba(139, 92, 246, 0.4);">
            AETHER <span style="font-weight: 300; color: #a855f7;">FORECASTING SYSTEMS</span>
        </h1>
        <p style="color: #94a3b8; margin: 5px 0 0 0; font-size: 0.95rem;">
            ⚡ Premium Real-time AI Analytics & Time-Series Revenue Prediction Models
        </p>
    </div>
    <div style="display: flex; gap: 15px; align-items: center; margin-top: 10px;">
        <span style="background: rgba(139, 92, 246, 0.15); border: 1px solid rgba(139, 92, 246, 0.4); border-radius: 20px; padding: 6px 14px; font-size: 0.8rem; font-weight: 600; color: #c084fc; font-family: 'Orbitron', sans-serif;">
            STATUS: ACTIVE
        </span>
        <span style="background: rgba(6, 182, 212, 0.15); border: 1px solid rgba(6, 182, 212, 0.4); border-radius: 20px; padding: 6px 14px; font-size: 0.8rem; font-weight: 600; color: #22d3ee; font-family: 'Orbitron', sans-serif;">
            {st.session_state['data_source_type']}
        </span>
    </div>
</div>
"""
st.markdown(header_html, unsafe_allow_html=True)

# ---------------------------------------------------------
# METRIC/KPI CARD DISPLAY GRID (Strict Revenue Calculations)
# ---------------------------------------------------------
total_revenue = filtered_df['Revenue'].sum() if not filtered_df.empty else 0
if 'OrderID' in filtered_df.columns and not filtered_df.empty:
    total_orders = int(filtered_df['OrderID'].nunique())
else:
    total_orders = len(filtered_df) if not filtered_df.empty else 0
aov_value = (total_revenue / total_orders) if total_orders > 0 else 0

prod_grp = filtered_df.groupby('Product')['Revenue'].sum()
best_selling_prod = prod_grp.idxmax() if not prod_grp.empty else "N/A"

reg_grp = filtered_df.groupby('Region')['Revenue'].sum()
best_selling_region = reg_grp.idxmax() if not reg_grp.empty else "N/A"

growth_val = insights['monthly_growth']
growth_class = "indicator-up" if growth_val >= 0 else "indicator-down"
growth_arrow = "▲" if growth_val >= 0 else "▼"
growth_sign = "+" if growth_val >= 0 else ""

# Render KPI Columns
kpi_cols = st.columns(6)

rev_decimals = 2 if (abs(total_revenue) < 10000 and round(total_revenue, 2) % 1 != 0) else 0

with kpi_cols[0]:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color: #a855f7;">'
        f'  <div class="kpi-title">TOTAL REVENUE</div>'
        f'  <div class="kpi-val">{format_currency(total_revenue, currency_symbol, decimals=rev_decimals)}</div>'
        f'  <div class="kpi-indicator indicator-up" style="color: #c084fc;">'
        f'    <span>⚡ Strict Yield</span>'
        f'  </div>'
        f'</div>', unsafe_allow_html=True
    )

with kpi_cols[1]:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color: #06b6d4;">'
        f'  <div class="kpi-title">TOTAL ORDERS</div>'
        f'  <div class="kpi-val">{total_orders:,}</div>'
        f'  <div class="kpi-indicator indicator-up" style="color: #22d3ee;">'
        f'    <span>📊 Transactions</span>'
        f'  </div>'
        f'</div>', unsafe_allow_html=True
    )

with kpi_cols[2]:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color: #10b981;">'
        f'  <div class="kpi-title">AVERAGE ORDER VALUE</div>'
        f'  <div class="kpi-val">{format_currency(aov_value, currency_symbol, decimals=2)}</div>'
        f'  <div class="kpi-indicator indicator-up" style="color: #34d399;">'
        f'    <span>📈 Mean AOV</span>'
        f'  </div>'
        f'</div>', unsafe_allow_html=True
    )

with kpi_cols[3]:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color: #f59e0b;">'
        f'  <div class="kpi-title">BEST PRODUCT</div>'
        f'  <div class="kpi-val" style="font-size: 1.15rem; height: 38px; line-height: 1.2; display: flex; align-items: center; font-weight:700;">{best_selling_prod}</div>'
        f'  <div class="kpi-indicator" style="color: #fbbf24;">'
        f'    <span>🏆 Highest Revenue</span>'
        f'  </div>'
        f'</div>', unsafe_allow_html=True
    )

with kpi_cols[4]:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color: #3b82f6;">'
        f'  <div class="kpi-title">TOP REGION</div>'
        f'  <div class="kpi-val" style="font-size: 1.15rem; height: 38px; line-height: 1.2; display: flex; align-items: center; font-weight:700;">{best_selling_region}</div>'
        f'  <div class="kpi-indicator" style="color: #60a5fa;">'
        f'    <span>🌐 Key Territory</span>'
        f'  </div>'
        f'</div>', unsafe_allow_html=True
    )

with kpi_cols[5]:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color: {"#10b981" if growth_val >= 0 else "#f43f5e"};">'
        f'  <div class="kpi-title">MONTHLY GROWTH</div>'
        f'  <div class="kpi-val {growth_class}">{growth_sign}{growth_val:.1f}%</div>'
        f'  <div class="kpi-indicator {growth_class}">'
        f'    <span>{growth_arrow} MoM Shift</span>'
        f'  </div>'
        f'</div>', unsafe_allow_html=True
    )

# ---------------------------------------------------------
# TABS DIVISION
# ---------------------------------------------------------
tab_analytics, tab_forecasting, tab_insights, tab_data = st.tabs([
    "📈 NEURAL REVENUE ANALYTICS", 
    "🔮 MULTI-ENGINE AI FORECASTING", 
    "💡 EXECUTIVE INSIGHTS & HEALTH", 
    "📂 DATA EDITOR & RAW TELEMETRY"
])

# ---------------------------------------------------------
# TAB 1: REVENUE ANALYTICS DASHBOARD
# ---------------------------------------------------------
with tab_analytics:
    # Standard Plotly Layout Parameters
    plotly_layout_defaults = {
        'paper_bgcolor': 'rgba(0, 0, 0, 0)',
        'plot_bgcolor': 'rgba(0, 0, 0, 0)',
        'font_color': '#94a3b8',
        'font_family': 'Inter, sans-serif',
        'margin': dict(t=50, b=30, l=40, r=20),
        'xaxis': dict(gridcolor='rgba(255,255,255,0.05)', showgrid=True, zeroline=False),
        'yaxis': dict(gridcolor='rgba(255,255,255,0.05)', showgrid=True, zeroline=False)
    }

    # Row 1: Line Trend & 3D Interactive Chart
    r1_cols = st.columns([7, 5])
    
    with r1_cols[0]:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>⚡ ANIMATED REVENUE VELOCITY TREND</h3>", unsafe_allow_html=True)
        
        daily_trends = filtered_df.groupby('Date')['Revenue'].sum().reset_index()
        
        if not daily_trends.empty:
            fig_line = px.line(
                daily_trends, x='Date', y='Revenue',
                color_discrete_sequence=['#8b5cf6']
            )
            fig_line.update_traces(
                line=dict(width=3, color='#c084fc'),
                fill='tozeroy', 
                fillcolor='rgba(139, 92, 246, 0.05)',
                hovertemplate=f"Date: %{{x}}<br>Revenue: {currency_symbol}%{{y:,.0f}}<extra></extra>"
            )
            fig_line.update_layout(plotly_layout_defaults)
            fig_line.update_layout(yaxis=dict(tickprefix=currency_symbol))
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.warning("Empty telemetry matching query.")
        st.markdown('</div>', unsafe_allow_html=True)

    with r1_cols[1]:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>🔮 3D REVENUE TOPOGRAPHY LAYER</h3>", unsafe_allow_html=True)
        
        three_d_df = filtered_df.groupby(['Product', 'Region'])['Revenue'].sum().reset_index()
        
        if not three_d_df.empty:
            fig_3d = go.Figure(data=[go.Scatter3d(
                x=three_d_df['Product'],
                y=three_d_df['Region'],
                z=three_d_df['Revenue'],
                mode='markers',
                marker=dict(
                    size=three_d_df['Revenue'] / three_d_df['Revenue'].max() * 40 + 8,
                    color=three_d_df['Revenue'],
                    colorscale='Electric',
                    opacity=0.85,
                    line=dict(width=1, color='rgba(255,255,255,0.4)')
                ),
                text=three_d_df['Product'].astype(str) + " - " + three_d_df['Revenue'].apply(lambda x: format_currency(x, currency_symbol, decimals=0)),
                hoverinfo='text'
            )])
            
            fig_3d.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8',
                scene=dict(
                    xaxis=dict(title='Product', backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
                    yaxis=dict(title='Region', backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
                    zaxis=dict(title=f'Revenue ({currency_symbol})', backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
                ),
                margin=dict(t=10, b=10, l=10, r=10),
                height=350
            )
            st.plotly_chart(fig_3d, use_container_width=True)
        else:
            st.warning("Empty telemetry matching query.")
        st.markdown('</div>', unsafe_allow_html=True)

    # Row 2: Region Donut, Monthly YoY, & Heatmap
    r2_cols = st.columns([4, 4, 4])
    
    with r2_cols[0]:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>🌐 REGIONAL REVENUE SHARE</h3>", unsafe_allow_html=True)
        
        region_donut = filtered_df.groupby('Region')['Revenue'].sum().reset_index()
        if not region_donut.empty:
            fig_donut = px.pie(
                region_donut, values='Revenue', names='Region',
                hole=0.6,
                color_discrete_sequence=px.colors.sequential.Agsunset
            )
            fig_donut.update_layout(
                paper_bgcolor='rgba(0, 0, 0, 0)',
                plot_bgcolor='rgba(0, 0, 0, 0)',
                font_color='#94a3b8',
                margin=dict(t=20, b=20, l=20, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            fig_donut.update_traces(
                textposition='inside', 
                textinfo='percent+label',
                hovertemplate=f"Region: %{{label}}<br>Revenue: {currency_symbol}%{{value:,.0f}}<extra></extra>"
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.warning("No data.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with r2_cols[1]:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>📊 MONTHLY REVENUE YoY</h3>", unsafe_allow_html=True)
        
        yoy_df = filtered_df.copy()
        yoy_df['Year'] = yoy_df['Date'].dt.year.astype(str)
        yoy_df['MonthNum'] = yoy_df['Date'].dt.month
        yoy_df['Month'] = yoy_df['Date'].dt.strftime('%b')
        
        yoy_monthly = yoy_df.groupby(['Year', 'MonthNum', 'Month'])['Revenue'].sum().reset_index()
        yoy_monthly = yoy_monthly.sort_values('MonthNum')
        
        if not yoy_monthly.empty:
            fig_yoy = px.bar(
                yoy_monthly, x='Month', y='Revenue', color='Year',
                barmode='group',
                color_discrete_sequence=['rgba(139, 92, 246, 0.4)', '#22d3ee', '#10b981']
            )
            fig_yoy.update_traces(
                hovertemplate=f"Month: %{{x}}<br>Revenue: {currency_symbol}%{{y:,.0f}}<extra></extra>"
            )
            fig_yoy.update_layout(plotly_layout_defaults)
            fig_yoy.update_layout(yaxis=dict(tickprefix=currency_symbol))
            st.plotly_chart(fig_yoy, use_container_width=True)
        else:
            st.warning("No data.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with r2_cols[2]:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(f"<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>🔥 REVENUE PERFORMANCE HEATMAP</h3>", unsafe_allow_html=True)
        
        heatmap_data = filtered_df.groupby(['Region', 'Product'])['Revenue'].sum().unstack(fill_value=0)
        
        if not heatmap_data.empty:
            fig_heat = px.imshow(
                heatmap_data,
                labels=dict(x="Product", y="Region", color=f"Revenue ({currency_symbol})"),
                x=heatmap_data.columns,
                y=heatmap_data.index,
                color_continuous_scale='Magma'
            )
            fig_heat.update_traces(
                hovertemplate=f"Region: %{{y}}<br>Product: %{{x}}<br>Revenue: {currency_symbol}%{{z:,.0f}}<extra></extra>"
            )
            fig_heat.update_layout(
                paper_bgcolor='rgba(0, 0, 0, 0)',
                plot_bgcolor='rgba(0, 0, 0, 0)',
                font_color='#94a3b8',
                margin=dict(t=20, b=20, l=50, r=10),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.warning("No data.")
        st.markdown('</div>', unsafe_allow_html=True)

    # Row 3: Product ranking
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>🚀 PRODUCT REVENUE PERFORMANCE RANKINGS</h3>", unsafe_allow_html=True)
    
    prod_rank = filtered_df.groupby('Product')['Revenue'].sum().reset_index()
    prod_rank = prod_rank.sort_values('Revenue', ascending=True)
    
    if not prod_rank.empty:
        fig_rank = px.bar(
            prod_rank, x='Revenue', y='Product',
            orientation='h',
            color='Revenue',
            color_continuous_scale=px.colors.sequential.Agsunset
        )
        fig_rank.update_traces(
            hovertemplate=f"Product: %{{y}}<br>Revenue: {currency_symbol}%{{x:,.0f}}<extra></extra>"
        )
        fig_rank.update_layout(plotly_layout_defaults)
        fig_rank.update_layout(coloraxis_showscale=False)
        fig_rank.update_layout(xaxis=dict(tickprefix=currency_symbol))
        st.plotly_chart(fig_rank, use_container_width=True)
    else:
        st.warning("No data.")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# TAB 2: AI SALES FORECASTING
# ---------------------------------------------------------
with tab_forecasting:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top:0; font-size:1.25rem; color:#ffffff;'>🔮 NEURAL ENGINE TIME-SERIES PREDICTIONS (REVENUE)</h3>", unsafe_allow_html=True)
    
    c_scope = st.columns([4, 8])
    with c_scope[0]:
        fc_days = st.select_slider(
            "Predictive Forecasting Horizon Depth:",
            options=[30, 90, 180, 365],
            value=90,
            format_func=lambda x: f"{x} Days (Next Month)" if x==30 else f"{x} Days (Next Quarter)" if x==90 else f"{x} Days (Next Half-Year)" if x==180 else f"{x} Days (Next Full Year)"
        )
        
    with c_scope[1]:
        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
        st.info("⚡ Forecasting engines compute dynamically. Linear trends and seasonal sin/cos patterns are fully mapped on the custom calculated Revenue.")
        
    with st.spinner("Synchronizing predictions with deep mathematical neural model..."):
        fore_data, engine_name = generate_time_series_forecast(filtered_df, periods=fc_days)
        
    future_only = fore_data[fore_data['is_forecast'] == True]
    historical_only = fore_data[fore_data['is_forecast'] == False]
    
    next_month_fc_val = future_only.iloc[0:1]['yhat'].sum() if len(future_only) >= 1 else 0
    next_quarter_fc_val = future_only.iloc[0:3]['yhat'].sum() if len(future_only) >= 3 else (next_month_fc_val * 3)
    
    if len(future_only) > 0:
        uncertainty_pct = ((future_only.iloc[-1]['yhat_upper'] - future_only.iloc[-1]['yhat_lower']) / (future_only.iloc[-1]['yhat'] * 2)) * 100
    else:
        uncertainty_pct = 15.0

    fc_stat_cols = st.columns(4)
    with fc_stat_cols[0]:
        st.metric("PREDICTED NEXT MONTH REVENUE", format_currency(next_month_fc_val, currency_symbol, decimals=0))
    with fc_stat_cols[1]:
        st.metric("PREDICTED NEXT QUARTER REVENUE", format_currency(next_quarter_fc_val, currency_symbol, decimals=0))
    with fc_stat_cols[2]:
        st.metric("FORECAST STABILITY / WIDTH", f"±{uncertainty_pct:.1f}%")
    with fc_stat_cols[3]:
        st.metric("FORECAST ENGINE PIPELINE", engine_name)
        
    # Draw Prediction Chart
    fig_fc = go.Figure()
    
    # Historical Actuals
    fig_fc.add_trace(go.Scatter(
        x=historical_only['ds'], y=historical_only['yhat'],
        mode='lines+markers',
        name='Historical Revenue',
        line=dict(color='#8b5cf6', width=3),
        marker=dict(size=6)
    ))
    
    # Projected Forecasts
    fig_fc.add_trace(go.Scatter(
        x=future_only['ds'], y=future_only['yhat'],
        mode='lines+markers',
        name='Projected Revenue Forecast',
        line=dict(color='#06b6d4', width=3, dash='dash'),
        marker=dict(size=6, color='#22d3ee')
    ))
    
    # Shaded confidence limits
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([future_only['ds'], future_only['ds'].iloc[::-1]]),
        y=pd.concat([future_only['yhat_upper'], future_only['yhat_lower'].iloc[::-1]]),
        fill='toself',
        fillcolor='rgba(6, 182, 212, 0.12)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        name='80% Forecast Confidence Interval'
    ))
    
    fig_fc.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#94a3b8',
        font_family='Inter, sans-serif',
        margin=dict(t=50, b=30, l=40, r=20),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', showgrid=True, zeroline=False),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', showgrid=True, zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    
    fig_fc.update_layout(yaxis=dict(tickprefix=currency_symbol))
    fig_fc.data[0].update(hovertemplate=f"Date: %{{x}}<br>Actual Revenue: {currency_symbol}%{{y:,.0f}}<extra></extra>")
    fig_fc.data[1].update(hovertemplate=f"Date: %{{x}}<br>Projected Revenue: {currency_symbol}%{{y:,.0f}}<extra></extra>")
    
    st.plotly_chart(fig_fc, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Download Prediction summary
    csv_forecast = future_only.rename(columns={'ds': 'Forecast Date', 'yhat': 'Predicted Revenue', 'yhat_lower': 'Lower CI Limit', 'yhat_upper': 'Upper CI Limit'})[['Forecast Date', 'Predicted Revenue', 'Lower CI Limit', 'Upper CI Limit']].to_csv(index=False).encode('utf-8')
    
    st.download_button(
        label="📥 DOWNLOAD NEURAL PREDICTION FORECAST REPORT (CSV)",
        data=csv_forecast,
        file_name='Aether_AI_Revenue_Forecast.csv',
        mime='text/csv'
    )

# ---------------------------------------------------------
# TAB 3: EXECUTIVE INSIGHTS & HEALTH INDEX
# ---------------------------------------------------------
with tab_insights:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    
    col_ins_1, col_ins_2 = st.columns([5, 7])
    
    with col_ins_1:
        st.markdown("<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>⚡ AETHER REVENUE HEALTH METRIC</h3>", unsafe_allow_html=True)
        
        score = insights['performance_score']
        score_color = "#10b981" if score >= 80 else "#f59e0b" if score >= 60 else "#f43f5e"
        score_shadow = "rgba(16, 185, 129, 0.4)" if score >= 80 else "rgba(245, 158, 11, 0.4)" if score >= 60 else "rgba(244, 63, 94, 0.4)"
        
        score_html = f"""
        <div style="text-align: center; margin: 25px 0;">
            <div style="display: inline-block; width: 140px; height: 140px; border-radius: 50%; border: 6px solid {score_color}; box-shadow: 0 0 25px {score_shadow}; display: flex; align-items: center; justify-content: center; flex-direction: column;">
                <span style="font-family: 'Orbitron', sans-serif; font-size: 2.8rem; font-weight: 900; color: #ffffff;">{score}</span>
                <span style="font-size: 0.65rem; color: #94a3b8; font-weight: 600; letter-spacing: 1px;">HEALTH INDEX</span>
            </div>
        </div>
        """
        st.markdown(score_html, unsafe_allow_html=True)
        
        st.markdown(f"**Index Assessment Indicators:**")
        
        def custom_prog_bar(label, value):
            progress_html = f"""
            <div style="margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 4px;">
                    <span style="color:#94a3b8;">{label}</span>
                    <span style="font-weight:600; color:#fff;">{value}%</span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" style="width: {value}%; background: linear-gradient(90deg, #7c3aed, #06b6d4);"></div>
                </div>
            </div>
            """
            st.markdown(progress_html, unsafe_allow_html=True)
            
        growth_pct_calc = min(100, max(0, int(50 + insights['yoy_growth'] * 2)))
        custom_prog_bar("Revenue Traction Capacity", growth_pct_calc)
        
        diversity_val = 88 if insights['declining_product'] == "No products showing negative trends" else 65
        custom_prog_bar("Product Assortment Stability", diversity_val)
        
        regional_stability = 78 if insights['best_region'] != "N/A" else 50
        custom_prog_bar("Territorial Penetration", regional_stability)
        
    with col_ins_2:
        st.markdown("<h3 style='margin-top:0; font-size:1.15rem; color:#ffffff;'>💡 GENERATIVE AI BUSINESS OBSERVATIONS</h3>", unsafe_allow_html=True)
        
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); border-radius: 8px; padding: 16px; margin-bottom: 15px;">
            <p style="margin: 0; font-size: 0.95rem; line-height: 1.6; color: #cbd5e1;">
                {insights['summary']}
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<h4 style='font-size:0.95rem; color:#c084fc; margin-bottom: 8px;'>📌 CORE OBSERVATION MATRIX:</h4>", unsafe_allow_html=True)
        
        st.markdown(f"🟢 **Primary Revenue Region Leader:** `{insights['best_region']}`")
        st.markdown(f"🟢 **Highest Revenue Generating Product:** `{best_selling_prod}`")
        st.markdown(f"🟢 **Primary Growth Catalyst Product:** `{insights['growing_product']}`")
        st.markdown(f"🟡 **Peak Demand Interval:** Monthly seasonality curves point to `{insights['best_month']}` as the core pivot.")
        
        if insights['declining_product'] != "No products showing negative trends":
            st.markdown(f"🔴 **Revenue Decline Alert:** Product line `{insights['declining_product']}` reveals compiling negative revenue velocity trends. Margin restructures advised.")
        else:
            st.markdown(f"🟢 **Decline Risk Index:** No current portfolio components demonstrate systemic risk or persistent negative trajectory.")
            
        st.markdown("<h4 style='font-size:0.95rem; color:#22d3ee; margin-top: 15px; margin-bottom: 8px;'>⚡ STRATEGIC REACTION RECOMMENDATIONS:</h4>", unsafe_allow_html=True)
        
        rec_list = []
        if insights['declining_product'] != "No products showing negative trends":
            rec_list.append(f"Deploy targeted bundles coupling **{insights['declining_product']}** with high-performer **{insights['growing_product']}** to offload inventory at minimal cost.")
        else:
            rec_list.append(f"Increase advertising weight for high-velocity star **{insights['growing_product']}** ahead of its highest seasonality window.")
            
        rec_list.append(f"Safeguard distribution logistics in **{insights['best_region']}** before **{insights['best_month']}** demand peak to prevent stockouts.")
        rec_list.append("Initialize retention filters for corporate accounts during historically slower volume periods to defend the revenue floor.")
        
        for rec in rec_list:
            st.markdown(f"- 🚀 {rec}")
            
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# TAB 4: RAW TELEMETRY DATA & LIVE EDITOR
# ---------------------------------------------------------
with tab_data:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    
    r_editor_cols = st.columns([8, 4])
    with r_editor_cols[0]:
        st.markdown("<h3 style='margin-top:0; font-size:1.25rem; color:#ffffff;'>📂 LIVE BUSINESS DATA EDITOR</h3>", unsafe_allow_html=True)
        st.write(
            "You can directly edit cells, append rows at the bottom, or select rows and hit the **Delete** key. "
            "All KPI cards, charts, forecasts, and AI smart insights will automatically update in real-time."
        )
    with r_editor_cols[1]:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        if st.button("🧹 RESET TO DEFAULT NEURAL SET"):
            st.session_state['raw_df'] = generate_sample_data()
            st.session_state['data_source_type'] = "PIPELINE: SYNTHETIC NEURAL DATA"
            st.session_state['active_file_key'] = None
            st.rerun()

    # Render dynamic st.data_editor
    edited_df = st.data_editor(
        st.session_state['raw_df'],
        num_rows="dynamic",
        use_container_width=True,
        key=f"data_editor_widget_{filter_state_key}"
    )
    
    # Save back & trigger hot-reload on edit changes
    if not edited_df.equals(st.session_state['raw_df']):
        st.session_state['raw_df'] = sanitize_edited_df(edited_df)
        st.rerun()
        
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='font-size:1.15rem; color:#ffffff;'>📊 ACTIVE FILTERED LOGGED YIELD</h3>", unsafe_allow_html=True)
    
    # Render stylized data table
    st.dataframe(
        filtered_df.style.format({
            'UnitPrice': lambda x: format_currency(x, currency_symbol, decimals=2),
            'Revenue': lambda x: format_currency(x, currency_symbol, decimals=0)
        }),
        use_container_width=True
    )
    
    # Download filtered telemetry CSV
    csv_telemetry = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 DOWNLOAD FILTERED LOGGED TELEMETRY (CSV)",
        data=csv_telemetry,
        file_name='Aether_Telemetry_Dataset.csv',
        mime='text/csv'
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# COMPACT FOOTER
# ---------------------------------------------------------
footer_html = """
<div style="text-align: center; color: #4b5563; font-size: 0.75rem; margin-top: 40px; border-top: 1px solid rgba(255,255,255,0.03); padding-top: 15px;">
    AETHER Predictor Core v5.0 // Licensed to Corporate Systems Inc. // Optimized for Streamlit & Plotly Grid Integration
</div>
"""
st.markdown(footer_html, unsafe_allow_html=True)
