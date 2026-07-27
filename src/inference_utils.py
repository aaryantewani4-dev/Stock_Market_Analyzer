"""
================================================================================
REAL-TIME FEATURE ENGINEERING FOR INFERENCE
================================================================================
Purpose: Replicate the feature engineering pipeline of B_feature_engineering.py
         exactly, ensuring no drift between training and serving.
================================================================================
"""

import pandas as pd
import numpy as np
import joblib
import os

FEATURE_COLUMNS = [
    'Returns',
    'Price_to_MA5',
    'Price_to_MA10',
    'Price_to_MA20',
    'Momentum_5',
    'Momentum_10',
    'Volatility_5',
    'Volatility_10',
    'High_Low_Spread_Pct',
    'Volume_Change',
    'Volume_Ratio',
    'RSI',
    'Returns_Lag_1',
    'Returns_Lag_2',
    'Returns_Lag_3'
]

def calculate_rsi(data: pd.Series, window: int = 14) -> pd.Series:
    """Replicates calculate_rsi from B_feature_engineering.py exactly."""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all 15 indicators on raw stock data.
    Assumes df has columns: 'Price' (Date), 'Close', 'High', 'Low', 'Open', 'Volume'
    sorted in chronological order.
    """
    # Verify required columns
    required = ['Close', 'High', 'Low', 'Volume']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
            
    df = df.copy()
    
    # 1. Returns (%)
    df['Returns'] = df['Close'].pct_change() * 100
    
    # 2. Moving Averages
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    
    # 3. Price-to-MA Ratios
    df['Price_to_MA5'] = df['Close'] / df['MA_5']
    df['Price_to_MA10'] = df['Close'] / df['MA_10']
    df['Price_to_MA20'] = df['Close'] / df['MA_20']
    
    # 4. Momentum (5 and 10 days)
    df['Momentum_5'] = df['Close'].pct_change(5) * 100
    df['Momentum_10'] = df['Close'].pct_change(10) * 100
    
    # 5. Volatility (5 and 10 days)
    df['Volatility_5'] = df['Returns'].rolling(window=5).std()
    df['Volatility_10'] = df['Returns'].rolling(window=10).std()
    
    # 6. High-Low Spread %
    df['High_Low_Spread_Pct'] = (df['High'] - df['Low']) / df['Close'] * 100
    
    # 7. Volume Indicators
    df['Volume_Change'] = df['Volume'].pct_change() * 100
    df['Volume_MA_5'] = df['Volume'].rolling(window=5).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA_5']
    
    # 8. RSI
    df['RSI'] = calculate_rsi(df['Close'], window=14)
    
    # 9. Lagged Returns
    df['Returns_Lag_1'] = df['Returns'].shift(1)
    df['Returns_Lag_2'] = df['Returns'].shift(2)
    df['Returns_Lag_3'] = df['Returns'].shift(3)
    
    return df

def get_latest_features(raw_df: pd.DataFrame, scaler_path: str):
    """
    Computes features, extracts the latest row, scales it using the saved scaler,
    and returns features and date details.
    """
    if len(raw_df) < 30:
        raise ValueError(f"Need at least 30 historical records to compute features, got {len(raw_df)}")
        
    # Run feature engineering
    processed_df = engineer_features(raw_df)
    
    # Get the latest row
    latest_row = processed_df.iloc[-1]
    latest_date = str(latest_row['Price'])
    latest_close = float(latest_row['Close'])
    
    # Check for NaNs in feature columns
    nan_features = []
    feature_vals = {}
    for col in FEATURE_COLUMNS:
        val = latest_row[col]
        if pd.isna(val) or np.isnan(val) or np.isinf(val):
            nan_features.append(col)
        feature_vals[col] = float(val) if not pd.isna(val) else None
        
    if nan_features:
        raise ValueError(f"Latest prediction row contains NaN/infinite values for features: {nan_features}. "
                         f"Please supply a longer historical period for warmup.")
                         
    # Scale features
    if isinstance(scaler_path, str):
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found at: {scaler_path}. Have you run model training?")
        scaler = joblib.load(scaler_path)
    else:
        scaler = scaler_path
    
    # Convert feature dictionary to ordered list and create DataFrame to avoid sklearn feature names warning
    ordered_vals = [feature_vals[col] for col in FEATURE_COLUMNS]
    df_features = pd.DataFrame([ordered_vals], columns=FEATURE_COLUMNS)
    
    # Scale the vector
    scaled_vector = scaler.transform(df_features)[0]
    
    return feature_vals, scaled_vector, latest_close, latest_date
