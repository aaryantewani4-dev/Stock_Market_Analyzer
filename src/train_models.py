"""
================================================================================
UNIFIED TRAINING & SERIALIZATION SCRIPT
================================================================================
Purpose: Train, evaluate, and serialize Random Forest models and scalers
         for both AAPL and BTC-USD.
================================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Define configurations
CONFIGS = {
    'aapl': {
        'input_file': '../data/aaple_stock_features_returns.csv',
        'asset_name': 'AAPL',
        'ticker': 'AAPL'
    },
    'bitcoin': {
        'input_file': '../data/bitcoin_features.csv',
        'asset_name': 'Bitcoin',
        'ticker': 'BTC-USD'
    }
}

# The exact 15 features used in the pipeline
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

# Random Forest Hyperparameters
HYPERPARAMETERS = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 20,
    'min_samples_leaf': 10,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1
}

def train_and_save(asset_id: str, cfg: dict):
    print("\n" + "="*80)
    print(f"TRAINING MODEL FOR {cfg['asset_name']} ({cfg['ticker']})")
    print("="*80)
    
    # Resolve file path relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.normpath(os.path.join(script_dir, cfg['input_file']))
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Processed feature file not found at: {input_path}")
        
    df = pd.read_csv(input_path)
    print(f"✅ Loaded features: {df.shape[0]} rows × {df.shape[1]} columns")
    
    # Extract features and target
    X = df[FEATURE_COLUMNS]
    y = df['Target_Return']
    dates = df['Price']
    close_prices = df['Close_Price']
    
    # Chronological Split (80% train, 20% test, shuffle=False)
    X_train, X_test, y_train, y_test, dates_train, dates_test, close_train, close_test = train_test_split(
        X, y, dates, close_prices,
        test_size=0.2,
        shuffle=False,
        random_state=42
    )
    
    print(f"   Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    
    # Fit StandardScaler on training set only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest Regressor
    rf_model = RandomForestRegressor(**HYPERPARAMETERS)
    print("⏳ Training Random Forest regressor...")
    rf_model.fit(X_train_scaled, y_train)
    print("✅ Training complete!")
    
    # Predict returns
    rf_test_pred = rf_model.predict(X_test_scaled)
    rf_test_mae = mean_absolute_error(y_test, rf_test_pred)
    rf_test_r2 = r2_score(y_test, rf_test_pred)
    
    # Convert returns to prices
    close_test_reset = close_test.reset_index(drop=True)
    today_prices = close_test_reset.values[:-1]
    actual_next_prices = close_test_reset.values[1:]
    
    # tomorrow_price = today_price * (1 + predicted_return / 100)
    predicted_next_prices = today_prices * (1 + rf_test_pred[:-1] / 100)
    
    # Evaluate Price Predictions
    price_mae = mean_absolute_error(actual_next_prices, predicted_next_prices)
    price_mse = mean_squared_error(actual_next_prices, predicted_next_prices)
    price_rmse = np.sqrt(price_mse)
    price_r2 = r2_score(actual_next_prices, predicted_next_prices)
    
    mean_price = np.mean(actual_next_prices)
    error_pct = (price_mae / mean_price) * 100
    
    # Baseline comparison (Tomorrow = Today)
    baseline_predictions = today_prices
    baseline_mae = mean_absolute_error(actual_next_prices, baseline_predictions)
    baseline_r2 = r2_score(actual_next_prices, baseline_predictions)
    
    print(f"\n📊 Price Prediction Performance:")
    print(f"   MAE: ${price_mae:.2f}")
    print(f"   RMSE: ${price_rmse:.2f}")
    print(f"   R² Score: {price_r2:.4f}")
    print(f"   Error %: {error_pct:.2f}% of average price")
    
    print(f"\n🎯 Baseline Performance (Tomorrow = Today):")
    print(f"   MAE: ${baseline_mae:.2f}")
    print(f"   R² Score: {baseline_r2:.4f}")
    
    # Save artifacts
    models_dir = os.path.normpath(os.path.join(script_dir, '../models'))
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, f"{asset_id}_model.joblib")
    scaler_path = os.path.join(models_dir, f"{asset_id}_scaler.joblib")
    metrics_path = os.path.join(models_dir, f"{asset_id}_metrics.json")
    
    print(f"\n💾 Saving model files...")
    joblib.dump(rf_model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"   Saved model to: {model_path}")
    print(f"   Saved scaler to: {scaler_path}")
    
    metrics = {
        "ticker": cfg['ticker'],
        "asset_name": cfg['asset_name'],
        "price_metrics": {
            "mae": float(price_mae),
            "rmse": float(price_rmse),
            "r2": float(price_r2),
            "error_pct": float(error_pct)
        },
        "return_metrics": {
            "mae": float(rf_test_mae),
            "r2": float(rf_test_r2)
        },
        "baseline_metrics": {
            "mae": float(baseline_mae),
            "r2": float(baseline_r2)
        }
    }
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"   Saved metrics to: {metrics_path}")

if __name__ == "__main__":
    for asset_id, cfg in CONFIGS.items():
        train_and_save(asset_id, cfg)
    print("\n" + "="*80)
    print("ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
    print("="*80)
