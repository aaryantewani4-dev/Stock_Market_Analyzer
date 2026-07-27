"""
================================================================================
FASTAPI BACKEND SERVER
================================================================================
Purpose: Expose the ML pipeline through an API and serve the React frontend.
================================================================================
"""

import os
import json
import datetime
from typing import Dict, Any
import numpy as np
import pandas as pd
import uvicorn
import yfinance as yf
import joblib
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import requests

# Create a browser-impersonating requests Session for yfinance to bypass bot detection on Render
YF_SESSION = requests.Session()
YF_SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
})

import sys
import os

# Resolve paths dynamically relative to this file's location
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)

# Ensure src/ directory is in Python path for root execution
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Import feature engineering utilities
import inference_utils

MODELS_DIR = os.path.join(BASE_DIR, "models")
FRONTEND_DIST_DIR = os.path.join(BASE_DIR, "frontend", "dist")

# Check for optional API keys for live US stock data on cloud platforms
ALPHA_VANTAGE_KEY = os.environ.get("ALPHA_VANTAGE_KEY", "").strip()
POLYGON_KEY = os.environ.get("POLYGON_KEY", "").strip()

# Cache loaded models and scalers in memory to prevent heavy disk I/O on every prediction request
MODEL_CACHE = {}

def get_model_and_scaler(ticker: str):
    """Loads and caches the model and scaler in memory."""
    prefix = "aapl" if ticker == "AAPL" else "bitcoin"
    if prefix not in MODEL_CACHE:
        model_path = os.path.join(MODELS_DIR, f"{prefix}_model.joblib")
        scaler_path = os.path.join(MODELS_DIR, f"{prefix}_scaler.joblib")
        
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Model or Scaler file not found for {ticker}")
            
        print(f"[INFO] Loading model and scaler for {ticker} into memory...")
        MODEL_CACHE[prefix] = {
            "model": joblib.load(model_path),
            "scaler": joblib.load(scaler_path)
        }
    return MODEL_CACHE[prefix]["model"], MODEL_CACHE[prefix]["scaler"]

app = FastAPI(
    title="Stock Market Analyzer Live Demo API",
    description="Minimal API exposing Random Forest regression predictions for AAPL and Bitcoin.",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for dev simplicity
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def preload_models():
    """Preloads the ML models and scalers into memory when the server starts up."""
    print("[STARTUP] Preloading models and scalers into memory...")
    for ticker in ["AAPL", "BTC-USD"]:
        try:
            get_model_and_scaler(ticker)
            print(f"[STARTUP] Successfully preloaded model and scaler for {ticker}")
        except Exception as e:
            print(f"[STARTUP] Error preloading model for {ticker}: {e}")

# In-memory cache for yfinance data
# Key: (ticker, period)
# Value: {"timestamp": datetime.datetime, "df": pd.DataFrame, "is_stale": bool}
DATA_CACHE: Dict[tuple, Dict[str, Any]] = {}
CACHE_EXPIRY_MINUTES = 15

class PredictRequest(BaseModel):
    ticker: str

def normalize_ticker(ticker: str) -> str:
    """Standardizes tickers into AAPL or BTC-USD."""
    t = ticker.upper().strip()
    if t in ["AAPL", "APPLE"]:
        return "AAPL"
    elif t in ["BTC", "BTC-USD", "BITCOIN"]:
        return "BTC-USD"
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported ticker: '{ticker}'. We only support AAPL and BTC-USD."
        )

def load_local_csv(ticker: str) -> pd.DataFrame:
    """
    Robust local repository CSV parser.
    Handles MultiIndex header rows, converts columns to correct numeric types,
    and returns a standardized flat DataFrame matching yfinance output.
    """
    filename = "aaple_stock.csv" if ticker == "AAPL" else "bitcoin.csv"
    path = os.path.join(BASE_DIR, "data", filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Local repository CSV data not found at: {path}")
        
    df = pd.read_csv(path)
    
    if df.shape[0] > 0:
        df_clean = df.copy()
        date_col = df_clean.columns[0]
        
        # Strip any MultiIndex string rows (like 'Ticker' or 'Date')
        df_clean = df_clean[~df_clean[date_col].isin(['Ticker', 'Date'])]
        df_clean = df_clean.dropna(subset=[date_col])
        
        # Convert numeric columns
        required = ['Close', 'High', 'Low', 'Open', 'Volume']
        for col in required:
            if col in df_clean.columns:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                
        df_clean = df_clean.dropna(subset=required)
        df_clean = df_clean.rename(columns={date_col: 'Price'})
        
        # Format dates uniformly as string
        df_clean['Price'] = pd.to_datetime(df_clean['Price']).dt.strftime('%Y-%m-%d')
        
        # Sort chronologically
        df_clean = df_clean.sort_values('Price').reset_index(drop=True)
        return df_clean[['Price', 'Close', 'High', 'Low', 'Open', 'Volume']]
        
    return df

def fetch_coinbase_btc() -> pd.DataFrame:
    """
    Downloads live daily candles for BTC-USD from Coinbase Exchange API.
    Bypasses yfinance datacenter IP blocks. Coinbase is US-based and has no geographic blocks on Render.
    """
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    response = requests.get(url, headers=headers, timeout=10)
    if response.status_code != 200:
        raise ValueError(f"Coinbase API returned status code {response.status_code}")
        
    data = response.json()
    # Coinbase returns list of lists: [time, low, high, open, close, volume]
    rows = []
    for item in data:
        date_str = pd.to_datetime(item[0], unit='s').strftime('%Y-%m-%d')
        rows.append({
            "Price": date_str,
            "Low": float(item[1]),
            "High": float(item[2]),
            "Open": float(item[3]),
            "Close": float(item[4]),
            "Volume": float(item[5])
        })
    df = pd.DataFrame(rows)
    # Filter out any rows containing NaN values in critical columns
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
    # Sort chronologically (Coinbase returns latest first)
    df = df.sort_values('Price').reset_index(drop=True)
    return df[['Price', 'Close', 'High', 'Low', 'Open', 'Volume']]

def fetch_alphavantage_aapl(api_key: str) -> pd.DataFrame:
    """
    Downloads live daily prices for AAPL from Alpha Vantage API.
    Bypasses yfinance datacenter IP blocks.
    """
    url = f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol=AAPL&apikey={api_key}"
    response = requests.get(url, timeout=10)
    if response.status_code != 200:
        raise ValueError(f"Alpha Vantage API returned status code {response.status_code}")
        
    data = response.json()
    if "Time Series (Daily)" not in data:
        if "Note" in data:
            raise ValueError(f"Alpha Vantage API rate limit: {data['Note']}")
        raise ValueError(f"Invalid Alpha Vantage response structure: {data}")
        
    ts = data["Time Series (Daily)"]
    rows = []
    for date_str, bar in ts.items():
        rows.append({
            "Price": date_str,
            "Open": float(bar["1. open"]),
            "High": float(bar["2. high"]),
            "Low": float(bar["3. low"]),
            "Close": float(bar["4. close"]),
            "Volume": float(bar["5. volume"])
        })
    df = pd.DataFrame(rows)
    # Filter out any rows containing NaN values in critical columns
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
    # Sort chronologically (Alpha Vantage returns latest first)
    df = df.sort_values('Price').reset_index(drop=True)
    return df[['Price', 'Close', 'High', 'Low', 'Open', 'Volume']]

def fetch_polygon_aapl(api_key: str) -> pd.DataFrame:
    """
    Downloads live daily prices for AAPL from Polygon.io API.
    Bypasses yfinance datacenter IP blocks. Free tier allows 5 requests/minute with no daily limit.
    """
    import datetime
    end_date = datetime.date.today().strftime('%Y-%m-%d')
    start_date = (datetime.date.today() - datetime.timedelta(days=730)).strftime('%Y-%m-%d')
    
    url = f"https://api.polygon.io/v2/aggs/ticker/AAPL/range/1/day/{start_date}/{end_date}?adjusted=true&sort=asc&limit=5000&apiKey={api_key}"
    response = requests.get(url, timeout=10)
    if response.status_code != 200:
        raise ValueError(f"Polygon API returned status code {response.status_code}")
        
    data = response.json()
    if "results" not in data or not data["results"]:
        raise ValueError(f"Invalid Polygon response or no results: {data}")
        
    rows = []
    for bar in data["results"]:
        date_str = pd.to_datetime(bar["t"], unit='ms').strftime('%Y-%m-%d')
        rows.append({
            "Price": date_str,
            "Open": float(bar["o"]),
            "High": float(bar["h"]),
            "Low": float(bar["l"]),
            "Close": float(bar["c"]),
            "Volume": float(bar["v"])
        })
    df = pd.DataFrame(rows)
    # Filter out any rows containing NaN values in critical columns
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
    df = df.sort_values('Price').reset_index(drop=True)
    return df[['Price', 'Close', 'High', 'Low', 'Open', 'Volume']]

def fetch_data_with_cache(ticker: str, period: str = "1y") -> tuple:
    """
    Downloads data from yfinance with a 15-minute in-memory cache.
    Falls back to local repository CSVs on rate-limit failure.
    Returns (df, is_stale, data_source).
    """
    cache_key = (ticker, period)
    now = datetime.datetime.now()
    
    # Check cache validity: ONLY hit cache if the cached entry is fresh (is_stale == False)
    # If the entry is stale, we ALWAYS attempt a live fetch first to check if yfinance is back online
    if cache_key in DATA_CACHE:
        entry = DATA_CACHE[cache_key]
        age_minutes = (now - entry["timestamp"]).total_seconds() / 60.0
        if not entry.get("is_stale", False) and age_minutes < CACHE_EXPIRY_MINUTES:
            print(f"[CACHE] Fresh cache hit for {ticker} (age: {age_minutes:.1f} mins)")
            return entry["df"], False, "in-memory-cache"

    # Fetch live data
    print(f"[FETCH] Fetching live data for {ticker} from Yahoo Finance...")
    try:
        df = yf.download(ticker, period=period, progress=False, session=YF_SESSION)
        
        if df.empty:
            raise ValueError(f"No data returned for {ticker}")
            
        # Clean multi-index headers if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df = df.reset_index()
        date_col = 'Date' if 'Date' in df.columns else df.columns[0]
        df = df.rename(columns={date_col: 'Price'})
        
        # Standardize formats
        required = ['Close', 'High', 'Low', 'Open', 'Volume']
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")
            df[col] = df[col].astype(float)
            
        # Format Date as string
        df['Price'] = pd.to_datetime(df['Price']).dt.strftime('%Y-%m-%d')
        
        # Filter out any rows containing NaN values in critical columns
        df = df.dropna(subset=required)
        
        # Save to cache
        DATA_CACHE[cache_key] = {
            "timestamp": now,
            "df": df,
            "is_stale": False
        }
        return df, False, "yfinance"
        
    except Exception as e:
        print(f"[ERROR] Failed to fetch live data for {ticker}: {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback 0: For BTC-USD, try downloading live from Coinbase API to bypass yfinance rate-limiting
        if ticker == "BTC-USD":
            try:
                print(f"[WARNING] yfinance rate-limited for BTC-USD. Trying live Coinbase API fallback...")
                df_coinbase = fetch_coinbase_btc()
                DATA_CACHE[cache_key] = {
                    "timestamp": now,
                    "df": df_coinbase,
                    "is_stale": False
                }
                print(f"[FETCH] Coinbase fallback successful for BTC-USD. Live mode active.")
                return df_coinbase, False, "coinbase-api"
            except Exception as coinbase_err:
                print(f"[ERROR] Coinbase fallback failed for BTC-USD: {coinbase_err}")
                
        # Fallback 0.5: For AAPL, try live Polygon.io API fallback if key is configured
        elif ticker == "AAPL" and POLYGON_KEY:
            try:
                print(f"[WARNING] yfinance rate-limited for AAPL. Trying live Polygon.io API fallback...")
                df_poly = fetch_polygon_aapl(POLYGON_KEY)
                DATA_CACHE[cache_key] = {
                    "timestamp": now,
                    "df": df_poly,
                    "is_stale": False
                }
                print(f"[FETCH] Polygon fallback successful for AAPL. Live mode active.")
                return df_poly, False, "polygon-api"
            except Exception as poly_err:
                print(f"[ERROR] Polygon fallback failed for AAPL: {poly_err}")
                
        # Fallback 0.6: For AAPL, try live Alpha Vantage API fallback if key is configured
        elif ticker == "AAPL" and ALPHA_VANTAGE_KEY:
            try:
                print(f"[WARNING] yfinance rate-limited for AAPL. Trying live Alpha Vantage API fallback...")
                df_av = fetch_alphavantage_aapl(ALPHA_VANTAGE_KEY)
                DATA_CACHE[cache_key] = {
                    "timestamp": now,
                    "df": df_av,
                    "is_stale": False
                }
                print(f"[FETCH] Alpha Vantage fallback successful for AAPL. Live mode active.")
                return df_av, False, "alphavantage-api"
            except Exception as av_err:
                print(f"[ERROR] Alpha Vantage fallback failed for AAPL: {av_err}")
        
        # Fallback 1: Return stale cache if available
        if cache_key in DATA_CACHE:
            print(f"[WARNING] Returning stale cache for {ticker}")
            entry = DATA_CACHE[cache_key]
            entry["is_stale"] = True
            return entry["df"], True, "stale-cache"
            
        # Fallback 2: Load local repository CSV data (the offline fallback)
        try:
            print(f"[WARNING] Falling back to local offline CSV repository data for {ticker}...")
            local_df = load_local_csv(ticker)
            
            # Save local_df to cache (as stale-cache) to prevent reading files on every request
            DATA_CACHE[cache_key] = {
                "timestamp": now,
                "df": local_df,
                "is_stale": True
            }
            return local_df, True, "local-csv"
            
        except Exception as csv_err:
            print(f"[ERROR] Local CSV fallback failed for {ticker}: {csv_err}")
            raise HTTPException(
                status_code=503,
                detail=f"Unable to fetch live stock data for {ticker} and local fallback failed. "
                       f"Error: {str(e)} | CSV Error: {str(csv_err)}"
            )

@app.get("/api/metrics")
def get_metrics(ticker: str = Query(..., description="AAPL or BTC-USD")):
    try:
        norm_ticker = normalize_ticker(ticker)
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
        
    prefix = "aapl" if norm_ticker == "AAPL" else "bitcoin"
    metrics_file = os.path.join(MODELS_DIR, f"{prefix}_metrics.json")
    
    if not os.path.exists(metrics_file):
        raise HTTPException(
            status_code=404,
            detail=f"Performance metrics not found for {norm_ticker}. Please run model training first."
        )
        
    with open(metrics_file, "r") as f:
        metrics = json.load(f)
        
    return metrics

@app.get("/api/history")
def get_history(
    ticker: str = Query(..., description="AAPL or BTC-USD"),
    days: int = Query(90, ge=5, le=365, description="Number of historical days to return")
):
    try:
        norm_ticker = normalize_ticker(ticker)
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
        
    # Fetch data (1y covers 90 days and warmup)
    df, is_stale, source = fetch_data_with_cache(norm_ticker, period="1y")
    
    # Sort and take latest N days
    df_sorted = df.sort_values('Price')
    df_slice = df_sorted.tail(days)
    
    # Convert to list of dicts for charting
    history_list = []
    for _, row in df_slice.iterrows():
        history_list.append({
            "date": str(row['Price']),
            "open": float(row['Open']),
            "high": float(row['High']),
            "low": float(row['Low']),
            "close": float(row['Close']),
            "volume": int(row['Volume'])
        })
        
    return {
        "ticker": norm_ticker,
        "is_stale": is_stale,
        "data_source": source,
        "days": len(history_list),
        "history": history_list
    }

@app.post("/api/predict")
def predict(request: PredictRequest):
    try:
        norm_ticker = normalize_ticker(request.ticker)
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
        
    # 1. Fetch historical data (1y ensures full technical indicator warm up)
    df, is_stale, source = fetch_data_with_cache(norm_ticker, period="1y")
    
    # Sort chronologically
    df_sorted = df.sort_values('Price').reset_index(drop=True)
    
    # 2. Get preloaded model and scaler from memory cache
    try:
        model, scaler = get_model_and_scaler(norm_ticker)
    except FileNotFoundError as fnf:
        raise HTTPException(
            status_code=404,
            detail=str(fnf)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load model/scaler: {str(e)}"
        )
        
    # 3. Run feature engineering and scale features for the latest day
    try:
        feature_vals, scaled_vector, latest_close, latest_date = inference_utils.get_latest_features(
            df_sorted, scaler
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Feature engineering failed: {str(e)}"
        )
        
    # 4. Run inference
    try:
        # Predict return %
        predicted_return = float(model.predict([scaled_vector])[0])
        # Convert return back to actual price
        predicted_price = float(latest_close * (1 + predicted_return / 100))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {str(e)}"
        )
        
    status_message = "Success"
    if is_stale:
        status_message = f"Yahoo Finance rate-limited or offline. Showing stale prediction from cached date: {latest_date}"
        
    return {
        "ticker": norm_ticker,
        "predicted_price": predicted_price,
        "predicted_return_pct": predicted_return,
        "latest_close_price": latest_close,
        "latest_date": latest_date,
        "features": feature_vals,
        "prediction_timestamp": datetime.datetime.now().isoformat(),
        "is_live": not is_stale,
        "status_message": status_message
    }

# ================================================================================
# SERVE STATIC FRONTEND FILES (Option B: Combined Build)
# ================================================================================

# Try mounting the build static files if they exist
if os.path.exists(FRONTEND_DIST_DIR):
    print(f"[INFO] Mounting frontend static files from: {FRONTEND_DIST_DIR}")
    
    # Mount assets folder
    assets_dir = os.path.join(FRONTEND_DIST_DIR, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
        
    # Catch-all route to serve the React index.html
    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        # Prevent API routes from being intercepted by frontend catch-all
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
            
        index_file = os.path.join(FRONTEND_DIST_DIR, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return HTMLResponse(content="<h3>Frontend is building. Please refresh in a moment.</h3>", status_code=200)
else:
    print(f"[WARNING] Frontend build directory not found at {FRONTEND_DIST_DIR}. Serving API endpoints only.")
    
    @app.get("/")
    def read_root():
        return {
            "message": "Stock Market Analyzer API is running.",
            "endpoints": ["/api/metrics", "/api/history", "/api/predict"],
            "note": "Frontend build folder not found. Run 'npm run build' inside the frontend/ directory first."
        }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
