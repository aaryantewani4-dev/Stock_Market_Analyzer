# 📈 Stock Market Analyzer

A machine learning project that predicts next-day percentage returns for **Apple (AAPL)** and **Bitcoin (BTC-USD)** using Random Forest regression, then converts them to price predictions and evaluates them against a naive baseline.

**Result:** Next-day return R² ≈ -0.03 (AAPL) and -0.02 (BTC-USD). The model does not beat a naive "tomorrow = today" baseline, which is a realistic outcome for daily stock returns.

**Live demo:** https://stock-market-analyzer-tr5q.onrender.com/

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-orange)
![pandas](https://img.shields.io/badge/pandas-2.2.2-green)

---

## 🎯 Project Overview

This project builds a complete machine learning pipeline to predict next-day returns for stocks and cryptocurrency, then converts them to price predictions:

- Downloads historical price data using `yfinance`
- Engineers 15 technical indicators as model features
- Trains a **Random Forest Regressor** on percentage returns
- Converts predicted returns back to actual prices
- Evaluates performance against a baseline model

---

## 📊 Results

| Asset | Return MAE | Return R² | Price MAE | Price R² |
| ----- | ---------- | --------- | --------- | -------- |
| AAPL  | 1.20 pts   | -0.032    | $2.68     | 0.9698   |
| BTC   | 1.64 pts   | -0.017    | $1,582    | 0.9707   |

Return R² is the real measure of predictive skill. Price R² is high only because predicted price is anchored to today's close.

### Baseline Comparison

| Model                     | AAPL MAE | AAPL R² | BTC MAE  | BTC R² |
| ------------------------- | -------- | ------- | -------- | ------ |
| Random Forest             | $2.68    | 0.9698  | $1,582   | 0.9707 |
| Baseline (Tomorrow=Today) | $2.62    | 0.9710  | $1,564   | 0.9713 |

The baseline slightly outperforms the model on both assets. Next-day returns are close to random when predicted from price-based features alone, so the model has no measurable edge.

---

## 🛠️ Technologies

| Library | Purpose |
|---------|---------|
| `yfinance` | Download stock/crypto data |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Machine learning |
| `matplotlib` | Visualizations |
| `seaborn` | Statistical plots |

---

## 📁 Project Structure

```
stock_market_analyzer/
│
├── data/
│   ├── aaple_stock.csv                    # Raw AAPL data
│   ├── aaple_stock_features_returns.csv   # Processed AAPL features
│   ├── bitcoin.csv                        # Raw Bitcoin data
│   ├── bitcoin_features.csv               # Processed Bitcoin features
│   └── README.md                          # Data documentation
│
├── src/
│   ├── 1_data_collection.py               # Download stock/crypto data
│   ├── 2_feature_engineering.py           # Create technical indicators
│   ├── 3_feature_loading.py               # Load & split data
│   ├── 4_model_training.py                # Train Random Forest model
│   ├── 5_feature_importance.py            # Analyze feature importance
│   ├── 6_visualizations.py                # Generate charts
│   └── 7_diagnostics.py                   # Model validation
├── .gitignore
├── requirements.txt
├── README.md
└── PROJECT_REPORT.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/aaryantewani4-dev/stock_market_analyzer.git
cd stock_market_analyzer
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline

```bash
# Step 1: Download data
python src/1_data_collection.py

# Step 2: Create features
python src/2_feature_engineering.py

# Step 3: Load and prepare data
python src/3_feature_loading.py

# Step 4: Train model and predict
python src/4_model_training.py

# Step 5: Analyze features
python src/5_feature_importance.py

# Step 6: Generate visualizations
python src/6_visualizations.py

# Step 7: Run diagnostics
python src/7_diagnostics.py
```

---

## 🔄 Switch Between AAPL and Bitcoin

Each script has a configuration section at the top. To switch assets:

```python
# AAPL (Apple Stock) - DEFAULT:
INPUT_FILE = '../data/aaple_stock.csv'
ASSET_NAME = "AAPL"

# BITCOIN - UNCOMMENT THESE:
# INPUT_FILE = '../data/bitcoin.csv'
# ASSET_NAME = "Bitcoin"
```

---

## 📈 Features Used

15 scale-independent technical indicators:

| Category | Features |
|----------|---------|
| Returns | Daily %, Lag 1, Lag 2, Lag 3 |
| Price Position | Price/MA5, Price/MA10, Price/MA20 |
| Momentum | 5-day, 10-day |
| Volatility | 5-day std, 10-day std |
| Volume | Change %, Ratio |
| Technical | RSI, High-Low Spread % |

---

## 💡 Key Concepts

### Why Returns Instead of Prices?
```
$50 → $51 (2019) = +2.0% return
$250 → $255 (2024) = +2.0% return
Same pattern at any price level!
```

### Why Independent Predictions?
```
# Wrong (errors compound):
Day 2 price = predicted_day1 × (1 + return)

# Correct (no compounding):
Day 2 price = actual_day1 × (1 + predicted_return)
```

---

## 📝 Top Features by Importance

1. **Price_to_MA20** (9.6%) - Price vs 20-day average
2. **Price_to_MA10** (8.4%) - Price vs 10-day average
3. **Momentum_10** (8.2%) - 10-day momentum
4. **Price_to_MA5** (7.5%) - Price vs 5-day average
5. **Volatility_5** (7.5%) - Recent volatility

---

## What I Learned

- Judge a model against a naive baseline before trusting a headline score.
- Evaluate on returns, not reconstructed prices, because price R² is inflated by anchoring to today's close.
- A negative return R² is a valid result: it shows the features add no signal for next-day moves.

---

## Limitations

- Uses only price and volume features. No news, sentiment or macro data.
- Predicts one day ahead; longer horizons were not tested.
- No trading-cost or backtesting analysis, so this is not a trading strategy.

---

## 👤 Author

- GitHub: [@aaryantewani4-dev](https://github.com/aaryantewani4-dev)
- LinkedIn: [@aaryan-tewani](https://www.linkedin.com/in/aaryan-tewani-9200702b5/)

---

## ⭐ If you found this helpful, please give it a star!
