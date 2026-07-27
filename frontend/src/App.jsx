import React, { useState, useEffect } from 'react';

// Custom SVG Line Chart Component for Premium Editorial Feel
function MinimalChart({ history, prediction }) {
  if (!history || history.length === 0) {
    return (
      <div style={{ height: 250, display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
        No historical data available.
      </div>
    );
  }

  const width = 800;
  const height = 320;
  const padding = { top: 35, right: 90, bottom: 40, left: 65 };

  const prices = history.map(h => h.close);
  let allPrices = [...prices];
  
  if (prediction && prediction.predicted_price) {
    allPrices.push(prediction.predicted_price);
  }

  const minPrice = Math.min(...allPrices);
  const maxPrice = Math.max(...allPrices);
  const priceRange = maxPrice - minPrice;
  
  // Safe bounds padding
  const yMin = minPrice - priceRange * 0.08;
  const yMax = maxPrice + priceRange * 0.08;
  const n = history.length;

  // Convert history data to coordinates
  const points = history.map((h, i) => {
    const x = padding.left + (i / (n - 1)) * (width - padding.left - padding.right);
    const y = height - padding.bottom - ((h.close - yMin) / (yMax - yMin)) * (height - padding.top - padding.bottom);
    return { x, y, price: h.close, date: h.date };
  });

  // Calculate prediction coordinate
  let predictedPoint = null;
  if (prediction && prediction.predicted_price) {
    const stepX = (width - padding.left - padding.right) / (n - 1);
    const x = padding.left + (n - 1) * stepX + stepX;
    const y = height - padding.bottom - ((prediction.predicted_price - yMin) / (yMax - yMin)) * (height - padding.top - padding.bottom);
    predictedPoint = { x, y, price: prediction.predicted_price };
  }

  // Generate SVG path string
  const pathD = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');

  // Y-axis grid lines (4 lines)
  const yLabels = [];
  for (let i = 0; i <= 4; i++) {
    const val = yMin + (i / 4) * (yMax - yMin);
    const y = height - padding.bottom - (i / 4) * (height - padding.top - padding.bottom);
    yLabels.push({ val, y });
  }

  // X-axis date labels (4 dates)
  const xLabels = [];
  const labelCount = 4;
  for (let i = 0; i < labelCount; i++) {
    const idx = Math.floor((i / (labelCount - 1)) * (n - 1));
    if (points[idx]) {
      xLabels.push(points[idx]);
    }
  }

  return (
    <div className="chart-container">
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg">
        {/* Y Axis Grid Lines & Values */}
        {yLabels.map((l, i) => (
          <g key={i}>
            <line
              x1={padding.left}
              y1={l.y}
              x2={width - padding.right}
              y2={l.y}
              className="chart-grid-line"
            />
            <text
              x={padding.left - 12}
              y={l.y + 3}
              textAnchor="end"
              className="chart-axis-text"
            >
              ${l.val.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
            </text>
          </g>
        ))}

        {/* X Axis Labels */}
        {xLabels.map((l, i) => (
          <g key={i}>
            <line
              x1={l.x}
              y1={height - padding.bottom}
              x2={l.x}
              y2={height - padding.bottom + 5}
              stroke="var(--border-color)"
              strokeWidth="1"
            />
            <text
              x={l.x}
              y={height - padding.bottom + 20}
              textAnchor="middle"
              className="chart-axis-text"
            >
              {l.date}
            </text>
          </g>
        ))}

        {/* Historical Price Path */}
        <path d={pathD} className="chart-line" />

        {/* Prediction dashed connection and accent point */}
        {predictedPoint && points.length > 0 && (
          <g>
            <line
              x1={points[points.length - 1].x}
              y1={points[points.length - 1].y}
              x2={predictedPoint.x}
              y2={predictedPoint.y}
              className="chart-predicted-line"
            />
            <circle
              cx={predictedPoint.x}
              cy={predictedPoint.y}
              r="5.5"
              className="chart-predicted-point"
            />
            <text
              x={predictedPoint.x + 10}
              y={predictedPoint.y + 4}
              textAnchor="start"
              className="chart-axis-text"
              style={{ fill: 'var(--accent-color)', fontWeight: 'bold' }}
            >
              Tomorrow: ${predictedPoint.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
            </text>
          </g>
        )}

        {/* Final historical close dot */}
        {points.length > 0 && (
          <circle
            cx={points[points.length - 1].x}
            cy={points[points.length - 1].y}
            r="4"
            className="chart-point"
          />
        )}
      </svg>
    </div>
  );
}

export default function App() {
  const [ticker, setTicker] = useState('AAPL');
  const [prediction, setPrediction] = useState(null);
  const [history, setHistory] = useState([]);
  const [metrics, setMetrics] = useState(null);
  
  const [loadingPredict, setLoadingPredict] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [loadingMetrics, setLoadingMetrics] = useState(false);
  
  const [error, setError] = useState(null);
  const [warning, setWarning] = useState(null);

  // API base URL - Empty for production (same host serving files) or localhost in dev
  const API_BASE = window.location.hostname === 'localhost' ? 'http://localhost:8000' : '';

  const fetchData = async (selectedTicker) => {
    setLoadingHistory(true);
    setLoadingMetrics(true);
    setError(null);
    setWarning(null);
    setPrediction(null); // Reset prediction when changing asset

    try {
      // 1. Fetch History
      const histRes = await fetch(`${API_BASE}/api/history?ticker=${selectedTicker}&days=90`);
      if (!histRes.ok) {
        const errData = await histRes.json();
        throw new Error(errData.detail || 'Failed to fetch history data');
      }
      const histData = await histRes.json();
      setHistory(histData.history);
      
      if (histData.is_stale) {
        setWarning('Yahoo Finance is currently rate-limited. Serving stale cached data.');
      }

      // 2. Fetch Metrics
      const metRes = await fetch(`${API_BASE}/api/metrics?ticker=${selectedTicker}`);
      if (!metRes.ok) {
        const errData = await metRes.json();
        throw new Error(errData.detail || 'Failed to fetch metrics');
      }
      const metData = await metRes.json();
      setMetrics(metData);

    } catch (e) {
      console.error(e);
      setError(e.message);
      setHistory([]);
      setMetrics(null);
    } finally {
      setLoadingHistory(false);
      setLoadingMetrics(false);
    }
  };

  useEffect(() => {
    fetchData(ticker);
  }, [ticker]);

  const handlePredict = async () => {
    setLoadingPredict(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ ticker }),
      });
      
      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || 'Failed to run prediction');
      }
      
      const predData = await res.json();
      setPrediction(predData);
      
      if (!predData.is_live) {
        setWarning(predData.status_message);
      } else {
        setWarning(null); // Clear warnings if prediction succeeds live
      }
    } catch (e) {
      console.error(e);
      setError(e.message);
      setPrediction(null);
    } finally {
      setLoadingPredict(false);
    }
  };

  return (
    <div>
      <header>
        <h1>Stock Market Analyzer</h1>
        <div className="intro-section">
          <p style={{ color: 'var(--text-muted)', fontSize: '1.1rem' }}>
            A machine learning pipeline exposing Random Forest regression outputs trained on technical indicators.
          </p>
          <div className="links">
            <a href="https://github.com/aaryantewani4-dev/Stock_Market_Analyzer" target="_blank" rel="noreferrer">GitHub Repo</a>
            <span>/</span>
            <a href="https://www.linkedin.com/in/aaryan-tewani-9200702b5/" target="_blank" rel="noreferrer">LinkedIn Profile</a>
          </div>
        </div>
      </header>

      {/* Error & Warning Banners */}
      {error && (
        <div className="error-banner">
          <span>❌ {error}</span>
          <button 
            onClick={() => fetchData(ticker)} 
            style={{ background: 'none', border: 'none', textDecoration: 'underline', cursor: 'pointer', fontFamily: 'var(--font-mono)', fontSize: '0.85rem' }}
          >
            Retry Fetch
          </button>
        </div>
      )}
      
      {warning && (
        <div className="warning-banner">
          ⚠️ <strong>Notice:</strong> {warning}
        </div>
      )}

      {/* Asset Toggle and Predict controls */}
      <div className="control-bar">
        <div className="ticker-selector">
          <button 
            className={`ticker-btn ${ticker === 'AAPL' ? 'active' : ''}`}
            onClick={() => setTicker('AAPL')}
            disabled={loadingHistory || loadingPredict}
          >
            AAPL (Apple)
          </button>
          <button 
            className={`ticker-btn ${ticker === 'BTC-USD' ? 'active' : ''}`}
            onClick={() => setTicker('BTC-USD')}
            disabled={loadingHistory || loadingPredict}
          >
            BTC-USD (Bitcoin)
          </button>
        </div>

        <button 
          className="predict-btn" 
          onClick={handlePredict}
          disabled={loadingHistory || loadingPredict || history.length === 0}
        >
          {loadingPredict ? 'Running ML Inference...' : 'Predict Next Day'}
        </button>
      </div>

      {/* Main Grid Layout */}
      <div className="dashboard-layout">
        {/* Panel 1: Chart (Visualizations) */}
        <div className="panel chart-panel">
          <h3>90-Day Closing Prices</h3>
          {loadingHistory ? (
            <div style={{ height: 250, display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
              Loading historical data...
            </div>
          ) : (
            <MinimalChart history={history} prediction={prediction} />
          )}
        </div>

        {/* Panel 2: Live Prediction Panel */}
        <div className="panel prediction-panel">
          <h3>Prediction Panel</h3>
          <div className="prediction-card">
            <div>
              <span className="prediction-meta">
                {loadingPredict ? 'Inference in progress...' : prediction ? `Inference target: ${prediction.ticker}` : 'No prediction run'}
              </span>
              
              {loadingPredict ? (
                <div className="prediction-loading-container">
                  <div className="prediction-spinner"></div>
                  <span className="prediction-loading-text">Computing feature vectors & running Random Forest regressor...</span>
                </div>
              ) : prediction ? (
                <>
                  <div className="predicted-price">
                    ${prediction.predicted_price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                  </div>
                  <div className={`predicted-return ${prediction.predicted_return_pct >= 0 ? 'positive' : 'negative'}`}>
                    {prediction.predicted_return_pct >= 0 ? '+' : ''}
                    {prediction.predicted_return_pct.toFixed(4)}% Return
                  </div>
                </>
              ) : (
                <div style={{ margin: '2rem 0', fontFamily: 'var(--font-serif)', fontStyle: 'italic', color: 'var(--text-muted)' }}>
                  Select an asset and click "Predict Next Day" to compute feature vectors and execute the model.
                </div>
              )}
            </div>

            <div className="prediction-meta" style={{ borderTop: '1px solid var(--border-color)', paddingTop: '1.2rem', marginTop: '1rem' }}>
              {loadingPredict ? (
                <div>Executing model pipeline...</div>
              ) : prediction ? (
                <>
                  <div>Last Close Price: ${prediction.latest_close_price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
                  <div>Data Date: {prediction.latest_date}</div>
                  <div style={{ fontSize: '0.75rem', marginTop: '0.5rem' }}>
                    Computed: {new Date(prediction.prediction_timestamp).toLocaleTimeString()}
                  </div>
                </>
              ) : (
                <div>Ready for next-day execution.</div>
              )}
            </div>
          </div>
        </div>

        {/* Panel 3: Metrics & Evaluations */}
        <div className="panel performance-panel">
          <h3>Model Performance Summary</h3>
          {loadingMetrics ? (
            <div style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>Loading model evaluations...</div>
          ) : metrics ? (
            <div>
              <p style={{ fontSize: '0.95rem', color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
                Metrics evaluated chronologically on future test sets (80/20 chronological split). Out-of-sample R² scores for asset returns are naturally near 0 or slightly negative; the price metrics are reconstructed using today's actual close.
              </p>
              <table>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Value</th>
                    <th>Interpretation</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Price R²</td>
                    <td className="mono">{metrics.price_metrics.r2.toFixed(4)}</td>
                    <td>Percent of out-of-sample price variance explained by prediction</td>
                  </tr>
                  <tr>
                    <td>Price MAE</td>
                    <td className="mono">${metrics.price_metrics.mae.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                    <td>Average absolute prediction error on daily prices</td>
                  </tr>
                  <tr>
                    <td>Price RMSE</td>
                    <td className="mono">${metrics.price_metrics.rmse.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                    <td>Root mean squared error, penalizing larger deviations</td>
                  </tr>
                  <tr>
                    <td>Error %</td>
                    <td className="mono">{metrics.price_metrics.error_pct.toFixed(2)}%</td>
                    <td>Average prediction error relative to the average price</td>
                  </tr>
                  <tr>
                    <td>Return R²</td>
                    <td className="mono">{metrics.return_metrics.r2.toFixed(4)}</td>
                    <td>Out-of-sample R² score on returns (normal to be near 0)</td>
                  </tr>
                </tbody>
              </table>

              <h3 style={{ marginTop: '2.5rem' }}>Model vs. Naive Baseline</h3>
              <table>
                <thead>
                  <tr>
                    <th>Model Configuration</th>
                    <th>Price MAE</th>
                    <th>Price R²</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Our Random Forest Regressor</td>
                    <td className="mono">${metrics.price_metrics.mae.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                    <td className="mono">{metrics.price_metrics.r2.toFixed(4)}</td>
                  </tr>
                  <tr>
                    <td>Naive Baseline (Tomorrow = Today)</td>
                    <td className="mono">${metrics.baseline_metrics.mae.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                    <td className="mono">{metrics.baseline_metrics.r2.toFixed(4)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>No performance metrics loaded.</div>
          )}
        </div>

        {/* Panel 4: Personal Note */}
        <div className="panel note-panel">
          <h3>A Note on Randomness</h3>
          <div className="first-person-note">
            <p>
              I built this project to analyze the predictability of financial assets. The model uses 15 technical indicators (Moving Average Ratios, RSI, momentum, volatility, and volume dynamics) engineered from Yahoo Finance daily bars.
            </p>
            <p>
              Rather than predicting absolute prices—which causes compound errors and overfits easily—the Random Forest predicts <strong>daily percentage returns</strong>. Price targets are reconstructed using today's actual close price.
            </p>
            <p>
              As seen in the metrics table, the model runs close to the naive "tomorrow = today" baseline (where tomorrow's prediction is just today's price). In fact, the naive model occasionally beats it. This is standard in quantitative finance. Beating a persistence baseline is extremely difficult because financial markets are highly autocorrelated, and daily returns are predominantly noise. The model is presented here honestly, as a warning against overfitting backtests and as a benchmark of real-market random walks.
            </p>
          </div>
        </div>
      </div>

      <footer>
        <div>Stock Market Analyzer - Live Demo</div>
        <div>
          <ul className="tech-list">
            <li>Python</li>
            <li>FastAPI</li>
            <li>scikit-learn</li>
            <li>yfinance</li>
            <li>React 19</li>
            <li>Vite</li>
          </ul>
        </div>
      </footer>
    </div>
  );
}
