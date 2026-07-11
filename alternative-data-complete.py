"""
Complete Stock Analysis Pipeline
================================
This script implements a complete time series analysis pipeline:
- Data fetching, log returns, volatility, stationarity tests
- Forecasting models (Random Walk and ARIMA) with evaluation
"""

import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# RANDOM WALK BASELINE
# ============================================================

def random_walk_forecast(test_length):
    return np.zeros(test_length)


# ============================================================
# TIME-SERIES TRAIN-TEST SPLIT
# ============================================================

def time_series_split(data, train_ratio=0.8):
    if isinstance(data, pd.Series):
        data = data.values

    split_idx = int(len(data) * train_ratio)
    train_data = data[:split_idx]
    test_data = data[split_idx:]
    return train_data, test_data


# ============================================================
# ARIMA MODELING
# ============================================================

def fit_arima_model(train_data, order=(1, 0, 1)):
    model = ARIMA(train_data, order=order)
    return model.fit()


# ============================================================
# FORECASTING
# ============================================================

def generate_forecasts(model, test_length):
    return model.forecast(steps=test_length)


# ============================================================
# STEP 10: EVALUATION METRICS
# ============================================================

def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    directional_accuracy = np.mean(np.sign(y_true) == np.sign(y_pred))

    return {
        'MAE': mae,
        'RMSE': rmse,
        'Directional_Accuracy': directional_accuracy
    }


# ============================================================
# RESIDUAL DIAGNOSTICS
# ============================================================

def plot_residual_acf(residuals, stock_name, max_lags=30):
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_acf(residuals, lags=max_lags, ax=ax,
             title=f'ACF of Residuals - {stock_name}')
    ax.set_xlabel('Lag')
    ax.set_ylabel('Autocorrelation')
    plt.tight_layout()
    plot_filename = f'acf_residuals_{stock_name.replace(".", "_")}.png'
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved ACF plot: {plot_filename}")


# ============================================================
# FORECASTING PIPELINE
# ============================================================

def run_forecasting_pipeline(df_all):

    df_all = df_all.sort_values(['Stock', 'Date']).reset_index(drop=True)
    results = []

    for stock in df_all['Stock'].unique():
        stock_data = df_all[df_all['Stock'] == stock].copy()
        log_returns = stock_data['log_return'].values

        if len(log_returns) < 50:
            print(f"Skipping {stock}: insufficient data")
            continue

        print(f"\nProcessing {stock}...")

        train_returns, test_returns = time_series_split(log_returns)

        rw_forecasts = random_walk_forecast(len(test_returns))

        try:
            arima_model = fit_arima_model(train_returns)
            arima_forecasts = generate_forecasts(arima_model, len(test_returns))

            rw_metrics = compute_metrics(test_returns, rw_forecasts)
            arima_metrics = compute_metrics(test_returns, arima_forecasts)

            plot_residual_acf(arima_model.resid, stock)

            results.append({
                'Stock': stock,
                'Model': 'Random Walk',
                'MAE': rw_metrics['MAE'],
                'RMSE': rw_metrics['RMSE'],
                'Directional_Accuracy': rw_metrics['Directional_Accuracy']
            })

            results.append({
                'Stock': stock,
                'Model': 'ARIMA(1,0,1)',
                'MAE': arima_metrics['MAE'],
                'RMSE': arima_metrics['RMSE'],
                'Directional_Accuracy': arima_metrics['Directional_Accuracy']
            })

        except Exception as e:
            print(f"  Error fitting ARIMA for {stock}: {e}")

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 80)
    print("STEP 12: RESULTS SUMMARY")
    print("=" * 80)
    print(results_df.to_string(index=False))

    return results_df


# ============================================================
# MAIN EXECUTION
# ============================================================

stocks = [
    'TATAMOTORS.NS',
    'ADANIENT.NS',
    'JSWSTEEL.NS',
    'HINDALCO.NS',
    'ITC.NS',
    'HDFCBANK.NS',
    'HINDUNILVR.NS',
    'TCS.NS'
]

start_date = "2018-01-01"
end_date = "2025-12-31"

data_frames = []
successful_stocks = []

for symbol in stocks:
    try:
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)

        if not isinstance(df, pd.DataFrame) or df.empty or 'Close' not in df.columns:
            print(f"Warning: No valid data for {symbol}")
            continue

        if isinstance(df.columns, pd.MultiIndex):
            close_col = [c for c in df.columns if c[0] == 'Close'][0]
            df = df[[close_col]]
            df.columns = ['Close']
        else:
            df = df[['Close']]

        df = df.reset_index()
        df['Stock'] = symbol

        if df['Close'].notna().any():
            data_frames.append(df)
            successful_stocks.append(symbol)

    except Exception as e:
        print(f"Error downloading {symbol}: {e}")

if not data_frames:
    raise RuntimeError("No data downloaded")

all_data = pd.concat(data_frames, ignore_index=True)
all_data = all_data[['Date', 'Close', 'Stock']]

print("\nSTEP 1: Fetched Data (first 10 rows)")
print(all_data.head(10))


# ============================
# LOG RETURNS
# ============================

all_data = all_data.sort_values(['Stock', 'Date']).reset_index(drop=True)

all_data['log_return'] = all_data.groupby('Stock')['Close'].transform(
    lambda x: np.log(x / x.shift(1))
)

all_data = all_data.dropna(subset=['log_return']).reset_index(drop=True)

print("\nSTEP 2: With Log Returns (first 10 rows)")
print(all_data.head(10))


# ============================
# ROLLING VOLATILITY
# ============================

all_data['volatility_20'] = all_data.groupby('Stock')['log_return'].transform(
    lambda x: x.rolling(window=20, min_periods=20).std()
)

print("\nSTEP 3: With 20-Day Rolling Volatility")
print(all_data[all_data['volatility_20'].notnull()].head(10))


# ============================
# VOLATILITY SUMMARY
# ============================

volatility_summary = (
    all_data.groupby('Stock')['volatility_20']
    .mean()
    .sort_values(ascending=False)
    .reset_index()
    .rename(columns={'volatility_20': 'avg_volatility_20'})
)

print("\nSTEP 4: Average 20-Day Rolling Volatility")
print(volatility_summary)


# ============================
# STATIONARITY TEST
# ============================

print("\nSTEP 5: Augmented Dickey-Fuller (ADF) Tests")
for symbol in successful_stocks:
    stock_data = all_data[all_data['Stock'] == symbol]

    adf_close = adfuller(stock_data['Close'].dropna())
    adf_logret = adfuller(stock_data['log_return'].dropna())

    print(f"\nADF Test for {symbol}:")
    print(f"  Close Price p-value: {adf_close[1]:.4f}")
    print(f"  Log Return  p-value: {adf_logret[1]:.4f}")


# ============================================================
# RUN FORECASTING PIPELINE
# ============================================================

results_summary = run_forecasting_pipeline(all_data)

print("\nPIPELINE COMPLETED")
