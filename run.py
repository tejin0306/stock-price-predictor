import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_stock_data
from models import train_and_evaluate_models

def run_forecast(ticker="AAPL", period="2y", forecast_days=15):
    # 1. Download and load data
    try:
        X, y, df = load_stock_data(ticker, period=period)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
        
    # 2. Train and select the best model
    best_model, best_name, metrics = train_and_evaluate_models(X, y)
    
    # 3. Recursive multi-step forecasting for the next 15 trading days
    print(f"\n--- Generating {forecast_days}-Day Forecast for {ticker} ---")
    
    # We will need the last dates to project future business days
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days * 2)
    # Filter to only keep business days (Monday-Friday)
    future_business_days = [d for d in future_dates if d.weekday() < 5][:forecast_days]
    
    # Create copies to keep track of prices for lags/moving averages
    all_prices = list(df['Close'].values)
    last_day_idx = df['Day_Index'].iloc[-1]
    
    predictions = []
    
    for i, date in enumerate(future_business_days):
        # Calculate lag features from all_prices list
        lag_1 = all_prices[-1]
        lag_5 = all_prices[-5]
        
        # Calculate rolling averages
        ma_5 = np.mean(all_prices[-5:])
        ma_20 = np.mean(all_prices[-20:])
        
        # Current time variables
        day_idx = last_day_idx + i + 1
        day_of_week = date.weekday()
        month = date.month
        
        # Build features DataFrame with matching column order
        feat_df = pd.DataFrame([{
            'Day_Index': day_idx,
            'Day_Of_Week': day_of_week,
            'Month': month,
            'MA_5': ma_5,
            'MA_20': ma_20,
            'Close_Lag_1': lag_1,
            'Close_Lag_5': lag_5
        }])
        
        # Predict
        pred = best_model.predict(feat_df)[0]
        predictions.append(pred)
        
        # Append prediction to all_prices list so it is used recursively for subsequent steps
        all_prices.append(pred)
        
    # Print predictions
    print(f"Forecasted Close Prices for {ticker}:")
    for date, pred in zip(future_business_days, predictions):
        print(f"  - {date.strftime('%Y-%m-%d')}: ${pred:.2f}")
        
    # Calculate simple stats for recommendation
    last_close = df['Close'].iloc[-1]
    final_pred = predictions[-1]
    pct_change = ((final_pred - last_close) / last_close) * 100
    
    print("\n--- Market Recommendation ---")
    if pct_change > 2.5:
        rec = "BUY (Bullish Trend projected)"
        color_rec = "green"
    elif pct_change < -2.5:
        rec = "SELL (Bearish Trend projected)"
        color_rec = "red"
    else:
        rec = "HOLD (Neutral Consolidation projected)"
        color_rec = "yellow"
    print(f"Projected price change: {pct_change:+.2f}%")
    print(f"Recommendation: {rec}")
    
    # 4. Generate visualization plot and save to Desktop
    print("\nGenerating prediction analytics visualization...")
    
    # We will display the last 90 trading days for clear visual zoom
    display_limit = 90
    df_recent = df.iloc[-display_limit:]
    
    # Select fitted prices of the best model on recent history
    fitted_recent = best_model.predict(X.iloc[-display_limit:])
    
    plt.figure(figsize=(12, 6.5))
    plt.style.use('dark_background')
    
    # Plot historical
    plt.plot(df_recent.index, df_recent['Close'], color='#38BDF8', label='Actual Price', linewidth=2.5)
    plt.plot(df_recent.index, fitted_recent, color='#38BDF8', alpha=0.4, label=f'{best_name} Fit', linestyle='--')
    
    # Plot forecast
    # Connect last historical date with first forecast date
    connect_dates = [df_recent.index[-1]] + future_business_days
    connect_prices = [df_recent['Close'].iloc[-1]] + predictions
    plt.plot(connect_dates, connect_prices, color='#A855F7', label='15-Day Forecast', linewidth=3)
    plt.scatter(future_business_days, predictions, color='#C084FC', s=35, zorder=5)
    
    # Simulate confidence intervals (expanding standard error of the predictions)
    # Using MSE of the best model (test score approximation)
    best_model_metrics = metrics.get(best_name, {'MSE': 10.0})
    mse = best_model_metrics['MSE']
    std_err = np.sqrt(mse)
    
    # Expanding error bands
    error_scale = [std_err * (i + 1)**0.5 for i in range(forecast_days)]
    upper_band = [p + err for p, err in zip(predictions, error_scale)]
    lower_band = [p - err for p, err in zip(predictions, error_scale)]
    
    # Plot error bands
    plt.fill_between(future_business_days, lower_band, upper_band, 
                     color='#C084FC', alpha=0.12, label='Confidence Interval')
    
    # Title & Labels styling
    plt.title(f'Stock Price Forecast Analytics: {ticker} ({best_name})', fontsize=15, fontweight='bold', pad=15)
    plt.xlabel('Date', fontsize=12, labelpad=10)
    plt.ylabel('Stock Price ($)', fontsize=12, labelpad=10)
    plt.grid(True, color='#ffffff', alpha=0.05)
    
    # Subtitle with recommendation and accuracy info
    plt.figtext(0.13, 0.02, f"Projected change: {pct_change:+.2f}% | Recommendation: {rec}", 
                fontsize=11, color='#A855F7', fontweight='bold')
    
    plt.legend(loc='upper left', framealpha=0.15)
    plt.tight_layout()
    
    # Save path on the user's Desktop
    output_path = "/Users/tejindersingh/Desktop/stock_forecast_chart.png"
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Predictive stock chart saved to: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stock Price Predictor using Regression models.")
    parser.add_argument('--ticker', type=str, default='AAPL', help="Stock ticker symbol (default: AAPL)")
    parser.add_argument('--period', type=str, default='2y', help="Period of historical data (default: 2y)")
    parser.add_argument('--days', type=int, default=15, help="Number of days to forecast (default: 15)")
    args = parser.parse_args()
    
    run_forecast(ticker=args.ticker.upper(), period=args.period, forecast_days=args.days)
