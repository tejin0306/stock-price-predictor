import yfinance as yf
import pandas as pd
import numpy as np

def load_stock_data(ticker, period="2y"):
    """
    Downloads historical stock data using yfinance and engineers features.
    
    Parameters:
    - ticker: Ticker symbol (e.g., 'AAPL', 'MSFT')
    - period: Period of data to fetch (default: '2y' for 2 years)
    
    Returns:
    - X: Pandas DataFrame of features
    - y: Pandas Series of target values (Close prices)
    - df_clean: Cleaned raw historical data DataFrame
    """
    print(f"Downloading historical data for '{ticker}' (period={period})...")
    ticker_data = yf.Ticker(ticker)
    df = ticker_data.history(period=period)
    
    if df.empty:
        raise ValueError(f"No stock data found for ticker '{ticker}'. Please check the symbol and internet connection.")
        
    print(f"Downloaded {len(df)} days of historical data.")
    
    # Preprocessing
    df = df.sort_index()
    
    # Feature Engineering
    df['Day_Index'] = np.arange(len(df))
    df['Day_Of_Week'] = df.index.dayofweek
    df['Month'] = df.index.month
    
    # Rolling averages to capture momentum
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    
    # Lag features
    df['Close_Lag_1'] = df['Close'].shift(1)
    df['Close_Lag_5'] = df['Close'].shift(5)
    
    # Clean NaN values arising from shift and rolling
    df_clean = df.dropna().copy()
    
    # Features (X) and Target (y)
    feature_cols = ['Day_Index', 'Day_Of_Week', 'Month', 'MA_5', 'MA_20', 'Close_Lag_1', 'Close_Lag_5']
    X = df_clean[feature_cols]
    y = df_clean['Close']
    
    return X, y, df_clean
