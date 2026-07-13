from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def train_and_evaluate_models(X, y):
    """
    Trains and compares Linear Regression, Ridge Regression, and Random Forest Regressor models.
    Applies a chronological split to evaluate time-series prediction accuracy.
    
    Returns:
    - best_model: The re-trained best model on the full dataset
    - best_name: The name of the best model (string)
    - metrics: Dictionary of evaluation metrics for all models
    """
    print("\n--- Training & Evaluating Models ---")
    
    # Chronological split (last 20% of data for testing, since it is a time-series)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Define models to compare
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    metrics = {}
    best_r2 = -float('inf')
    best_name = None
    
    for name, model in models.items():
        # Fit on training set
        model.fit(X_train, y_train)
        
        # Predict on test set
        preds = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        
        metrics[name] = {'MSE': mse, 'R2': r2}
        print(f"{name:25s} -> Test MSE: {mse:8.4f} | Test R²: {r2:8.4f}")
        
        # Select best model based on R-Squared score
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            
    print(f"\n>> Selected Best Model: {best_name} (R² = {best_r2:.4f})")
    
    # Re-train the selected best model on the full dataset (X, y) for optimal forecasting
    print(f"Re-training {best_name} on the full historical dataset...")
    best_model = models[best_name]
    best_model.fit(X, y)
    
    return best_model, best_name, metrics
