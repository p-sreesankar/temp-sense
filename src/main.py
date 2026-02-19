import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from components.processing import Scaler
from components.ingestion import load_data
from components.processing import split_data
from models.linear_regression import LinearRegression

def evaluate_model(y_test, y_pred):
    #Mean Absolute Error(Average error in degrees)
    mae = np.mean(np.abs(y_test - y_pred))
    #Mean Squared Error(What my model minimized)
    mse = np.mean((y_test - y_pred)**2)
    # R-Squared (closer to one, the better)
    ss_res = np.sum((y_test - y_pred)**2)
    ss_tot = np.sum((y_test - np.mean(y_test))**2)
    r2 = 1 - (ss_res / ss_tot)

    print(f"Mean Error: {mae:.2f} Wh")
    print(f"Accuracy (R2): {r2:.4f}")
    return mae, r2

def main():
    # 1. Initialize Components
    scaler = Scaler()
    model = LinearRegression(learning_rate=0.2, iterations=10000)

    # 2. Data Pipeline
    data = load_data()
    y_train, x_train, y_test, x_test = split_data(data)

    # 3. Log Transformation (Target Only)
    y_train_log = np.log1p(y_train)

    # 4. Feature Scaling
    X_train_scaled = scaler.fit_transform(x_train)
    X_test_scaled = scaler.transform(x_test)

    # 5. Training
    model.fit(X_train_scaled, y_train_log)
    
    # 6. Prediction & Inverse Transformation
    log_predictions = model.predict(X_test_scaled)
    predictions = np.expm1(log_predictions)
    
    # 7. Results
    print(f"\nModel Bias: {model.weights[0]:.4f}")
    evaluate_model(y_test, predictions)

if __name__ == '__main__':
    main()