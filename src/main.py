import sys
import os
import numpy as np
from components.processing import Scaler
from components.ingestion import load_data
from components.processing import split_data
from models.linear_regression import LinearRegression

data = load_data()
y_train, x_train, y_test, x_test = split_data(data)

scaler = Scaler()

model = LinearRegression()

def evaluate_model(y_test, y_pred):
    #Mean Absolute Error(Average error in degrees)
    mae = np.mean(np.abs(y_test - y_pred))
    #Mean Squared Error(What my model minimized)
    mse = np.mean((y_test - y_pred)**2)
    # R-Squared (closer to one, the better)
    ss_res = np.sum((y_test - y_pred)**2)
    ss_tot = np.sum((y_test - np.mean(y_test))**2)
    r2 = 1 - (ss_res / ss_tot)

    print(f"Mean Error: {mae:.2f}°C")
    print(f"Accuracy (R2): {r2:.4f}")
    return mae, r2


X_train_scaled = scaler.fit_transform(x_train)
X_test_scaled = scaler.transform(x_test)

model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)
print("Weights (excluding bias):", model.weights[1:])
print("Bias term:", model.weights[0])
print("Average of Y_train:", np.mean(y_train))
evaluate_model(y_test, predictions)