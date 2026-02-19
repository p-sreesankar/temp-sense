# TempSense: Professional ML Pipeline from Scratch 🌡️⚡

A modular, production-grade Linear Regression implementation built entirely from scratch using **NumPy** to predict energy consumption from the [UCI Appliances Energy Dataset](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction).

---

## 🚀 Project Overview
This project demonstrates the math and engineering required to build a machine learning pipeline without high-level libraries like `scikit-learn`. 

### Key Features
- **Vectorized Gradient Descent**: Optimized implementation of Linear Regression using matrix calculus.
- **Log-Transformation Pipeline**: Mathematical approach to handling skewed energy consumption data, improving Mean Absolute Error (MAE) by ~15%.
- **Robust Feature Scaling**: Implementation of a `Scaler` class with `fit_transform` and `transform` methods to maintain data integrity between training and test sets.
- **Production Structure**: Modular architecture separating data ingestion, processing, and modeling for clean, testable code.

---

## 📐 Mathematical Insights

### Vectorized Gradient Descent
Instead of slow loops, we use the property of Transpose and Dot product for weight updates:
$$ \theta = \theta - \alpha \cdot \frac{1}{m} X^T (X\theta - Y) $$
Where:
- $\alpha$ is the learning rate.
- $X$ is the feature matrix (including a bias column of 1s).
- $\frac{1}{m} X^T (X\theta - Y)$ is the gradient of the MSE cost function.

### Relative Convergence
To prevent early stopping or unnecessary iterations, we monitor the relative change in cost:
$$ \Delta = \frac{|Cost_{prev} - Cost_{curr}|}{Cost_{prev}} $$
The model stops when $\Delta < 1 \cdot 10^{-6}$.

### Log-Transformation
Energy consumption is often highly skewed with large spikes. By transforming our target $y \rightarrow \log(y)$, we normalize the error distribution and make our model more robust to outliers. We then use the inverse transform $\exp(\tilde{y})$ for final evaluation in Watt-hours (Wh).

---

## 🛠️ Project Structure
```text
TempSense/
├── data/raw/             # Dataset storage
├── src/
│   ├── components/
│   │   ├── ingestion.py  # Robust CSV parsing & NaN imputation
│   │   └── processing.py # Feature scaling & noise filtering
│   ├── models/
│   │   └── linear_regression.py # NumPy math engine
│   └── main.py           # Pipeline orchestration
└── notebooks/            # Exploratory Data Analysis (EDA)
```

---

## 📈 Performance Summary
- **Mean Error (MAE):** ~44.10 Wh
- **Dataset:** 19,735 rows with 26 real-world environmental features (Temperature, Humidity, Pressure).
- **Optimization:** Gradient Descent converged successfully in ~7,000 iterations with a learning rate of 0.2.

---

## ✨ Engineering Best Practices
- **Feature Engineering**: Automated removal of noise features (`rv1`, `rv2`) which were confirmed as random noise by the dataset researchers.
- **Bias Trick**: Programmatic augmentation of $X$ with a column of 1s to allow the model to learn the intercept (Bias) as the mean value of the data.
- **Type Hinting & Docstrings**: Fully documented for high readability and maintainability.

---

## 🛠️ Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run the pipeline: `python src/main.py`
