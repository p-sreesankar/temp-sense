import numpy as np

class LinearRegression:
    """
    Linear Regression model implemented from scratch using Vectorized Gradient Descent.
    """
    def __init__(self, learning_rate: float = 0.01, iterations: int = 1000):
        self.lr = learning_rate
        self.iters = iterations
        self.weights = None

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Adds a column of ones to X for the bias term calculation."""
        return np.insert(X, 0, 1, axis=1)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        """
        Trains the model using Batch Gradient Descent.
        
        Args:
            X (np.ndarray): Training features.
            Y (np.ndarray): Target values.
        """
        X = self._add_bias(X)
        self.weights = np.zeros(X.shape[1])
        previous_cost = None

        for i in range(self.iters):
            # Prediction
            y_hat = np.dot(X, self.weights)
            
            # Gradient Calculation (Vectorized)
            error = y_hat - Y
            dw = (1 / X.shape[0]) * np.dot(X.T, error)
            
            # Weight Update
            self.weights -= self.lr * dw
            
            # Optimization Tracking
            if i % 1000 == 0:
                cost = (1 / (2 * X.shape[0])) * np.sum(np.square(error))
                print(f"Iteration {i}: Cost {cost}")
                
                # Relative Convergence check
                if previous_cost is not None:
                    delta = (previous_cost - cost) / previous_cost
                    if 0 <= delta < 1e-6:
                        print(f"Converged at iteration {i}")
                        break
                previous_cost = cost

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generates predictions using the learned weights."""
        X = self._add_bias(X)
        return np.dot(X, self.weights)
        
