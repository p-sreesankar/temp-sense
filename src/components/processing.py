import numpy as np
from typing import Tuple

def split_data(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Shuffles data and splits it into training and testing sets.
    Drops noise columns (rv1, rv2) from the UCI dataset.
    
    Args:
        data (np.ndarray): The raw numerical dataset.
        
    Returns:
        Tuple: (y_train, x_train, y_test, x_test)
    """
    np.random.seed(42)
    np.random.shuffle(data)

    # Calculate split point (80% train, 20% test)
    split_idx = int(0.8 * data.shape[0])

    # Remove the last two columns (rv1, rv2) as they are confirmed random noise
    data = data[:, :-2] 
    
    # Target (y) is the first column 'Appliances'
    y_train = data[:split_idx, 0]
    x_train = data[:split_idx, 1:]

    y_test = data[split_idx:, 0]
    x_test = data[split_idx:, 1:]
    
    print(f"Split complete: {len(y_train)} train, {len(y_test)} test samples.")
    return y_train, x_train, y_test, x_test

class Scaler:
    """Standardizes features by removing the mean and scaling to unit variance."""
    
    def __init__(self):
        self.mean = None
        self.std = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Computes mean/std and transforms the data."""
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        # Prevent division by zero if a feature is constant
        self.std[self.std == 0] = 1
        return (X - self.mean) / self.std

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Applies stored scaling parameters to new data."""
        if self.mean is None or self.std is None:
            raise ValueError("Scaler must be fitted before transform.")
        return (X - self.mean) / self.std