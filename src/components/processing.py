from . import ingestion
import numpy as np
data = ingestion.load_data()

def split_data(data):
    
    np.random.seed(42) # For consistent results
    np.random.shuffle(data)

    split_idx = int(0.8 * data.shape[0])
    
    y_train = data[:split_idx, 0]
    x_train = data[:split_idx, 1:]

    y_test = data[split_idx:, 0]
    x_test = data[split_idx:, 1:]
    
    print(f"Split complete: {len(y_train)} train, {len(y_test)} test samples.")
    return y_train, x_train, y_test, x_test

class Scaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit_transform(self, X):
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        self.std[self.std == 0] = 1
        return (X - self.mean) / self.std

    def transform(self, X):
        return (X - self.mean) / self.std