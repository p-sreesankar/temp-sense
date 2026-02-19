import pandas as pd
import numpy as np
import os

def load_data(file_path: str = 'data/raw/energydata_complete.csv') -> np.ndarray:
    """
    Loads the UCI Energy dataset, performs basic cleaning, and handles missing values.
    
    Args:
        file_path (str): Relative path to the CSV file.
        
    Returns:
        np.ndarray: Cleaned numerical dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    # Load data and drop the non-numeric 'date' column
    df = pd.read_csv(file_path).drop(columns=['date'])
    data = df.to_numpy()

    # Simple Mean Imputation for any missing values
    nan_mask = np.isnan(data)
    if nan_mask.any():
        print(f"Warning: Found {np.sum(nan_mask)} NaNs. Applying Mean Imputation...")
        col_means = np.nanmean(data, axis=0)
        col_means = np.nan_to_num(col_means) # Handle cols with all NaNs
        
        inds = np.where(nan_mask)
        data[inds] = np.take(col_means, inds[1])

    print(f"Data Load Success: {data.shape[0]} rows, {data.shape[1]} features.")
    print(f"Data is Clean? {np.isfinite(data).all()}")
    return data

if __name__ == '__main__':
    load_data()