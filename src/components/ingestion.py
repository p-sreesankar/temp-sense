import numpy as np
from tabulate import tabulate

def load_data():
        data = np.genfromtxt('data/raw/Data.csv', delimiter=',', skip_header=1)

        has_nan = np.isnan(data).any()
        has_inf = np.isinf(data).any()
        is_clean = np.isfinite(data).all()

        # print(tabulate(data, tablefmt='grid'))

        print(f"shape: {data.shape}\nClean? {is_clean} | Has NaNs? {has_nan} | Has Inf? {has_inf}")
        return data
