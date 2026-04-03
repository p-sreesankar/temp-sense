# TempSense

TempSense is a modular machine learning project that predicts household appliance energy usage using a from-scratch NumPy linear regression pipeline.

## Elevator Pitch

Built an end-to-end ML workflow for energy prediction with custom preprocessing, feature scaling, vectorized gradient descent training, and evaluation, packaged as a clean, resume-ready repository.

## Problem Statement

Energy usage forecasting is noisy and often skewed, which makes baseline models unstable and hard to interpret.

## Solution

TempSense applies a structured pipeline over the UCI Appliances Energy dataset: data ingestion, cleaning, train/test split, log-target transformation, standardization, model training, and metric evaluation.

## Key Features

- Implements linear regression from scratch with vectorized NumPy operations.
- Uses deterministic data splitting and reusable feature scaling for reproducibility.
- Applies log-target preprocessing and inverse transformation to improve practical error behavior.
- Includes convergence tracking and evaluation metrics (MAE and R2).
- Maintains separation of concerns across ingestion, preprocessing, model, and orchestration layers.

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib and Seaborn (diagnostics and exploration)
- Jupyter Notebook (EDA)

Note: This implementation intentionally uses NumPy fundamentals instead of TensorFlow or Keras to demonstrate core ML math and training mechanics. The same workflow patterns (preprocessing, training, inference, and UI integration readiness) map directly to production deep learning projects, including datasets such as MNIST.

## Architecture and Workflow

1. Ingestion: read CSV data, drop non-numeric date column, apply mean imputation for missing values.
2. Processing: shuffle with a fixed seed, split 80/20, remove known noise features, standardize features.
3. Training: fit custom linear regression with batch gradient descent and bias augmentation.
4. Inference: generate predictions, reverse log transform, evaluate regression quality.
5. Diagnostics: optional feature-signal checks and visualization artifacts in processed outputs.

## Project Structure

```text
TempSense/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- src/
|   |-- components/
|   |-- models/
|   |-- diagnostics.py
|   `-- main.py
|-- .gitignore
|-- requirements.txt
`-- readme.md
```

## Setup and Quick Start

Prerequisites:

- Python 3.10+
- pip

Install and run:

```bash
pip install -r requirements.txt
python src/main.py
```

## Usage Steps

1. Place the dataset in data/raw (the repository already includes sample raw files).
2. Install dependencies from requirements.txt.
3. Run the training and evaluation pipeline with python src/main.py.
4. Review terminal outputs for MAE, R2, and convergence behavior.
5. Optionally run diagnostics with python src/diagnostics.py for feature-signal analysis plots.

## Measurable Outcomes

- Mean Absolute Error (MAE): approximately 44.10 Wh.
- Dataset scale: 19,735 rows from a real-world household energy dataset.
- Optimization: gradient descent converges around approximately 7,000 iterations at learning rate 0.2.
- Usability: one-command execution for reproducible preprocessing, training, and inference.

## Resume-Ready Highlights

- Designed and shipped a modular machine learning pipeline for energy demand prediction using from-scratch linear regression.
- Improved prediction robustness by implementing log-target preprocessing, feature standardization, and noise feature removal.
- Engineered vectorized training and convergence diagnostics to deliver reproducible metrics on a 19k+ row real-world dataset.

## Future Improvements

- Add experiment tracking and structured model versioning.
- Introduce automated tests and CI checks for data validation and regression metrics.
- Provide a lightweight UI integration layer for real-time inference demos.
- Add benchmark implementations in scikit-learn and TensorFlow or Keras for side-by-side comparison.
- Expand with a classification companion project (for example MNIST) to showcase broader model coverage.
