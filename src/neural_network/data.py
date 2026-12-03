
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader


# Resolve the project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Path to the existing feature dataset
DATA_PATH = ROOT_DIR / "data/processed/feature_dataset.csv"

TARGET_COLUMN = "demand_mw"

# Columns that should not be used as input features
EXCLUDE_COLUMNS = [
    "timestamp_utc",
    "demand_mw",
    "split"
]


def load_data():
    """Load and prepare the forecasting dataset."""

    df = pd.read_csv(DATA_PATH)

    # Convert timestamps to datetime
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    )

    # Sort observations chronologically
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    # Ensure timestamps are unique
    if df["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    # Identify weather features
    cities = [
        "kc_", "wichita_", "oklahoma_",
        "omaha_", "fargo_"
    ]

    weather_columns = [
        col for col in df.columns
        if col.startswith(tuple(cities))
    ]

    # Create a separate weather dataframe
    weather = df[
        ["timestamp_utc"] + weather_columns
    ].copy()

    # Match previous-hour weather to the forecast target
    weather["timestamp_utc"] += pd.Timedelta(hours=1)

    # Remove current-hour weather observations
    df = df.drop(columns=weather_columns)

    # Merge previous-hour weather observations
    df = df.merge(
        weather,
        on="timestamp_utc",
        how="left",
        validate="one_to_one"
    )

    # Remove observations without previous-hour weather
    df = df.dropna().reset_index(drop=True)

    return df


def split_data(df):
    """Split the dataset chronologically."""

    years = df["timestamp_utc"].dt.year

    train = df[years.between(2020, 2023)].copy()
    val = df[years == 2024].copy()
    test = df[years == 2025].copy()

    return train, val, test


def prepare_data(batch_size=256, seed=42):
    """Scale data and create PyTorch DataLoaders."""

    # Load and split the dataset
    df = load_data()
    train, val, test = split_data(df)

    # Identify input features
    feature_columns = [
        col for col in df.columns
        if col not in EXCLUDE_COLUMNS
    ]

    # Separate features and targets
    X_train = train[feature_columns].to_numpy()
    X_val = val[feature_columns].to_numpy()
    X_test = test[feature_columns].to_numpy()

    y_train = train[[TARGET_COLUMN]].to_numpy()
    y_val = val[[TARGET_COLUMN]].to_numpy()
    y_test = test[[TARGET_COLUMN]].to_numpy()

    # Initialize feature and target scalers
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()

    # Fit scalers using training data only
    X_train = X_scaler.fit_transform(X_train)
    y_train = y_scaler.fit_transform(y_train)

    # Transform validation and testing data
    X_val = X_scaler.transform(X_val)
    X_test = X_scaler.transform(X_test)

    y_val = y_scaler.transform(y_val)
    y_test = y_scaler.transform(y_test)

    # Convert NumPy arrays to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    # Create PyTorch datasets
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    # Create a reproducible random generator
    generator = torch.Generator().manual_seed(seed)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Return everything needed for training and evaluation
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "X_scaler": X_scaler,
        "y_scaler": y_scaler,
        "feature_columns": feature_columns,
        "input_dim": len(feature_columns),
        "train_df": train,
        "val_df": val,
        "test_df": test
    }


if __name__ == "__main__":

    data = prepare_data()

    print("\nDATASET SUMMARY")
    print("-" * 40)

    print("Input features:", data["input_dim"])
    print("Training samples:", len(data["train_df"]))
    print("Validation samples:", len(data["val_df"]))
    print("Testing samples:", len(data["test_df"]))

    print("\nDATALOADER SUMMARY")
    print("-" * 40)

    print("Training batches:", len(data["train_loader"]))
    print("Validation batches:", len(data["val_loader"]))
    print("Testing batches:", len(data["test_loader"]))

    # Inspect the first training batch
    X_batch, y_batch = next(iter(data["train_loader"]))

    print("\nBATCH DIMENSIONS")
    print("-" * 40)

    print("X shape:", X_batch.shape)
    print("y shape:", y_batch.shape)

    print("\nFEATURE STANDARDIZATION")
    print("-" * 40)

    X_train = data["train_loader"].dataset.tensors[0]

    print("Feature means:")
    print(X_train.mean(dim=0).numpy().round(4))

    print("\nFeature standard deviations:")
    print(
        X_train.std(dim=0, unbiased=False)
        .numpy().round(4)
    )

    print("\nData preparation completed successfully.")
