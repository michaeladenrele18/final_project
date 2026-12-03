
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def calculate_metrics(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    # Convert inputs into one-dimensional arrays
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    # Calculate mean absolute error
    mae = mean_absolute_error(y_true, y_pred)

    # Calculate mean squared error
    mse = mean_squared_error(y_true, y_pred)

    # Calculate root mean squared error
    rmse = np.sqrt(mse)

    # Calculate coefficient of determination
    r2 = r2_score(y_true, y_pred)

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2)
    }


def predict(model, data_loader, y_scaler, device):
    """Generate predictions in original MW units."""

    # Switch the model to evaluation mode
    model.eval()

    predictions = []
    actual_values = []

    # Disable gradient calculations
    with torch.no_grad():

        for X_batch, y_batch in data_loader:

            # Move inputs to the selected device
            X_batch = X_batch.to(device)

            # Perform forward propagation
            y_pred = model(X_batch)

            # Store predictions and actual values
            predictions.append(y_pred.cpu().numpy())
            actual_values.append(y_batch.cpu().numpy())

    # Combine predictions from all batches
    predictions = np.concatenate(predictions, axis=0)
    actual_values = np.concatenate(actual_values, axis=0)

    # Convert standardized values back to MW
    predictions = y_scaler.inverse_transform(predictions)
    actual_values = y_scaler.inverse_transform(actual_values)

    return actual_values.ravel(), predictions.ravel()


def evaluate_model(model, data_loader, y_scaler, device):
    """Evaluate a trained neural network."""

    # Generate predictions
    y_true, y_pred = predict(
        model,
        data_loader,
        y_scaler,
        device
    )

    # Calculate forecasting metrics
    metrics = calculate_metrics(y_true, y_pred)

    return metrics


def evaluate_baseline(df):
    """Evaluate the 24-hour seasonal naive baseline."""

    # Extract actual electricity demand
    y_true = df["demand_mw"].to_numpy()

    # Predict using demand from 24 hours earlier
    y_pred = df["demand_lag_24h"].to_numpy()

    return calculate_metrics(y_true, y_pred)


def create_predictions_df(
    model,
    data_loader,
    y_scaler,
    device,
    original_df
):
    """Create a dataframe for forecasting visualizations."""

    # Generate predictions in MW
    y_true, y_pred = predict(
        model,
        data_loader,
        y_scaler,
        device
    )

    # Combine timestamps, predictions, and actual values
    predictions_df = pd.DataFrame({
        "timestamp_utc": original_df[
            "timestamp_utc"
        ].to_numpy(),
        "actual_mw": y_true,
        "predicted_mw": y_pred,
        "baseline_mw": original_df[
            "demand_lag_24h"
        ].to_numpy()
    })

    # Calculate prediction residuals
    predictions_df["residual_mw"] = (
        predictions_df["actual_mw"]
        - predictions_df["predicted_mw"]
    )

    return predictions_df


if __name__ == "__main__":

    from .data import prepare_data

    # Test evaluation metrics
    y_true = np.array([100, 200, 300])
    y_pred = np.array([110, 190, 310])

    metrics = calculate_metrics(y_true, y_pred)

    print("\nMETRIC TEST")
    print("-" * 40)

    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    # Verify known metric values
    assert np.isclose(metrics["mae"], 10.0)
    assert np.isclose(metrics["rmse"], 10.0)
    assert np.isclose(metrics["mse"], 100.0)

    # Load the prepared dataset
    data = prepare_data()

    # Evaluate the validation baseline
    baseline = evaluate_baseline(data["val_df"])

    print("\nSEASONAL NAIVE VALIDATION BASELINE")
    print("-" * 40)

    for name, value in baseline.items():
        print(f"{name.upper()}: {value:.4f}")

    print("\nEvaluation tests passed successfully.")
