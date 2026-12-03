
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import prepare_data
from .model import MLP
from .evaluate import evaluate_model, evaluate_baseline


def set_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Select the available computing device."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def create_optimizer(model, optimizer_name, learning_rate):
    """Create the selected optimization algorithm."""

    optimizer_name = optimizer_name.lower()

    if optimizer_name == "sgd":

        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate
        )

    elif optimizer_name == "momentum":

        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )

    elif optimizer_name == "adam":

        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

    raise ValueError(
        f"Unsupported optimizer: {optimizer_name}"
    )


def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):
    """Train the model for one epoch."""

    # Enable training mode
    model.train()

    total_loss = 0.0
    total_samples = 0

    # Retrieve linear layers for gradient tracking
    linear_layers = model.get_linear_layers()

    gradient_sums = np.zeros(len(linear_layers))

    for X_batch, y_batch in train_loader:

        # Move the batch to the selected device
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Clear gradients from the previous batch
        optimizer.zero_grad()

        # Perform forward propagation
        predictions = model(X_batch)

        # Calculate mean squared error
        loss = criterion(predictions, y_batch)

        # Detect numerical instability
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite training loss detected."
            )

        # Perform backpropagation
        loss.backward()

        # Record weight gradient magnitudes
        for i, layer in enumerate(linear_layers):

            gradient = layer.weight.grad

            if gradient is not None:

                gradient_sums[i] += (
                    gradient.norm(p="fro").item()
                )

        # Update weights and biases
        optimizer.step()

        # Accumulate sample-weighted loss
        batch_size = X_batch.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    # Calculate average epoch loss
    average_loss = total_loss / total_samples

    # Calculate average gradient norm per layer
    average_gradients = (
        gradient_sums / len(train_loader)
    )

    return average_loss, average_gradients


def validate_epoch(model, val_loader, criterion, device):
    """Calculate validation loss."""

    # Enable evaluation mode
    model.eval()

    total_loss = 0.0
    total_samples = 0

    # Disable gradient calculations
    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            # Move data to the selected device
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Generate predictions
            predictions = model(X_batch)

            # Calculate validation loss
            loss = criterion(predictions, y_batch)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite validation loss detected."
                )

            # Accumulate sample-weighted loss
            batch_size = X_batch.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer_name="adam",
    learning_rate=0.001,
    epochs=100,
    device=None,
    verbose=True
):
    """Train a neural network and track its behavior."""

    # Select computing device
    if device is None:
        device = get_device()

    model = model.to(device)

    # Define the training objective
    criterion = nn.MSELoss()

    # Initialize the optimizer
    optimizer = create_optimizer(
        model,
        optimizer_name,
        learning_rate
    )

    # Store training history
    history = []

    # Track the best validation performance
    best_val_loss = float("inf")
    best_model_state = None
    best_epoch = 0

    # Record training start time
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):

        # Train for one epoch
        train_loss, gradients = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # Calculate validation loss
        val_loss = validate_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        # Store epoch results
        epoch_results = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        }

        # Store gradient norms for every layer
        for i, gradient in enumerate(gradients):

            epoch_results[
                f"gradient_layer_{i + 1}"
            ] = float(gradient)

        history.append(epoch_results)

        # Save the best-performing model
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

        # Display training progress
        if verbose and (
            epoch == 1
            or epoch % 10 == 0
            or epoch == epochs
        ):

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f}"
            )

    # Calculate total training time
    training_time = time.perf_counter() - start_time

    # Restore the best validation checkpoint
    model.load_state_dict(best_model_state)

    # Convert training history into a dataframe
    history_df = pd.DataFrame(history)

    return {
        "model": model,
        "history": history_df,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "training_time": training_time,
        "device": device
    }


if __name__ == "__main__":

    # Set reproducible random seeds
    set_seed(42)

    # Select the computing device
    device = get_device()

    print("Using device:", device)

    # Prepare the dataset
    data = prepare_data(
        batch_size=256,
        seed=42
    )

    # Initialize the reference neural network
    model = MLP(
        input_dim=data["input_dim"],
        hidden_layers=(64, 64, 64),
        activation="relu"
    )

    print("Parameters:", model.count_parameters())

    print("\nTRAINING REFERENCE MODEL")
    print("-" * 60)

    # Train for 20 epochs as an initial test
    results = train_model(
        model=model,
        train_loader=data["train_loader"],
        val_loader=data["val_loader"],
        optimizer_name="adam",
        learning_rate=0.001,
        epochs=20,
        device=device
    )

    # Evaluate the trained model
    metrics = evaluate_model(
        results["model"],
        data["val_loader"],
        data["y_scaler"],
        device
    )

    # Evaluate the seasonal naive baseline
    baseline = evaluate_baseline(data["val_df"])

    print("\nVALIDATION PERFORMANCE")
    print("-" * 40)

    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    print("\nBASELINE COMPARISON")
    print("-" * 40)

    print(f"Baseline MAE: {baseline['mae']:.2f} MW")
    print(f"MLP MAE: {metrics['mae']:.2f} MW")

    improvement = (
        (baseline["mae"] - metrics["mae"])
        / baseline["mae"]
    ) * 100

    print(f"MAE improvement: {improvement:.2f}%")

    print("\nTRAINING SUMMARY")
    print("-" * 40)

    print("Best epoch:", results["best_epoch"])

    print(
        "Best validation loss:",
        results["best_val_loss"]
    )

    print(
        f"Training time: "
        f"{results['training_time']:.2f} seconds"
    )

    print("\nGRADIENT HISTORY")
    print("-" * 40)

    print(results["history"].head().to_string(index=False))

    print("\nTraining completed successfully.")
