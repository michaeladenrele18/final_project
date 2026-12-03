
import time

import numpy as np
import pandas as pd
import torch

from .data import prepare_data, ROOT_DIR
from .model import MLP
from .train import train_model, set_seed, get_device
from .evaluate import (
    evaluate_model,
    calculate_metrics,
    create_predictions_df
)


# Global experiment settings
SEEDS = [42, 123, 2026]
EPOCHS = 100
BATCH_SIZE = 256

RESULTS_DIR = ROOT_DIR / "results"


# Define all unique experimental configurations
CONFIGURATIONS = {
    "reference": {
        "hidden_layers": (64, 64, 64),
        "activation": "relu",
        "optimizer": "adam"
    },
    "shallow": {
        "hidden_layers": (64,),
        "activation": "relu",
        "optimizer": "adam"
    },
    "deep": {
        "hidden_layers": (64, 64, 64, 64, 64),
        "activation": "relu",
        "optimizer": "adam"
    },
    "narrow": {
        "hidden_layers": (32, 32, 32),
        "activation": "relu",
        "optimizer": "adam"
    },
    "wide": {
        "hidden_layers": (128, 128, 128),
        "activation": "relu",
        "optimizer": "adam"
    },
    "sigmoid": {
        "hidden_layers": (64, 64, 64),
        "activation": "sigmoid",
        "optimizer": "adam"
    },
    "tanh": {
        "hidden_layers": (64, 64, 64),
        "activation": "tanh",
        "optimizer": "adam"
    },
    "sgd": {
        "hidden_layers": (64, 64, 64),
        "activation": "relu",
        "optimizer": "sgd"
    },
    "momentum": {
        "hidden_layers": (64, 64, 64),
        "activation": "relu",
        "optimizer": "momentum"
    }
}


# Candidate learning rates for each optimizer
LEARNING_RATES = {
    "adam": [0.0001, 0.001, 0.003],
    "sgd": [0.001, 0.01, 0.03],
    "momentum": [0.001, 0.005, 0.01]
}


def create_model(config, input_dim):
    """Construct a model from an experiment configuration."""

    return MLP(
        input_dim=input_dim,
        hidden_layers=config["hidden_layers"],
        activation=config["activation"]
    )


def tune_learning_rates(device):
    """Select learning rates using validation loss."""

    tuning_results = []
    selected_rates = {}

    for optimizer_name, candidates in LEARNING_RATES.items():

        best_loss = float("inf")
        best_rate = None

        print(f"\nTuning {optimizer_name.upper()}")

        for learning_rate in candidates:

            # Reset initialization and batch ordering
            set_seed(42)

            data = prepare_data(
                batch_size=BATCH_SIZE,
                seed=42
            )

            # Use the reference architecture
            model = create_model(
                CONFIGURATIONS["reference"],
                data["input_dim"]
            )

            try:

                results = train_model(
                    model=model,
                    train_loader=data["train_loader"],
                    val_loader=data["val_loader"],
                    optimizer_name=optimizer_name,
                    learning_rate=learning_rate,
                    epochs=20,
                    device=device,
                    verbose=False
                )

                val_loss = results["best_val_loss"]

            except FloatingPointError:

                val_loss = float("inf")

            tuning_results.append({
                "optimizer": optimizer_name,
                "learning_rate": learning_rate,
                "validation_loss": val_loss
            })

            print(
                f"LR: {learning_rate:.4f} | "
                f"Val Loss: {val_loss:.6f}"
            )

            if val_loss < best_loss:

                best_loss = val_loss
                best_rate = learning_rate

        if best_rate is None:
            raise RuntimeError(
                f"No stable learning rate for {optimizer_name}"
            )

        selected_rates[optimizer_name] = best_rate

        print(f"Selected learning rate: {best_rate}")

    pd.DataFrame(tuning_results).to_csv(
        RESULTS_DIR / "learning_rate_tuning.csv",
        index=False
    )

    return selected_rates


def run_experiment(name, config, seed, learning_rate, device):
    """Train and evaluate one experimental configuration."""

    # Reset random seeds
    set_seed(seed)

    # Prepare reproducible training batches
    data = prepare_data(
        batch_size=BATCH_SIZE,
        seed=seed
    )

    # Construct the model
    model = create_model(
        config,
        data["input_dim"]
    )

    # Record model complexity
    parameters = model.count_parameters()

    # Train the neural network
    results = train_model(
        model=model,
        train_loader=data["train_loader"],
        val_loader=data["val_loader"],
        optimizer_name=config["optimizer"],
        learning_rate=learning_rate,
        epochs=EPOCHS,
        device=device,
        verbose=False
    )

    # Evaluate validation performance
    val_metrics = evaluate_model(
        results["model"],
        data["val_loader"],
        data["y_scaler"],
        device
    )

    # Create a unique directory for this run
    run_dir = RESULTS_DIR / "runs" / name / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save training losses and gradient magnitudes
    results["history"].to_csv(
        run_dir / "history.csv",
        index=False
    )

    # Save the best model checkpoint
    torch.save(
        {
            "model_state": {
                key: value.detach().cpu()
                for key, value in
                results["model"].state_dict().items()
            },
            "config": config,
            "input_dim": data["input_dim"],
            "learning_rate": learning_rate,
            "seed": seed
        },
        run_dir / "model.pt"
    )

    # Return the experimental measurements
    return {
        "model": name,
        "seed": seed,
        "depth": len(config["hidden_layers"]),
        "width": config["hidden_layers"][0],
        "activation": config["activation"],
        "optimizer": config["optimizer"],
        "learning_rate": learning_rate,
        "parameters": parameters,
        "best_epoch": results["best_epoch"],
        "best_val_loss": results["best_val_loss"],
        "training_time": results["training_time"],
        "val_mae": val_metrics["mae"],
        "val_rmse": val_metrics["rmse"],
        "val_r2": val_metrics["r2"]
    }


def evaluate_baselines(df):
    """Compare persistence and seasonal naive forecasting."""

    actual = df["demand_mw"].to_numpy()

    baselines = {
        "persistence_1h": df["demand_lag_1h"].to_numpy(),
        "seasonal_naive_24h": df["demand_lag_24h"].to_numpy()
    }

    results = []

    for name, predictions in baselines.items():

        metrics = calculate_metrics(actual, predictions)

        results.append({
            "model": name,
            **metrics
        })

    return pd.DataFrame(results)


def summarize_results(results_df):
    """Calculate mean and standard deviation across seeds."""

    metric_columns = [
        "val_mae",
        "val_rmse",
        "val_r2",
        "best_epoch",
        "best_val_loss",
        "training_time"
    ]

    summary = (
        results_df
        .groupby("model")[metric_columns]
        .agg(["mean", "std"])
    )

    # Flatten multi-level column names
    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    # Add architecture information
    metadata = results_df[
        [
            "model",
            "depth",
            "width",
            "activation",
            "optimizer",
            "learning_rate",
            "parameters"
        ]
    ].drop_duplicates("model")

    summary = summary.merge(metadata, on="model")

    return summary.sort_values("val_rmse_mean")


def evaluate_selected_model(summary, device):
    """Evaluate the selected configuration on the test set."""

    # Select the configuration using validation RMSE
    best_name = summary.iloc[0]["model"]

    config = CONFIGURATIONS[best_name]

    test_results = []

    # Evaluate all three seeds of the selected configuration
    for seed in SEEDS:

        data = prepare_data(
            batch_size=BATCH_SIZE,
            seed=seed
        )

        run_dir = RESULTS_DIR / "runs" / best_name / str(seed)

        checkpoint = torch.load(
            run_dir / "model.pt",
            map_location="cpu",
            weights_only=True
        )

        model = create_model(
            config,
            data["input_dim"]
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        model = model.to(device)

        metrics = evaluate_model(
            model,
            data["test_loader"],
            data["y_scaler"],
            device
        )

        predictions = create_predictions_df(
            model,
            data["test_loader"],
            data["y_scaler"],
            device,
            data["test_df"]
        )

        predictions["persistence_mw"] = (
            data["test_df"]["demand_lag_1h"].to_numpy()
        )

        predictions.to_csv(
            run_dir / "test_predictions.csv",
            index=False
        )

        test_results.append({
            "model": best_name,
            "seed": seed,
            **metrics
        })

    test_df = pd.DataFrame(test_results)

    test_df.to_csv(
        RESULTS_DIR / "test_results.csv",
        index=False
    )

    test_summary = test_df[
        ["mae", "rmse", "r2"]
    ].agg(["mean", "std"])

    test_summary.to_csv(
        RESULTS_DIR / "test_summary.csv"
    )

    print("\nSELECTED MODEL:", best_name)

    print("\nTEST PERFORMANCE")
    print(test_summary.to_string())

    # Evaluate test baselines on identical observations
    test_baselines = evaluate_baselines(data["test_df"])

    test_baselines.to_csv(
        RESULTS_DIR / "test_baselines.csv",
        index=False
    )

    print("\nTEST BASELINES")
    print(test_baselines.to_string(index=False))


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    print("Using device:", device)

    start_time = time.perf_counter()

    # Tune learning rates using validation data
    learning_rates = tune_learning_rates(device)

    # Evaluate validation baselines
    data = prepare_data()

    baselines = evaluate_baselines(data["val_df"])

    baselines.to_csv(
        RESULTS_DIR / "validation_baselines.csv",
        index=False
    )

    print("\nVALIDATION BASELINES")
    print(baselines.to_string(index=False))

    all_results = []

    total_runs = len(CONFIGURATIONS) * len(SEEDS)

    run_number = 0

    # Run every configuration using every seed
    for name, config in CONFIGURATIONS.items():

        learning_rate = learning_rates[config["optimizer"]]

        for seed in SEEDS:

            run_number += 1

            print(
                f"\n[{run_number}/{total_runs}] "
                f"{name.upper()} | Seed {seed}"
            )

            result = run_experiment(
                name,
                config,
                seed,
                learning_rate,
                device
            )

            all_results.append(result)

            print(
                f"MAE: {result['val_mae']:.2f} MW | "
                f"RMSE: {result['val_rmse']:.2f} MW | "
                f"R2: {result['val_r2']:.5f} | "
                f"Time: {result['training_time']:.2f}s"
            )

            # Save results after every completed run
            pd.DataFrame(all_results).to_csv(
                RESULTS_DIR / "experiment_results.csv",
                index=False
            )

    # Summarize experimental results
    results_df = pd.DataFrame(all_results)

    summary = summarize_results(results_df)

    summary.to_csv(
        RESULTS_DIR / "experiment_summary.csv",
        index=False
    )

    # Save individual experiment comparisons
    groups = {
        "architecture": [
            "reference", "shallow", "deep",
            "narrow", "wide"
        ],
        "activation": [
            "reference", "sigmoid", "tanh"
        ],
        "optimization": [
            "reference", "sgd", "momentum"
        ]
    }

    for group, names in groups.items():

        directory = RESULTS_DIR / group
        directory.mkdir(exist_ok=True)

        comparison = summary[
            summary["model"].isin(names)
        ]

        comparison.to_csv(
            directory / "summary.csv",
            index=False
        )

    print("\nFINAL VALIDATION COMPARISON")

    print(
        summary[
            [
                "model",
                "parameters",
                "val_mae_mean",
                "val_rmse_mean",
                "val_r2_mean",
                "training_time_mean"
            ]
        ].to_string(index=False)
    )

    # Evaluate the selected model on held-out data
    evaluate_selected_model(summary, device)

    elapsed = time.perf_counter() - start_time

    print(f"\nTotal runtime: {elapsed / 60:.2f} minutes")
    print("All experiments completed successfully.")


if __name__ == "__main__":
    main()
