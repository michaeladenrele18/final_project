
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .data import ROOT_DIR


# Define result directories
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SEEDS = [42, 123, 2026]

# Configure publication-quality figures
plt.rcParams.update({
    "figure.figsize": (9, 5),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# Human-readable model names
MODEL_LABELS = {
    "reference": "Reference",
    "shallow": "Shallow",
    "deep": "Deep",
    "narrow": "Narrow",
    "wide": "Wide",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "sgd": "SGD",
    "momentum": "Momentum"
}


def save_figure(fig, filename):
    """Save a figure in PNG and PDF formats."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{filename}.png",
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def load_history(model_name):
    """Load training histories for all random seeds."""

    histories = []

    for seed in SEEDS:

        path = (
            RESULTS_DIR / "runs"
            / model_name / str(seed)
            / "history.csv"
        )

        history = pd.read_csv(path)

        history["seed"] = seed

        histories.append(history)

    return pd.concat(histories, ignore_index=True)


def plot_metric_comparison(
    summary,
    models,
    title,
    filename,
    labels=None
):
    """Compare validation RMSE with standard deviations."""

    selected = (
        summary.set_index("model")
        .loc[models]
        .reset_index()
    )

    if labels is None:
        labels = [MODEL_LABELS[m] for m in models]

    means = selected["val_rmse_mean"].to_numpy()
    stds = selected["val_rmse_std"].to_numpy()

    fig, ax = plt.subplots()

    bars = ax.bar(
        labels,
        means,
        yerr=stds,
        capsize=5,
        color="steelblue",
        alpha=0.85
    )

    for bar, mean, std in zip(bars, means, stds):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std,
            f"{mean:.1f}",
            ha="center",
            va="bottom"
        )

    ax.set_ylabel("Validation RMSE (MW)")
    ax.set_title(title)
    ax.set_ylim(0, max(means + stds) * 1.18)

    save_figure(fig, filename)


def plot_convergence(
    models,
    title,
    filename,
    labels=None
):
    """Compare mean validation loss across epochs."""

    fig, ax = plt.subplots()

    if labels is None:
        labels = [MODEL_LABELS[m] for m in models]

    for model_name, label in zip(models, labels):

        history = load_history(model_name)

        stats = (
            history.groupby("epoch")["val_loss"]
            .agg(["mean", "std"])
        )

        epochs = stats.index.to_numpy()
        mean = stats["mean"].to_numpy()
        std = stats["std"].to_numpy()

        line, = ax.plot(
            epochs,
            mean,
            label=label,
            linewidth=2
        )

        ax.fill_between(
            epochs,
            np.maximum(mean - std, 1e-10),
            mean + std,
            color=line.get_color(),
            alpha=0.12
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE (standardized)")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.legend()

    save_figure(fig, filename)


def plot_model_complexity(summary):
    """Compare parameter count against forecasting error."""

    models = [
        "shallow",
        "narrow",
        "reference",
        "deep",
        "wide"
    ]

    selected = (
        summary.set_index("model")
        .loc[models]
        .reset_index()
    )

    fig, ax = plt.subplots()

    ax.errorbar(
        selected["parameters"],
        selected["val_rmse_mean"],
        yerr=selected["val_rmse_std"],
        fmt="o",
        markersize=8,
        capsize=5,
        color="steelblue"
    )

    for _, row in selected.iterrows():

        ax.annotate(
            MODEL_LABELS[row["model"]],
            (
                row["parameters"],
                row["val_rmse_mean"]
            ),
            xytext=(7, 7),
            textcoords="offset points"
        )

    ax.set_xscale("log")
    ax.set_xlabel("Trainable Parameters")
    ax.set_ylabel("Validation RMSE (MW)")
    ax.set_title("Model Complexity vs. Forecasting Error")

    ax.margins(0.15)

    save_figure(fig, "model_complexity")


def plot_gradient_propagation():
    """Compare gradient magnitudes across network layers."""

    models = {
        "reference": "ReLU",
        "sigmoid": "Sigmoid",
        "tanh": "Tanh"
    }

    fig, ax = plt.subplots()

    for model_name, label in models.items():

        history = load_history(model_name)

        # Examine early training behavior
        history = history[history["epoch"] <= 10]

        gradient_columns = [
            column for column in history.columns
            if column.startswith("gradient_layer_")
        ]

        # Average over epochs and random seeds
        gradients = (
            history[gradient_columns]
            .mean()
            .to_numpy()
        )

        layers = np.arange(1, len(gradients) + 1)

        ax.plot(
            layers,
            gradients,
            marker="o",
            linewidth=2,
            label=label
        )

    ax.set_xticks([1, 2, 3, 4])

    ax.set_xticklabels([
        "Hidden 1",
        "Hidden 2",
        "Hidden 3",
        "Output"
    ])

    ax.set_yscale("log")
    ax.set_ylabel("Mean Weight Gradient Norm")
    ax.set_title("Gradient Propagation: First 10 Epochs")
    ax.legend()

    save_figure(fig, "gradient_propagation")


def plot_gradient_history():
    """Compare first-layer gradients throughout training."""

    models = {
        "reference": "ReLU",
        "sigmoid": "Sigmoid",
        "tanh": "Tanh"
    }

    fig, ax = plt.subplots()

    for model_name, label in models.items():

        history = load_history(model_name)

        gradients = (
            history.groupby("epoch")["gradient_layer_1"]
            .mean()
        )

        ax.plot(
            gradients.index,
            gradients.values,
            label=label,
            linewidth=2
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("First-Layer Gradient Norm")
    ax.set_yscale("log")
    ax.set_title("First-Layer Gradient Evolution")
    ax.legend()

    save_figure(fig, "gradient_history")


def plot_training_time(summary):
    """Compare training time across architectures."""

    models = [
        "shallow",
        "narrow",
        "reference",
        "deep",
        "wide"
    ]

    selected = (
        summary.set_index("model")
        .loc[models]
        .reset_index()
    )

    fig, ax = plt.subplots()

    ax.bar(
        [MODEL_LABELS[m] for m in models],
        selected["training_time_mean"],
        yerr=selected["training_time_std"],
        capsize=5,
        color="steelblue"
    )

    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Training Time by Architecture")

    save_figure(fig, "training_time")


def load_test_predictions():
    """Load predictions from the selected model."""

    summary = pd.read_csv(
        RESULTS_DIR / "experiment_summary.csv"
    )

    # Identify the best validation configuration
    best_model = summary.sort_values(
        "val_rmse_mean"
    ).iloc[0]["model"]

    # Use a fixed seed for representative figures
    seed = 42

    path = (
        RESULTS_DIR / "runs"
        / best_model / str(seed)
        / "test_predictions.csv"
    )

    predictions = pd.read_csv(path)

    predictions["timestamp_utc"] = pd.to_datetime(
        predictions["timestamp_utc"],
        utc=True
    )

    predictions = predictions.sort_values(
        "timestamp_utc"
    )

    return predictions, best_model


def plot_actual_vs_predicted(predictions):
    """Plot the first seven calendar days of test forecasts."""

    start = predictions["timestamp_utc"].min()

    end = start + pd.Timedelta(days=7)

    selected = predictions[
        predictions["timestamp_utc"] < end
    ]

    # Preserve gaps instead of connecting missing hours
    selected = (
        selected.set_index("timestamp_utc")
        .asfreq("h")
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        selected.index,
        selected["actual_mw"],
        label="Actual Demand",
        linewidth=2,
        color="black"
    )

    ax.plot(
        selected.index,
        selected["predicted_mw"],
        label="Neural Network",
        linewidth=1.8,
        color="steelblue",
        linestyle="--"
    )

    ax.plot(
        selected.index,
        selected["persistence_mw"],
        label="Persistence Baseline",
        linewidth=1.2,
        color="gray",
        alpha=0.7
    )

    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Electricity Demand (MW)")
    ax.set_title("One-Hour-Ahead Electricity Demand Forecast")
    ax.legend()

    fig.autofmt_xdate()

    save_figure(fig, "actual_vs_predicted")


def plot_prediction_scatter(predictions):
    """Compare actual and predicted electricity demand."""

    actual = predictions["actual_mw"]
    predicted = predictions["predicted_mw"]

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        actual,
        predicted,
        s=10,
        alpha=0.2,
        color="steelblue"
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="black",
        label="Perfect Prediction"
    )

    ax.set_xlim(minimum, maximum)
    ax.set_ylim(minimum, maximum)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Actual Demand (MW)")
    ax.set_ylabel("Predicted Demand (MW)")
    ax.set_title("Actual vs. Predicted Electricity Demand")
    ax.legend()

    save_figure(fig, "prediction_scatter")


def plot_residual_distribution(predictions):
    """Examine the distribution of prediction errors."""

    residuals = predictions["residual_mw"]

    fig, ax = plt.subplots()

    ax.hist(
        residuals,
        bins=60,
        color="steelblue",
        edgecolor="white",
        alpha=0.85
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        label="Zero Error"
    )

    ax.axvline(
        residuals.mean(),
        color="darkorange",
        linewidth=2,
        label=f"Mean Error: {residuals.mean():.1f} MW"
    )

    ax.set_xlabel("Residual (Actual - Predicted) [MW]")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Forecasting Residuals")
    ax.legend()

    save_figure(fig, "residual_distribution")


def plot_baseline_comparison():
    """Compare test performance against both baselines."""

    baselines = pd.read_csv(
        RESULTS_DIR / "test_baselines.csv"
    )

    test_results = pd.read_csv(
        RESULTS_DIR / "test_results.csv"
    )

    names = [
        "Persistence",
        "Seasonal Naive",
        "Neural Network"
    ]

    mae = [
        baselines.loc[
            baselines["model"] == "persistence_1h",
            "mae"
        ].iloc[0],

        baselines.loc[
            baselines["model"] == "seasonal_naive_24h",
            "mae"
        ].iloc[0],

        test_results["mae"].mean()
    ]

    rmse = [
        baselines.loc[
            baselines["model"] == "persistence_1h",
            "rmse"
        ].iloc[0],

        baselines.loc[
            baselines["model"] == "seasonal_naive_24h",
            "rmse"
        ].iloc[0],

        test_results["rmse"].mean()
    ]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots()

    ax.bar(
        x - width / 2,
        mae,
        width,
        label="MAE",
        color="steelblue"
    )

    ax.bar(
        x + width / 2,
        rmse,
        width,
        label="RMSE",
        color="darkorange"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Forecasting Error (MW)")
    ax.set_title("Test Performance Against Baselines")
    ax.legend()

    save_figure(fig, "baseline_comparison")


def main():

    summary = pd.read_csv(
        RESULTS_DIR / "experiment_summary.csv"
    )

    architecture_models = [
        "shallow",
        "narrow",
        "reference",
        "deep",
        "wide"
    ]

    activation_models = [
        "reference",
        "sigmoid",
        "tanh"
    ]

    optimizer_models = [
        "sgd",
        "momentum",
        "reference"
    ]

    # Experiment 1: Architecture
    plot_metric_comparison(
        summary,
        architecture_models,
        "Effect of Network Architecture",
        "architecture_comparison"
    )

    plot_convergence(
        architecture_models,
        "Architecture Convergence Comparison",
        "architecture_convergence"
    )

    plot_model_complexity(summary)
    plot_training_time(summary)

    # Experiment 2: Activation functions
    plot_metric_comparison(
        summary,
        activation_models,
        "Effect of Activation Functions",
        "activation_comparison",
        labels=["ReLU", "Sigmoid", "Tanh"]
    )

    plot_convergence(
        activation_models,
        "Activation Function Convergence",
        "activation_convergence",
        labels=["ReLU", "Sigmoid", "Tanh"]
    )

    plot_gradient_propagation()
    plot_gradient_history()

    # Experiment 3: Optimization algorithms
    plot_metric_comparison(
        summary,
        optimizer_models,
        "Effect of Optimization Algorithms",
        "optimizer_comparison",
        labels=["SGD", "Momentum", "Adam"]
    )

    plot_convergence(
        optimizer_models,
        "Optimizer Convergence Comparison",
        "optimizer_convergence",
        labels=["SGD", "Momentum", "Adam"]
    )

    # Final test performance
    predictions, best_model = load_test_predictions()

    print(f"\nSelected model: {best_model}")

    plot_actual_vs_predicted(predictions)
    plot_prediction_scatter(predictions)
    plot_residual_distribution(predictions)
    plot_baseline_comparison()

    print("\nAll visualizations generated successfully.")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
