import calendar

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .visualize import RESULTS_DIR, load_test_predictions

OUTPUT_DIR = RESULTS_DIR / "error_analysis"


def calculate_metrics(group):
    """Calculate forecasting errors for a group."""

    return pd.Series({
        "MAE": group["absolute_error"].mean(),
        "RMSE": np.sqrt(group["squared_error"].mean()),
        "Bias": group["error"].mean(),
        "MAPE": group["percentage_error"].mean(),
        "Observations": len(group)
    })


def plot_errors(summary, labels, period, xlabel, filename, model, upper_limit):
    """Plot MAE and RMSE for each time group."""

    x = np.arange(len(summary))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))

    mae_bars = ax.bar(
        x - width / 2,
        summary["MAE"],
        width,
        label="MAE",
        color="steelblue"
    )

    rmse_bars = ax.bar(
        x + width / 2,
        summary["RMSE"],
        width,
        label="RMSE",
        color="darkorange"
    )

    for metric, bars in [("MAE", mae_bars), ("RMSE", rmse_bars)]:
        peak = int(summary[metric].argmax())
        bar = bars[peak]
        ax.annotate(
            f"{bar.get_height():,.0f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(-5 if metric == "MAE" and period == "Hour" else 0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=bar.get_facecolor(),
        )

    ax.set_xticks(x, labels, rotation=45 if period == "Hour" else 0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Forecasting Error (MW)")
    ax.set_ylim(0, upper_limit)
    fig.suptitle(f"2025 Forecast Error by {period}", fontweight="bold")
    ax.set_title(f"{model.capitalize()} neural network · Central Time · Test set", fontsize=11)
    ax.legend(loc="upper right", ncol=2)
    ax.set_axisbelow(True)
    ax.grid(False, axis="x")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=300
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf"
    )

    plt.close(fig)


def main():

    df, model = load_test_predictions()

    # Convert UTC timestamps to Central Time
    df["timestamp"] = df["timestamp_utc"].dt.tz_convert("America/Chicago")
    df = df.loc[df["timestamp"].dt.year == 2025].copy()

    # Extract hour and month
    df["hour"] = df["timestamp"].dt.hour
    df["month"] = df["timestamp"].dt.month

    # Calculate individual prediction errors
    df["error"] = (
        df["predicted_mw"] - df["actual_mw"]
    )

    df["absolute_error"] = df["error"].abs()

    df["squared_error"] = df["error"] ** 2

    df["percentage_error"] = (
        df["absolute_error"]
        / df["actual_mw"].abs().replace(0, np.nan)
    ) * 100

    # Group errors by hour
    hourly = df.groupby("hour")[
        ["error", "absolute_error",
         "squared_error", "percentage_error"]
    ].apply(calculate_metrics)

    # Group errors by month
    monthly = df.groupby("month")[
        ["error", "absolute_error",
         "squared_error", "percentage_error"]
    ].apply(calculate_metrics)

    # Save numerical results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(OUTPUT_DIR / "hourly_errors.csv")
    monthly.to_csv(OUTPUT_DIR / "monthly_errors.csv")

    # Display hourly results
    print("\nERROR BY HOUR")
    print(hourly.round(2).to_string())

    # Display monthly results
    print("\nERROR BY MONTH")
    print(monthly.round(2).to_string())

    # Identify the five most difficult hours
    print("\nWORST FIVE HOURS BY RMSE")
    print(
        hourly.nlargest(5, "RMSE")
        .round(2).to_string()
    )

    # Identify the three most difficult months
    print("\nWORST THREE MONTHS BY RMSE")
    print(
        monthly.nlargest(3, "RMSE")
        .round(2).to_string()
    )

    # Create hour labels
    hour_labels = [
        f"{hour:02d}:00"
        for hour in hourly.index
    ]

    # Create month labels
    month_labels = [
        calendar.month_abbr[month]
        for month in monthly.index
    ]

    upper_limit = 1.25 * max(hourly["RMSE"].max(), monthly["RMSE"].max())

    plot_errors(
        hourly,
        hour_labels,
        "Hour",
        "Hour of Day",
        "error_by_hour",
        model,
        upper_limit,
    )

    plot_errors(
        monthly,
        month_labels,
        "Month",
        "Month",
        "error_by_month",
        model,
        upper_limit,
    )


if __name__ == "__main__":
    main()
