"""
Objective-wise visualizations for the Indian Air Quality Prediction project.

Run from the project root:
    python objective_visualizations.py

Reads:
    dataset/processed/air_quality_prepared_dataset.csv
    models/best_regression_model.pkl

Saves five PNG charts and a metrics CSV under:
    results/objective_visualizations/

Objective 5 uses the previously obtained evaluation metrics. Update those
values after evaluating any additional regression algorithms.
"""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

ROOT = Path.cwd()
DATA_PATH = ROOT / "dataset" / "processed" / "air_quality_prepared_dataset.csv"
MODEL_PATH = ROOT / "models" / "best_regression_model.pkl"
OUT = ROOT / "results" / "objective_visualizations"
OUT.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}. Run from your project root.")

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
pollutants = [c for c in ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"] if c in df.columns]

print("Dataset shape:", df.shape)
print("Saving charts to:", OUT)

# OBJECTIVE 1: Pollutant distribution across cities
print("\\nObjective 1: pollutant distribution")
if "city_name" not in df.columns or not pollutants:
    print("Skipped: city_name or pollutant columns missing.")
else:
    city_means = df.groupby("city_name")[pollutants].mean(numeric_only=True).sort_index()

    # Compact 2x3 layout: all six pollutants in one figure.
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.flatten()

    for ax, pollutant in zip(axes, pollutants):
        values = city_means[pollutant].dropna().sort_values(ascending=False)
        sns.barplot(x=values.index, y=values.values, ax=ax)
        ax.set_title(pollutant, weight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Mean concentration")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    # Hide unused panels if fewer than six pollutant columns are available.
    for ax in axes[len(pollutants):]:
        ax.set_visible(False)

    fig.suptitle(
        "Objective 1: Average Pollutant Concentrations Across Cities",
        fontsize=14, weight="bold"
    )
    fig.tight_layout()
    fig.savefig(
        OUT / "objective_1_pollutant_distribution.png",
        dpi=250, bbox_inches="tight"
    )
    plt.show()

# OBJECTIVE 2: Daily and monthly temporal variations
print("\\nObjective 2: temporal variations")
if "PM2.5" not in df.columns:
    print("Skipped: PM2.5 column missing.")
else:
    temp = df.dropna(subset=["date", "PM2.5"]).copy()
    temp["month"] = temp["date"].dt.to_period("M").astype(str)
    monthly = temp.groupby("month", as_index=False)["PM2.5"].mean()
    daily = temp.groupby("date")["PM2.5"].mean().rolling(7, min_periods=1).mean().reset_index(name="PM2.5_7day_avg")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    sns.lineplot(data=monthly, x="month", y="PM2.5", marker="o", ax=axes[0])
    axes[0].set_title("Monthly Average PM2.5", weight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Mean PM2.5")
    axes[0].tick_params(axis="x", rotation=35)
    sns.lineplot(data=daily, x="date", y="PM2.5_7day_avg", ax=axes[1])
    axes[1].set_title("Daily PM2.5 Trend (7-day rolling average)", weight="bold")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("PM2.5")
    fig.suptitle("Objective 2: Temporal Variations in Air Pollution",
                 fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "objective_2_temporal_variations.png", dpi=300, bbox_inches="tight")
    plt.show()

# OBJECTIVE 3: strongest feature relationships with next-day PM2.5
print("\nObjective 3: strongest relationships with next-day PM2.5")
candidate_cols = [c for c in [
    "CO", "NO2", "Ozone", "PM10", "PM2.5", "SO2",
    "PM25_lag1", "PM25_lag2", "PM25_lag7",
    "PM25_rolling3", "PM25_rolling7"
] if c in df.columns]

if "target_PM25" not in df.columns or not candidate_cols:
    print("Skipped: target_PM25 or predictor columns missing.")
else:
    correlations = (
        df[candidate_cols + ["target_PM25"]]
        .corr(numeric_only=True)["target_PM25"]
        .drop("target_PM25").dropna()
    )
    top_corr = correlations.loc[
        correlations.abs().nlargest(min(8, len(correlations))).index
    ].sort_values()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(top_corr.index, top_corr.values)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set_xlim(0, min(1.08, max(0.5, top_corr.max() + 0.15)))
    ax.set_title("Objective 3: Strongest Attributes Associated with Next-Day PM2.5",
                 weight="bold", pad=12)
    ax.set_xlabel("Pearson correlation with target_PM25")
    ax.set_ylabel("Attribute")
    fig.text(0.5, 0.01, "Correlation indicates association, not causation.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(OUT / "objective_3_pollutant_relationships.png",
                dpi=250, bbox_inches="tight")
    plt.show()

# OBJECTIVE 4: actual vs predicted next-day PM2.5
print("\nObjective 4: next-day PM2.5 prediction")
if not MODEL_PATH.exists():
    print("Skipped: saved regression model not found:", MODEL_PATH)
else:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    features = artifact["feature_columns"]
    target = artifact["target_column"]

    needed = features + [target, "date", "station_id"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns required for prediction: {missing}")

    reg = df.dropna(subset=[target, "PM25_lag1"]).copy()
    reg = reg.sort_values(["date", "station_id"]).reset_index(drop=True)
    unique_dates = sorted(reg["date"].dropna().unique())
    split_date = unique_dates[int(len(unique_dates) * 0.80)]
    test = reg[reg["date"] >= split_date].copy()

    actual = test[target].astype(float).to_numpy()
    predicted = model.predict(preprocessor.transform(test[features]))

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    # Density plot avoids thousands of overlapping scatter points.
    # Display central 99% range and explicitly report omitted tail points.
    upper = np.percentile(np.concatenate([actual, predicted]), 99)
    visible = (actual <= upper) & (predicted <= upper)
    outside = int((~visible).sum())

    fig, ax = plt.subplots(figsize=(8, 7))
    hb = ax.hexbin(actual[visible], predicted[visible],
                   gridsize=40, mincnt=1, cmap="Blues", bins="log")
    fig.colorbar(hb, ax=ax, label="Observation density (log scale)")
    ax.plot([0, upper], [0, upper], "--", color="darkorange",
            linewidth=2, label="Ideal prediction")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Objective 4: Actual vs Predicted Next-Day PM2.5",
                 weight="bold", pad=12)
    ax.set_xlabel("Actual next-day PM2.5")
    ax.set_ylabel("Predicted next-day PM2.5")
    ax.legend(loc="upper left")
    ax.text(0.98, 0.03,
            f"MAE = {mae:.2f} | RMSE = {rmse:.2f} | R² = {r2:.3f}\n"
            f"Test records: {len(actual):,} | Outside view: {outside:,}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))
    fig.tight_layout()
    fig.savefig(OUT / "objective_4_actual_vs_predicted.png",
                dpi=250, bbox_inches="tight")
    plt.show()
    print(f"Test period starts: {pd.Timestamp(split_date).date()}")
    print(f"Test rows: {len(actual):,}; outside displayed range: {outside:,}")

# OBJECTIVE 5: compact comparison table for all evaluated methods
print("\nObjective 5: regression model comparison")
metrics = pd.DataFrame([
    {"Model": "Persistence baseline", "MAE": 23.0719, "RMSE": 43.7156, "R²": 0.7948},
    {"Model": "Multiple Linear Regression", "MAE": 23.5045, "RMSE": 43.5493, "R²": 0.7964},
    {"Model": "Polynomial Regression", "MAE": 80.5430, "RMSE": 145.0235, "R²": -1.2583},
    {"Model": "Decision Tree", "MAE": 41.2787, "RMSE": 75.1137, "R²": 0.3942},
    {"Model": "Random Forest", "MAE": 29.8666, "RMSE": 58.8340, "R²": 0.6283},
])

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.axis("off")
shown = metrics.copy()
for metric in ["MAE", "RMSE", "R²"]:
    shown[metric] = shown[metric].map(lambda value: f"{value:.4f}")

table = ax.table(cellText=shown.values, colLabels=shown.columns,
                 cellLoc="center", colLoc="center", loc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.7)

best = {"MAE": metrics["MAE"].idxmin(),
        "RMSE": metrics["RMSE"].idxmin(),
        "R²": metrics["R²"].idxmax()}
for col_index, metric in enumerate(["MAE", "RMSE", "R²"], start=1):
    table[(best[metric] + 1, col_index)].set_text_props(weight="bold")

ax.set_title("Objective 5: Regression Model Performance Comparison\nBest result in each metric is bold",
             fontsize=13, weight="bold", pad=18)
fig.text(0.5, 0.03, "MAE / RMSE: lower is better     R²: higher is better",
         ha="center", fontsize=9)
fig.tight_layout(rect=[0, 0.08, 1, 0.92])
fig.savefig(OUT / "objective_5_model_comparison.png",
            dpi=250, bbox_inches="tight")
plt.show()
metrics.to_csv(OUT / "objective_5_model_metrics.csv", index=False)

print("Best MAE: Persistence baseline")
print("Best RMSE and R² among trained ML models: Multiple Linear Regression")

print("\nCompleted. Five objective-wise visualizations saved in:", OUT)
print("Objective 5 metrics are the previous evaluation results; update them")
print("after evaluating any additional regression algorithms.")
