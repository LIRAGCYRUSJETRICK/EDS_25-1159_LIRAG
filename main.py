# =============================================================
#  BIO-03: Wearable Thermal Calibration Pipeline
#  Topic  : Smartwatch Temperature Monitoring (Infant Wearable)
#  Filter : July 1, 2025 only
#  Course : Computer Programming 1
# =============================================================

# ── LIBRARIES ─────────────────────────────────────────────────
import pandas as pd          # for reading and working with the CSV table
import numpy as np            # for math (mean, std, etc.)
import matplotlib.pyplot as plt                        # for static graphs
import matplotlib.animation as animation               # for animated graphs
from scipy import stats                                # for skewness & correlation
import warnings
warnings.filterwarnings("ignore")

# ==============================================================
# STEP 1 ── DATA INGESTION
#   Read the raw CSV file from disk.
#   If the file is missing, we catch the error and stop nicely.
# ==============================================================

def load_data(filepath: str) -> pd.DataFrame:
    """
    Reads the CSV file and returns a DataFrame.
    A DataFrame is like an Excel table inside Python.
    """
    try:
        df = pd.read_csv(filepath)
        print(f"[✔] Loaded  →  {len(df):,} rows  |  {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"[✘] ERROR: Could not find file → {filepath}")
        raise


# ==============================================================
# STEP 2 ── UNIQUE FILTER  (July 1, 2025 only)
#   This is our programmatic filter that makes our data slice
#   unique as required by the project rubric.
# ==============================================================

def apply_unique_filter(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts the timestamp column to a proper datetime object,
    then keeps only rows from July 1, 2025.
    """
    try:
        # Turn the text "2025-07-01 00:00:00" into a real date Python understands
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        # Keep only rows where the DATE part equals July 1, 2025
        target_date = pd.Timestamp("2025-07-01").date()
        filtered = df[df["timestamp"].dt.date == target_date].copy()

        print(f"[✔] Filter applied  →  {len(filtered):,} rows kept (July 1, 2025 only)")
        return filtered

    except Exception as e:
        print(f"[✘] ERROR during filtering: {e}")
        raise


# ==============================================================
# STEP 3 ── DATA CLEANING
#   Fix three common problems:
#     A) Missing (null / NaN) values
#     B) Duplicate rows
#     C) Wrong data types  (already handled above, but we verify)
# ==============================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the filtered dataset so our analysis is accurate.
    Returns the cleaned DataFrame and saves it to a CSV.
    """
    original_len = len(df)

    # ── A) Handle missing values ──────────────────────────────
    missing_before = df.isnull().sum().sum()   # count all empty cells

    if missing_before > 0:
        # Fill numeric gaps with the column average (a safe default)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        print(f"[✔] Missing values filled  →  {missing_before} cells patched")
    else:
        print(f"[✔] No missing values found")

    # ── B) Remove duplicate rows ──────────────────────────────
    df.drop_duplicates(inplace=True)
    dupes_removed = original_len - len(df)
    print(f"[✔] Duplicates removed  →  {dupes_removed} rows dropped")

    # ── C) Verify data types ──────────────────────────────────
    #   (timestamp is already datetime from Step 2)
    temp_cols = [
        "sensor_1_temp_C", "sensor_2_temp_C",
        "sensor_3_temp_C", "sensor_4_temp_C",
        "ambient_temp_C",  "true_body_temp_C"
    ]
    for col in temp_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"[✔] Data types verified  →  all temperature columns are float")
    print(f"[✔] Clean dataset size  →  {len(df):,} rows")

    # Save the cleaned data
    df.to_csv("dataset_cleaned.csv", index=False)
    print("[✔] Saved  →  dataset_cleaned.csv")

    return df


# ==============================================================
# STEP 4 ── STATISTICAL ANALYSIS  (using NumPy)
#   We analyze the sensor temperatures and compare them to the
#   true body temperature to evaluate wearable calibration.
# ==============================================================

def analyze_data(df: pd.DataFrame) -> dict:
    """
    Computes all required statistics using NumPy.
    Returns a dictionary of results for use in the paper.
    """

    # The four wearable sensors we want to study
    sensor_cols = [
        "sensor_1_temp_C", "sensor_2_temp_C",
        "sensor_3_temp_C", "sensor_4_temp_C"
    ]

    print("\n" + "="*60)
    print("  STATISTICAL ANALYSIS RESULTS")
    print("="*60)

    results = {}

    for col in sensor_cols:
        data = df[col].dropna().values   # convert column to a NumPy array

        mean   = np.mean(data)
        median = np.median(data)
        std    = np.std(data)
        var    = np.var(data)
        skew   = stats.skew(data)

        results[col] = {
            "mean": mean, "median": median,
            "std": std,   "var": var, "skew": skew
        }

        print(f"\n  [{col}]")
        print(f"    Mean     : {mean:.4f} °C")
        print(f"    Median   : {median:.4f} °C")
        print(f"    Std Dev  : {std:.4f} °C")
        print(f"    Variance : {var:.4f}")
        print(f"    Skewness : {skew:.4f}  {'(approx. normal)' if abs(skew) < 0.5 else '(skewed)'}")

    # ── Outlier detection (IQR method) ────────────────────────
    print("\n  [Outlier Detection — True Body Temp]")
    body = df["true_body_temp_C"].values
    Q1, Q3 = np.percentile(body, 25), np.percentile(body, 75)
    IQR    = Q3 - Q1
    lower  = Q1 - 1.5 * IQR
    upper  = Q3 + 1.5 * IQR
    outliers = body[(body < lower) | (body > upper)]
    print(f"    IQR range : [{lower:.2f}, {upper:.2f}] °C")
    print(f"    Outliers  : {len(outliers)} readings")

    # ── Correlation: each sensor vs true body temp ────────────
    print("\n  [Correlation — Each Sensor vs True Body Temp]")
    true_temp = df["true_body_temp_C"].values
    for col in sensor_cols:
        r, p = stats.pearsonr(df[col].values, true_temp)
        strength = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.4 else "weak"
        direction = "positive" if r > 0 else "negative"
        print(f"    {col}: r = {r:.4f}  ({strength} {direction} correlation, p = {p:.4e})")

    # ── Comparative Analysis: High vs Low Movement ────────────
    print("\n  [Comparative Analysis — Movement Level]")
    low_move  = df[df["movement_level"] <= 1]["true_body_temp_C"].values
    high_move = df[df["movement_level"] >= 2]["true_body_temp_C"].values
    print(f"    Low movement  mean body temp : {np.mean(low_move):.4f} °C  (n={len(low_move)})")
    print(f"    High movement mean body temp : {np.mean(high_move):.4f} °C  (n={len(high_move)})")

    print("="*60)
    return results


# ==============================================================
# STEP 5 ── STATIC VISUALIZATIONS  (minimum 3 required)
#   Graph 1: Histogram  — distribution of sensor_1 readings
#   Graph 2: Boxplot    — spread of all 4 sensors
#   Graph 3: Scatter    — sensor_1 vs true body temp
#   Graph 4: Heatmap    — correlation matrix
# ==============================================================

def plot_static(df: pd.DataFrame):
    """Creates and saves the 3+ required static graphs."""

    sensor_cols = [
        "sensor_1_temp_C", "sensor_2_temp_C",
        "sensor_3_temp_C", "sensor_4_temp_C"
    ]

    # ── Graph 1: Histogram ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["sensor_1_temp_C"], bins=30, color="#2196F3", edgecolor="white")
    ax.set_title("Distribution of Sensor 1 Temperature Readings\n(July 1, 2025)", fontsize=13)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Frequency")
    ax.axvline(df["sensor_1_temp_C"].mean(), color="red",    linestyle="--", label="Mean")
    ax.axvline(df["sensor_1_temp_C"].median(), color="orange", linestyle="--", label="Median")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/static_histogram.png", dpi=150)
    plt.close()
    print("[✔] Saved  →  outputs/static_histogram.png")

    # ── Graph 2: Boxplot ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    data_to_plot = [df[col].values for col in sensor_cols]
    bp = ax.boxplot(data_to_plot, patch_artist=True,
                    labels=["Sensor 1", "Sensor 2", "Sensor 3", "Sensor 4"])
    colors = ["#E91E63", "#9C27B0", "#FF9800", "#4CAF50"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Temperature Spread Across All 4 Wearable Sensors\n(July 1, 2025)", fontsize=13)
    ax.set_ylabel("Temperature (°C)")
    plt.tight_layout()
    plt.savefig("outputs/static_boxplot.png", dpi=150)
    plt.close()
    print("[✔] Saved  →  outputs/static_boxplot.png")

    # ── Graph 3: Scatter — Sensor 1 vs True Body Temp ────────
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(df["sensor_1_temp_C"], df["true_body_temp_C"],
               alpha=0.4, color="#00BCD4", edgecolors="none", s=15)
    # Trend line
    m, b = np.polyfit(df["sensor_1_temp_C"], df["true_body_temp_C"], 1)
    x_line = np.linspace(df["sensor_1_temp_C"].min(), df["sensor_1_temp_C"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="red", linewidth=2, label=f"Trend: y={m:.2f}x+{b:.2f}")
    ax.set_title("Sensor 1 Reading vs True Body Temperature\n(July 1, 2025)", fontsize=13)
    ax.set_xlabel("Sensor 1 Temperature (°C)")
    ax.set_ylabel("True Body Temperature (°C)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/static_scatter.png", dpi=150)
    plt.close()
    print("[✔] Saved  →  outputs/static_scatter.png")

    # ── Graph 4: Heatmap — Correlation Matrix ─────────────────
    cols_for_heatmap = sensor_cols + ["ambient_temp_C", "true_body_temp_C", "humidity_percent"]
    corr_matrix = df[cols_for_heatmap].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Pearson r")
    labels = ["S1", "S2", "S3", "S4", "Ambient", "True Temp", "Humidity"]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr_matrix.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=8, color="black")
    ax.set_title("Correlation Heatmap — Wearable Sensor Variables\n(July 1, 2025)", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/static_heatmap.png", dpi=150)
    plt.close()
    print("[✔] Saved  →  outputs/static_heatmap.png")


# ==============================================================
# STEP 6 ── ANIMATED VISUALIZATIONS  (minimum 2 required)
#   Animation 1: Sensor 1 temperature over time (line builds up)
#   Animation 2: All 4 sensors updating in real-time (rolling)
# ==============================================================

def plot_animated(df: pd.DataFrame):
    """Creates and saves the 2 required animations."""

    import os
    os.makedirs("outputs", exist_ok=True)

    # Use every 10th row so the animation isn't too slow (600 → 60 frames)
    df_anim = df.iloc[::10].reset_index(drop=True)
    times   = df_anim["timestamp"].dt.strftime("%H:%M")

    # ── Animation 1: Sensor 1 builds over time ────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    line, = ax.plot([], [], color="#2196F3", linewidth=1.5)
    ax.set_xlim(0, len(df_anim))
    ax.set_ylim(df_anim["sensor_1_temp_C"].min() - 0.5,
                df_anim["sensor_1_temp_C"].max() + 0.5)
    ax.set_title("Sensor 1 Temperature Over Time — July 1, 2025")
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature (°C)")
    ax.axhline(df_anim["sensor_1_temp_C"].mean(), color="red",
               linestyle="--", alpha=0.5, label="Mean")
    ax.legend()

    # Show only every 20th x-tick so labels don't overlap
    tick_positions = range(0, len(df_anim), 20)
    ax.set_xticks(list(tick_positions))
    ax.set_xticklabels([times[i] for i in tick_positions], rotation=45, fontsize=7)

    def update1(frame):
        line.set_data(range(frame), df_anim["sensor_1_temp_C"].values[:frame])
        return line,

    ani1 = animation.FuncAnimation(
        fig, update1, frames=len(df_anim),
        interval=50, blit=True
    )
    ani1.save("outputs/animation_sensor1_trend.gif", writer="pillow", fps=20)
    plt.close()
    print("[✔] Saved  →  outputs/animation_sensor1_trend.gif")

    # ── Animation 2: All 4 sensors — rolling 60-minute window ─
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = ["#E91E63", "#9C27B0", "#FF9800", "#4CAF50"]
    sensors = ["sensor_1_temp_C", "sensor_2_temp_C",
               "sensor_3_temp_C", "sensor_4_temp_C"]
    lines   = [ax.plot([], [], color=c, label=f"Sensor {i+1}", linewidth=1.5)[0]
               for i, c in enumerate(colors)]
    ax.set_xlim(0, 60)
    all_vals = df_anim[sensors].values.flatten()
    ax.set_ylim(all_vals.min() - 0.3, all_vals.max() + 0.3)
    ax.set_title("All 4 Sensors — Rolling 60-Minute Window — July 1, 2025")
    ax.set_xlabel("Minutes in Window")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="upper right", fontsize=8)

    window = 60   # show the last 60 data-points at a time

    def update2(frame):
        start = max(0, frame - window)
        for i, (line, col) in enumerate(zip(lines, sensors)):
            y_data = df_anim[col].values[start:frame]
            x_data = range(len(y_data))
            line.set_data(x_data, y_data)
        return lines

    ani2 = animation.FuncAnimation(
        fig, update2, frames=range(1, len(df_anim) + 1),
        interval=60, blit=False
    )
    ani2.save("outputs/animation_all_sensors_rolling.gif", writer="pillow", fps=18)
    plt.close()
    print("[✔] Saved  →  outputs/animation_all_sensors_rolling.gif")


# ==============================================================
# STEP 7 ── MAIN  (runs everything in order)
# ==============================================================

def main():
    import os
    os.makedirs("outputs", exist_ok=True)   # create outputs/ folder if needed

    print("\n" + "="*60)
    print("  BIO-03 | Wearable Thermal Calibration Pipeline")
    print("="*60 + "\n")

    # ── Run each step in order ────────────────────────────────
    raw_df      = load_data("data/dataset_original.csv")     # Step 1
    filtered_df = apply_unique_filter(raw_df)                # Step 2
    clean_df    = clean_data(filtered_df)                    # Step 3
    results     = analyze_data(clean_df)                     # Step 4
    plot_static(clean_df)                                    # Step 5
    plot_animated(clean_df)                                  # Step 6

    print("\n[✔] ALL DONE! Check the outputs/ folder for your graphs.")


# Run the program
if __name__ == "__main__":
    main()
