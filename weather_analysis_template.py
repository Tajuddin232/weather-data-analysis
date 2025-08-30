
"""
Weather Analysis Template
-------------------------
Usage:
    python weather_analysis_template.py --csv path/to/weather.csv --outdir outputs/

What it does:
- Loads daily weather data
- Parses/creates a Date column
- Cleans missing values (basic)
- Runs quick EDA summaries
- Saves common plots (Min/Max temp, rainfall, histogram, correlations)
- (Optional) trains a simple baseline classifier to predict RainTomorrow
"""
import argparse, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def infer_date_column(df: pd.DataFrame):
    for cand in ["Date","date","DATE","Day","day","Timestamp","timestamp","Datetime","datetime"]:
        if cand in df.columns:
            try:
                df[cand] = pd.to_datetime(df[cand], errors="coerce", infer_datetime_format=True)
                if df[cand].notna().mean() > 0.8:
                    return cand
            except Exception:
                pass
    # fallback: create synthetic date starting at 2024-01-01 (daily frequency)
    df.insert(0, "Date", pd.date_range(start="2024-01-01", periods=len(df), freq="D"))
    return "Date"

def main(args):
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    df.columns = [c.strip() for c in df.columns]

    # Date handling
    date_col = infer_date_column(df)

    # Basic cleaning preview (do not drop aggressively by default)
    # Convert "Yes/No" to binary for known rain columns
    for c in ["RainToday","RainTomorrow"]:
        if c in df.columns:
            df[c] = df[c].map({"Yes":1, "No":0}).astype("float64")

    # ---- EDA ----
    # Summaries
    dtypes = df.dtypes.astype(str)
    dtypes.to_csv(outdir/"dtypes.csv")
    df.isna().sum().to_csv(outdir/"missing_counts.csv")
    df.describe(include="all").to_csv(outdir/"describe_all.csv")

    # Plots (each in its own figure; do not set colors)
    # 1) Min/Max Temp
    if "MinTemp" in df.columns and "MaxTemp" in df.columns:
        plt.figure()
        plt.plot(df[date_col], df["MinTemp"], label="MinTemp")
        plt.plot(df[date_col], df["MaxTemp"], label="MaxTemp")
        plt.title("Daily Min/Max Temperature")
        plt.xlabel("Date"); plt.ylabel("Temperature")
        plt.legend(); plt.tight_layout()
        plt.savefig(outdir/"temp_min_max.png"); plt.close()

    # 2) Rainfall over time
    if "Rainfall" in df.columns:
        plt.figure()
        plt.plot(df[date_col], df["Rainfall"])
        plt.title("Daily Rainfall"); plt.xlabel("Date"); plt.ylabel("Rainfall (mm)")
        plt.tight_layout(); plt.savefig(outdir/"rainfall_daily.png"); plt.close()

        # Distribution
        plt.figure()
        plt.hist(df["Rainfall"].dropna(), bins=30)
        plt.title("Rainfall Distribution"); plt.xlabel("Rainfall (mm)"); plt.ylabel("Frequency")
        plt.tight_layout(); plt.savefig(outdir/"rainfall_hist.png"); plt.close()

    # 3) Correlations (selected common columns if present)
    sel = [c for c in ["MinTemp","MaxTemp","Rainfall","Humidity9am","Humidity3pm","Pressure3pm","Temp3pm","WindSpeed3pm"] if c in df.columns]
    if len(sel) >= 2:
        corr = df[sel].corr(numeric_only=True)
        plt.figure()
        plt.imshow(corr, interpolation='nearest')
        plt.xticks(range(len(sel)), sel, rotation=45, ha="right")
        plt.yticks(range(len(sel)), sel)
        plt.title("Correlation Heatmap (selected features)")
        plt.colorbar(); plt.tight_layout()
        plt.savefig(outdir/"corr_heatmap.png"); plt.close()
        corr.to_csv(outdir/"corr_selected.csv")

    # 4) Simple insight CSVs
    insights = {}
    insights["n_rows"] = int(len(df))
    insights["n_cols"] = int(df.shape[1])
    insights["rain_today_yes"] = int(df["RainToday"].sum()) if "RainToday" in df.columns else None
    insights["rain_tomorrow_yes"] = int(df["RainTomorrow"].sum()) if "RainTomorrow" in df.columns else None
    insights["avg_min_temp"] = float(df["MinTemp"].mean()) if "MinTemp" in df.columns else None
    insights["avg_max_temp"] = float(df["MaxTemp"].mean()) if "MaxTemp" in df.columns else None
    insights["total_rainfall"] = float(df["Rainfall"].sum()) if "Rainfall" in df.columns else None
    pd.Series(insights).to_csv(outdir/"quick_insights.csv")

    # Optional: Baseline classifier for RainTomorrow if present
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report

        if "RainTomorrow" in df.columns:
            y = df["RainTomorrow"]
            X = df.drop(columns=["RainTomorrow"])

            num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

            numeric_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ])
            categorical_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ])

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_transformer, num_cols),
                    ("cat", categorical_transformer, cat_cols)
                ]
            )

            clf = Pipeline(steps=[("preprocessor", preprocessor),
                                  ("model", LogisticRegression(max_iter=1000))])

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=(~y.isna()))
            # Filter rows where y is not missing
            mask = y_train.notna()
            clf.fit(X_train[mask], y_train[mask])
            y_pred = clf.predict(X_test[y_test.notna()])
            report = classification_report(y_test[y_test.notna()], y_pred, zero_division=0)
            with open(outdir/"baseline_report.txt", "w") as f:
                f.write(report)
    except Exception as e:
        with open(outdir/"baseline_error.txt", "w") as f:
            f.write(str(e))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()
    main(args)
