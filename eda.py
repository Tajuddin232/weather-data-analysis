# eda.py
# Exploratory Data Analysis on weather dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(file_path="weather.csv"):
    """Load dataset from CSV file"""
    return pd.read_csv(file_path)

def basic_info(df):
    """Print dataset info and statistics"""
    print("\n=== Dataset Info ===")
    print(df.info())
    print("\n=== Statistical Summary ===")
    print(df.describe())

def check_missing(df):
    """Check for missing values"""
    print("\n=== Missing Values ===")
    print(df.isnull().sum())

def clean_data(df):
    """Handle missing values (example: forward fill)"""
    return df.fillna(method='ffill')

def analyze_temperature(df):
    """Analyze and visualize temperature"""
    print("\nAverage Temperature:", df['Temperature'].mean())
    print("Max Temperature:", df['Temperature'].max())
    print("Min Temperature:", df['Temperature'].min())

    plt.figure(figsize=(10,5))
    plt.plot(df['Date'], df['Temperature'], color='blue')
    plt.title("Daily Temperature Over Time")
    plt.xlabel("Date")
    plt.ylabel("Temperature")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def analyze_precipitation(df):
    """Analyze and visualize precipitation"""
    plt.figure(figsize=(8,5))
    sns.histplot(df['Precipitation'], bins=20, kde=True)
    plt.title("Precipitation Distribution")
    plt.xlabel("Precipitation")
    plt.ylabel("Count")
    plt.show()

def correlation_analysis(df):
    """Show correlation heatmap"""
    plt.figure(figsize=(6,4))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()

def save_data(df, output_path="analyzed_weather.csv"):
    """Save cleaned dataset"""
    df.to_csv(output_path, index=False)
    print(f"\nAnalyzed dataset saved as {output_path}")

def main():
    df = load_data()
    basic_info(df)
    check_missing(df)
    df = clean_data(df)
    analyze_temperature(df)
    analyze_precipitation(df)
    correlation_analysis(df)
    save_data(df)

if __name__ == "__main__":
    main()
