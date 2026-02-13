# extreme_eda.py

import os
import warnings
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import logging

logging.basicConfig(
    format='%(asctime)s %(message)s',
    datefmt='%m/%d/%Y %I:%M:%S %p',
    level=logging.INFO
)


warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_PATH = "data/data.csv"
IMAGE_DIR = "images/univariated/"

EXCLUDED_COLUMNS = [
    'colada',
    'tiempo_de_vaciado',
    'fecha_inicio_eaf', 
    'fecha_fin_eaf', 
    'fecha_inicio_lf', 
    'fecha_fin_lf', 
    'fecha_inicio_vod', 
    'fecha_fin_vod', 
    'fecha_inicio_ccm', 
    'fecha_fin_ccm',
    'year',
    'month',
    'has_vod'     
]

FIGSIZE = (20, 16)
DPI = 300

# ---------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------

def ensure_directory(path: str) -> None:
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def load_dataset(path: str) -> pd.DataFrame:
    """Load CSV dataset."""
    return pd.read_csv(path)


def detect_variable_type(series: pd.Series) -> str:
    """
    Detect variable type.
    Returns: 'numeric' or 'categorical'
    """
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "categorical"


def sanitize_filename(name: str) -> str:
    """Sanitize variable name for filesystem usage."""
    return name.replace(" ", "_").replace("/", "_").lower()

# ---------------------------------------------------------------------
# Numeric Variable Analysis
# ---------------------------------------------------------------------

def plot_numeric_univariate(series: pd.Series, var_name: str) -> None:
    """Generate numeric univariate analysis plot."""
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    fig.suptitle(f"Variable: '{var_name}'", fontsize=16, y=0.98)

    # Histogram
    sns.histplot(series.dropna(), kde=False, ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title("Histogram")

    # Boxplot
    sns.boxplot(x=series.dropna().values, ax=axes[0, 1], color="lightcoral")

    axes[0, 1].set_title("Boxplot")

    # KDE
    sns.kdeplot(series.dropna(), ax=axes[1, 0], fill=True, color="seagreen")
    axes[1, 0].set_title("Kernel Density Estimate")

    # Q-Q Plot
    stats.probplot(series.dropna(), plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q Plot")

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    file_path = os.path.join(
        IMAGE_DIR, f"numeric_{sanitize_filename(var_name)}.png"
    )
    plt.savefig(file_path, dpi=DPI)
    plt.close()
    
def plot_numeric_univariate_extended(series: pd.Series, column: str):
    """
    Extended univariate analysis for numeric variables.
    Generates 4 plots:
    1) Histogram + KDE + ECDF
    2) Q–Q Plot
    3) Skewness & Kurtosis diagnostics
    4) Outlier influence via standardized z-scores
    """
    from scipy import stats

    data = series.dropna()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Variable: '{column}'", fontsize=14, fontweight="bold")

    # --- 1. Distribution: Histogram + KDE + ECDF ---
    ax = axes[0, 0]
    sns.histplot(data, kde=True, stat="density", ax=ax, color="steelblue", alpha=0.6)
    ecdf_x = np.sort(data)
    ecdf_y = np.arange(1, len(ecdf_x) + 1) / len(ecdf_x)
    ax.plot(ecdf_x, ecdf_y, color="darkred", linewidth=2, label="ECDF")
    ax.set_title("Distribution: Histogram + KDE + ECDF")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=2)

    # --- 2. Normality: Q–Q Plot ---
    ax = axes[0, 1]
    stats.probplot(data, dist="norm", plot=ax)
    ax.set_title("Normality: Q–Q Plot")

    # --- 3. Tail behavior: Skewness & Kurtosis ---
    ax = axes[1, 0]
    skewness = stats.skew(data)
    kurtosis = stats.kurtosis(data, fisher=True)
    ax.bar(["Skewness", "Kurtosis"], [skewness, kurtosis], color=["orange", "purple"])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Tail Behavior: Skewness & Kurtosis")
    for i, v in enumerate([skewness, kurtosis]):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")

    # --- 4. Risk: Outlier Influence (Z-score) ---
    ax = axes[1, 1]
    z_scores = np.abs(stats.zscore(data))
    ax.plot(z_scores, marker="o", linestyle="none", alpha=0.6)
    ax.axhline(3, color="red", linestyle="--", label="|Z| = 3")
    ax.set_title("Risk: Outlier Influence (Z-score)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.3))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    file_path = os.path.join(
        IMAGE_DIR, f"numeric_{sanitize_filename(column)}_2.png"
    )
    plt.savefig(file_path, dpi=DPI)
    plt.close()    
    

# ---------------------------------------------------------------------
# Categorical Variable Analysis
# ---------------------------------------------------------------------

def plot_categorical_univariate(series: pd.Series, var_name: str) -> None:
    """Generate categorical univariate analysis plot."""
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    fig.suptitle(f"Variable: '{var_name}'", fontsize=16, y=0.98)

    value_counts = series.value_counts(dropna=False)
    percentages = value_counts / value_counts.sum() * 100

    # Frequency bar plot
    sns.barplot(
        x=value_counts.index.astype(str),
        y=value_counts.values,
        ax=axes[0, 0],
        palette="viridis"
    )
    axes[0, 0].set_title("Frequency Distribution")
    axes[0, 0].tick_params(axis='x', rotation=45)

    # Percentage bar plot
    sns.barplot(
        x=percentages.index.astype(str),
        y=percentages.values,
        ax=axes[0, 1],
        palette="magma"
    )
    axes[0, 1].set_title("Percentage Distribution")
    axes[0, 1].tick_params(axis='x', rotation=45)

    # Cumulative frequency
    cumulative = value_counts.cumsum()
    axes[1, 0].plot(
        cumulative.values, marker="o", linestyle="--"
    )
    axes[1, 0].set_title("Cumulative Frequency")
    axes[1, 0].set_xlabel("Categories")
    axes[1, 0].set_ylabel("Count")

    # Missing vs Present
    missing_data = pd.Series({
        "Present": series.notna().sum(),
        "Missing": series.isna().sum()
    })
    sns.barplot(
        x=missing_data.index,
        y=missing_data.values,
        ax=axes[1, 1],
        palette="coolwarm"
    )
    axes[1, 1].set_title("Missing vs Present")

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    file_path = os.path.join(
        IMAGE_DIR, f"categorical_{sanitize_filename(var_name)}.png"
    )
    plt.savefig(file_path, dpi=DPI)
    plt.close()
    
def plot_categorical_univariate_extended(series: pd.Series, column: str, top_k: int = 10):
    """
    Extended univariate analysis for categorical variables.
    Generates 4 plots:
    1) Frequency & percentage
    2) Cardinality & entropy
    3) Top-K dominance
    4) Data quality: Missing vs Present or String Length Distribution
    """
    from scipy.stats import entropy

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Variable: '{column}'", fontsize=14, fontweight="bold")

    # --- 1. Frequency & Percentage ---
    ax = axes[0, 0]
    counts = series.value_counts(dropna=False)
    perc = counts / counts.sum() * 100
    counts.plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("Frequency & Percentage")
    for i, v in enumerate(perc.values):
        ax.text(i, counts.values[i], f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    # --- 2. Structure: Cardinality & Entropy ---
    ax = axes[0, 1]
    cardinality = series.nunique(dropna=True)
    probs = series.value_counts(normalize=True, dropna=True)
    ent = entropy(probs, base=2)
    ax.bar(["Cardinality", "Entropy"], [cardinality, ent], color=["orange", "purple"])
    ax.set_title("Structure: Cardinality & Entropy")
    ax.text(0, cardinality, str(cardinality), ha="center", va="bottom")
    ax.text(1, ent, f"{ent:.2f}", ha="center", va="bottom")

    # --- 3. Dominance: Top-K vs Rest ---
    ax = axes[1, 0]
    top_counts = counts.head(top_k)
    rest_sum = counts.iloc[top_k:].sum()
    plot_counts = top_counts.copy()
    if rest_sum > 0:
        plot_counts["Other"] = rest_sum
    plot_counts.plot(kind="bar", ax=ax, color="teal")
    ax.set_title(f"Dominance: Top-{top_k} Categories")

    # --- 4. Quality Check ---
    ax = axes[1, 1]
    if series.dtype == object:
        lengths = series.dropna().astype(str).str.len()
        ax.hist(lengths, bins=15, color="gray", alpha=0.7)
        ax.set_title("Quality: String Length Distribution")
    else:
        present = series.notna().sum()
        missing = series.isna().sum()
        ax.bar(["Present", "Missing"], [present, missing], color=["green", "red"])
        ax.set_title("Quality: Missing vs Present")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    file_path = os.path.join(
        IMAGE_DIR, f"categorical_{sanitize_filename(column)}_2.png"
    )
    plt.savefig(file_path, dpi=DPI)
    plt.close()    

# ---------------------------------------------------------------------
# Controller Logic
# ---------------------------------------------------------------------

def run_extreme_univariate_eda(df: pd.DataFrame) -> None:
    """Run univariate EDA for all variables."""
    for column in df.columns:
        
        logging.info(f'Processing variable: {column}...')
        
        series = df[column]
        var_type = detect_variable_type(series)

        if var_type == "numeric":
            plot_numeric_univariate(series, column)
            plot_numeric_univariate_extended(series, column)
        else:
            plot_categorical_univariate(series, column)
            plot_categorical_univariate_extended(series, column)


def main() -> None:
    ensure_directory(IMAGE_DIR)
    df = load_dataset(DATA_PATH)
    
    clean_df = df.drop(
        EXCLUDED_COLUMNS,
        axis=1,
        errors='ignore'
    )
    
    run_extreme_univariate_eda(clean_df)


if __name__ == "__main__":
    main()
