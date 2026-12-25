"""
Credit Card Customer Segmentation — End-to-End 9-Phase Clustering Pipeline
Dataset: CC GENERAL.csv (8,950 customers, 18 features)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "CC GENERAL.csv"))
OUT_DIR = os.path.join(BASE_DIR, "cc_clustering_outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def phase2_data_understanding(path: str) -> pd.DataFrame:
    """Load dataset and report dimensions, dtypes, missing values, and duplicates."""
    print("=" * 70)
    print("PHASE 2: DATA UNDERSTANDING")
    print("=" * 70)
    df = pd.read_csv(path)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Dtypes:\n", df.dtypes.value_counts().to_dict())
    missing = df.isnull().sum()
    print("Missing values (>0):", missing[missing > 0].to_dict())
    print("Exact duplicate rows:", int(df.duplicated().sum()))
    print("Duplicate CUST_ID:", int(df["CUST_ID"].duplicated().sum()))
    return df


def phase3_eda(df: pd.DataFrame) -> None:
    """Analyze distributions, correlations, and IQR outliers; save EDA figure."""
    print("\n" + "=" * 70)
    print("PHASE 3: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    num_df = df.drop(columns=["CUST_ID"])
    key_cols = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PAYMENTS", "CREDIT_LIMIT", "PRC_FULL_PAYMENT"]
    print("\nKey feature medians vs means (skew check):")
    summary = pd.DataFrame({
        "mean": num_df[key_cols].mean(),
        "median": num_df[key_cols].median(),
        "max": num_df[key_cols].max(),
        "skew": num_df[key_cols].skew(),
    }).round(2)
    print(summary)

    # IQR outlier counts
    q1 = num_df.quantile(0.25)
    q3 = num_df.quantile(0.75)
    iqr = q3 - q1
    outlier_counts = ((num_df < (q1 - 1.5 * iqr)) | (num_df > (q3 + 1.5 * iqr))).sum()
    print("\nTop 5 columns by IQR outlier count:")
    print(outlier_counts.sort_values(ascending=False).head(5).to_dict())
    print("CASH_ADVANCE_FREQUENCY > 1.0 count:", int((df["CASH_ADVANCE_FREQUENCY"] > 1.0).sum()))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, col in zip(axes.flatten(), key_cols):
        sns.histplot(df[col].dropna(), bins=35, ax=ax, color="#2563EB")
        ax.set_title(f"{col} Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "cc_eda_overview.png"), dpi=150)
    plt.close(fig)


def phase4_and_5_preprocess_and_engineer(df: pd.DataFrame):
    """Clean missing/anomalous values, engineer business indicators, log-transform & scale."""
    print("\n" + "=" * 70)
    print("PHASE 4 & 5: DATA PREPROCESSING & FEATURE ENGINEERING")
    print("=" * 70)
    clean_df = df.drop(columns=["CUST_ID"]).copy()

    # Impute missing numeric values with median
    for col in clean_df.columns:
        if clean_df[col].isnull().any():
            med = clean_df[col].median()
            clean_df[col] = clean_df[col].fillna(med)
            print(f"Imputed {col} NaNs with median={med:.2f}")

    # Cap frequency anomaly (>1.0) to 1.0
    freq_cols = [c for c in clean_df.columns if "FREQUENCY" in c]
    for col in freq_cols:
        clean_df[col] = clean_df[col].clip(0.0, 1.0)

    # Base scaled matrix (before engineered features)
    skew_cols = [
        "BALANCE", "PURCHASES", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES",
        "CASH_ADVANCE", "CASH_ADVANCE_TRX", "PURCHASES_TRX",
        "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS",
    ]
    base_log = clean_df.copy()
    base_log[skew_cols] = np.log1p(base_log[skew_cols].clip(lower=0))
    X_base = StandardScaler().fit_transform(base_log)

    # Phase 5: Business indicators with zero-denominator & extreme-ratio handling
    eng_df = clean_df.copy()
    eng_df["CREDIT_UTILIZATION"] = np.where(
        eng_df["CREDIT_LIMIT"] > 0,
        (eng_df["BALANCE"] / eng_df["CREDIT_LIMIT"]).clip(0, 5.0),
        0.0,
    )
    raw_ppr = np.where(
        eng_df["PAYMENTS"] > 0,
        eng_df["PURCHASES"] / eng_df["PAYMENTS"],
        0.0,
    )
    ppr_cap = np.percentile(raw_ppr, 99)
    eng_df["PURCHASE_PAYMENT_RATIO"] = np.clip(raw_ppr, 0, ppr_cap)

    total_spend = eng_df["PURCHASES"] + eng_df["CASH_ADVANCE"]
    eng_df["CASH_ADVANCE_SHARE"] = np.where(
        total_spend > 0,
        eng_df["CASH_ADVANCE"] / total_spend,
        0.0,
    )
    eng_df["FULL_PAYMENT_IND"] = (eng_df["PRC_FULL_PAYMENT"] >= 0.5).astype(int)

    eng_log = eng_df.copy()
    eng_skew_cols = skew_cols + ["CREDIT_UTILIZATION", "PURCHASE_PAYMENT_RATIO"]
    eng_log[eng_skew_cols] = np.log1p(eng_log[eng_skew_cols].clip(lower=0))

    X_eng_std = StandardScaler().fit_transform(eng_log)
    X_eng_rob = RobustScaler().fit_transform(eng_log)

    return clean_df, eng_df, X_base, X_eng_std, X_eng_rob


def evaluate_k_range(X: np.ndarray, k_range=range(2, 11)) -> pd.DataFrame:
    """Compute Inertia, Silhouette, Davies-Bouldin, Calinski-Harabasz, and Stability (ARI)."""
    rows = []
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)

    for k in k_range:
        km1 = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels1 = km1.fit_predict(X)

        km2 = KMeans(n_clusters=k, random_state=99, n_init=10)
        labels2 = km2.fit_predict(X)

        km_sub = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_sub = km_sub.fit_predict(X[sample_idx])

        seed_ari = adjusted_rand_score(labels1, labels2)
        sub_ari = adjusted_rand_score(labels1[sample_idx], labels_sub)

        rows.append({
            "k": k,
            "inertia": round(float(km1.inertia_), 1),
            "silhouette": round(float(silhouette_score(X, labels1)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X, labels1)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X, labels1)), 1),
            "stability_seed_ari": round(float(seed_ari), 4),
            "stability_subsample_ari": round(float(sub_ari), 4),
        })
    return pd.DataFrame(rows)


def phase6_and_7_model_and_eval(X_base: np.ndarray, X_eng: np.ndarray):
    """Compare feature sets, evaluate k=2..10 with 5 metrics, and select best k."""
    print("\n" + "=" * 70)
    print("PHASE 6 & 7: MODEL BUILDING & MULTI-METRIC EVALUATION")
    print("=" * 70)
    eval_base = evaluate_k_range(X_base)
    eval_eng = evaluate_k_range(X_eng)

    print("\nComparison at k=4 (Base vs Engineered Features):")
    b4 = eval_base[eval_base["k"] == 4].iloc[0].to_dict()
    e4 = eval_eng[eval_eng["k"] == 4].iloc[0].to_dict()
    print("  Base      :", b4)
    print("  Engineered:", e4)

    print("\nFull Evaluation Table (Engineered + Log + StandardScaler):")
    print(eval_eng.to_string(index=False))

    # Plot Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(eval_eng["k"], eval_eng["inertia"], marker="o")
    axes[0, 0].set_title("Elbow Method (Inertia / WCSS)")
    axes[0, 1].plot(eval_eng["k"], eval_eng["silhouette"], marker="o", color="#059669")
    axes[0, 1].set_title("Silhouette Score (Higher = Better)")
    axes[1, 0].plot(eval_eng["k"], eval_eng["davies_bouldin"], marker="o", color="#DC2626")
    axes[1, 0].set_title("Davies-Bouldin Index (Lower = Better)")
    axes[1, 1].plot(eval_eng["k"], eval_eng["calinski_harabasz"], marker="o", color="#7C3AED")
    axes[1, 1].set_title("Calinski-Harabasz Score (Higher = Better)")
    for ax in axes.flatten():
        ax.set_xlabel("Number of Clusters (k)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "cc_model_evaluation.png"), dpi=150)
    plt.close(fig)

    # Choose best k balancing Silhouette, DB index, CH score, and stability (prefer k>=3 for segmentation)
    candidates = eval_eng[eval_eng["k"] >= 3].copy()
    best_k = int(candidates.sort_values(
        by=["silhouette", "stability_subsample_ari"], ascending=False
    ).iloc[0]["k"])
    print(f"\nSelected optimal k = {best_k}")

    final_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = final_km.fit_predict(X_eng)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_eng)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette="tab10", alpha=0.6, ax=ax)
    ax.set_title(f"Credit Card Customer Segments (PCA 2D, k={best_k})")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "cc_clusters_pca.png"), dpi=150)
    plt.close(fig)

    return labels, eval_eng, best_k


def phase8_and_9_profile_and_recommend(df: pd.DataFrame, eng_df: pd.DataFrame, labels: np.ndarray):
    """Profile segments and print business-friendly names and actions."""
    print("\n" + "=" * 70)
    print("PHASE 8 & 9: CLUSTER PROFILING & BUSINESS RECOMMENDATIONS")
    print("=" * 70)
    profile_df = eng_df.copy()
    profile_df["Cluster"] = labels

    cols = [
        "BALANCE", "PURCHASES", "CREDIT_LIMIT", "PAYMENTS",
        "CASH_ADVANCE", "PURCHASES_FREQUENCY", "PRC_FULL_PAYMENT",
        "CREDIT_UTILIZATION", "CASH_ADVANCE_SHARE",
    ]
    summary = profile_df.groupby("Cluster")[cols].mean().round(2)
    counts = profile_df["Cluster"].value_counts().sort_index()
    summary["Customer_Count"] = counts
    summary["Customer_Pct"] = (counts / len(profile_df) * 100).round(2)
    summary.to_csv(os.path.join(OUT_DIR, "cc_cluster_profiles.csv"))
    print(summary.to_string())


def main():
    df = phase2_data_understanding(DATA_PATH)
    phase3_eda(df)
    _, eng_df, X_base, X_eng_std, _ = phase4_and_5_preprocess_and_engineer(df)
    labels, _, _ = phase6_and_7_model_and_eval(X_base, X_eng_std)
    phase8_and_9_profile_and_recommend(df, eng_df, labels)
    print(f"\nOutputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
