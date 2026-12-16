"""Shipment Risk Classification (High Risk / Moderate Risk / Low Risk).

Trains and compares multiple classification models on
`dynamic_supply_chain_logistics_dataset.csv` with strict train/val/test
splitting, leakage checks, class-imbalance handling, confusion matrices,
and model artifact persistence.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dynamic_supply_chain_logistics_dataset.csv"
MODEL_PATH = BASE_DIR / "shipment_risk_model.joblib"
PLOT_PATH = BASE_DIR / "shipment_risk_evaluation.png"

TARGET_COL = "risk_classification"
CLASS_ORDER = ["Low Risk", "Moderate Risk", "High Risk"]
LEAKY_COLS = ["disruption_likelihood_score"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar/cyclical features from timestamp without dropping rows."""
    out = df.copy()
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        out["hour"] = ts.dt.hour
        out["dayofweek"] = ts.dt.dayofweek
        out["month"] = ts.dt.month
        out = out.drop(columns=["timestamp"])
    return out


def build_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Create a preprocessing pipeline fit strictly on training folds."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipe, feature_cols)],
        remainder="drop",
    )


def evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_cols: list[str],
    label: str,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Train and compare baseline, linear, and ensemble classifiers on val set."""
    preprocessor = build_preprocessor(feature_cols)

    candidates: dict[str, object] = {
        "Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=8,
            learning_rate=0.08,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        ),
    }

    rows: list[dict[str, object]] = []
    fitted: dict[str, Pipeline] = {}

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)

        rows.append(
            {
                "Setting": label,
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_val, preds)), 4),
                "Balanced Acc": round(float(balanced_accuracy_score(y_val, preds)), 4),
                "Macro F1": round(float(f1_score(y_val, preds, average="macro")), 4),
                "Weighted F1": round(float(f1_score(y_val, preds, average="weighted")), 4),
            }
        )
        fitted[name] = pipe

    return pd.DataFrame(rows), fitted


def plot_results(
    df: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    best_model: Pipeline,
    X_test_df: pd.DataFrame,
    feature_cols: list[str],
    out_path: Path,
) -> None:
    """Save class distribution, confusion matrix, and permutation importance figure."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Target class distribution
    counts = df[TARGET_COL].value_counts().reindex(CLASS_ORDER)
    colors = ["#2e8b57", "#e69f00", "#d55e00"]
    axes[0].bar(counts.index, counts.values, color=colors)
    axes[0].set_title("Shipment Risk Class Distribution")
    axes[0].set_ylabel("Number of Shipments")
    for idx, val in enumerate(counts.values):
        axes[0].text(idx, val + 250, f"{val:,}", ha="center", fontsize=9)

    # 2. Test Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER,
        ax=axes[1],
    )
    axes[1].set_title("Test Set Confusion Matrix (Operational Model)")
    axes[1].set_xlabel("Predicted Risk")
    axes[1].set_ylabel("Actual Risk")

    # 3. Permutation Importances on Held-Out Test Set
    perm = permutation_importance(
        best_model,
        X_test_df[feature_cols],
        y_test,
        n_repeats=5,
        scoring="f1_macro",
        random_state=42,
        n_jobs=-1,
    )
    imp = pd.Series(perm.importances_mean, index=feature_cols).nlargest(10)[::-1]
    axes[2].barh(imp.index, imp.values, color="#3b75af")
    axes[2].axvline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[2].set_title("Top 10 Operational Permutation Importances")
    axes[2].set_xlabel("Mean Macro-F1 Decrease")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def predict_shipment_risk(model: Pipeline, shipment_features: dict[str, float]) -> dict[str, object]:
    """Classify a single shipment dictionary into High / Moderate / Low Risk."""
    row_df = pd.DataFrame([shipment_features])
    row_df = add_time_features(row_df)
    pred = model.predict(row_df)[0]
    probs = model.predict_proba(row_df)[0]
    classes = list(model.classes_)
    return {
        "risk_classification": pred,
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())} | Duplicates: {int(df.duplicated().sum())}")
    print("\nTarget distribution:")
    print(df[TARGET_COL].value_counts())

    # Drop any rows missing the target value (none here, guarded for safety)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    df_feat = add_time_features(df)

    # Strict 60 / 20 / 20 stratified split BEFORE any preprocessing
    X_all = df_feat.drop(columns=[TARGET_COL])
    y_all = df_feat[TARGET_COL]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    print(f"\nSplit sizes -> Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")

    # 1. Operational features ONLY (exclude leaky disruption_likelihood_score)
    op_cols = [c for c in X_all.columns if c not in LEAKY_COLS]
    op_results, op_models = evaluate_models(
        X_train[op_cols], y_train, X_val[op_cols], y_val, op_cols, "Operational Only (No Leakage)"
    )

    # 2. Including disruption_likelihood_score (demonstrates threshold derivation)
    full_cols = list(X_all.columns)
    full_results, full_models = evaluate_models(
        X_train[full_cols], y_train, X_val[full_cols], y_val, full_cols, "With disruption_likelihood_score"
    )

    comparison = pd.concat([op_results, full_results], ignore_index=True)
    print("\n=== Validation Model Comparison ===")
    print(comparison.to_string(index=False))

    # Select best non-leaky operational model on validation Macro F1
    best_op_row = op_results.sort_values("Macro F1", ascending=False).iloc[0]
    best_op_name = str(best_op_row["Model"])
    best_op_model = op_models[best_op_name]

    # 5-fold cross-validation check on train+val for best operational model
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        best_op_model, X_temp[op_cols], y_temp, cv=cv, scoring="f1_macro", n_jobs=-1
    )
    print(
        f"\nBest Operational Model: {best_op_name} | "
        f"5-fold CV Macro F1: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}"
    )

    # Refit best operational model on train+val and evaluate on held-out test set
    best_op_model.fit(X_temp[op_cols], y_temp)
    test_preds_op = best_op_model.predict(X_test[op_cols])
    print("\n=== Held-Out Test Report (Operational Features Only) ===")
    print(classification_report(y_test, test_preds_op, labels=CLASS_ORDER, digits=4, zero_division=0))

    # Also evaluate full-feature model on held-out test set
    best_full_name = str(full_results.sort_values("Macro F1", ascending=False).iloc[0]["Model"])
    best_full_model = full_models[best_full_name]
    best_full_model.fit(X_temp[full_cols], y_temp)
    test_preds_full = best_full_model.predict(X_test[full_cols])
    print(f"=== Held-Out Test Report (With disruption_likelihood_score: {best_full_name}) ===")
    print(classification_report(y_test, test_preds_full, labels=CLASS_ORDER, digits=4, zero_division=0))

    # Save visualization & best operational artifact
    plot_results(df, y_test, test_preds_op, best_op_model, X_test, op_cols, PLOT_PATH)
    joblib.dump(
        {
            "operational_model": best_op_model,
            "operational_features": op_cols,
            "full_model": best_full_model,
            "full_features": full_cols,
            "classes": CLASS_ORDER,
        },
        MODEL_PATH,
    )
    print(f"Saved model bundle to: {MODEL_PATH}")
    print(f"Saved evaluation plot to: {PLOT_PATH}")

    # Sample prediction
    sample_row = X_test[op_cols].iloc[0].to_dict()
    print("\nSample operational prediction:", predict_shipment_risk(best_op_model, sample_row))
    print("Actual label:", y_test.iloc[0])


if __name__ == "__main__":
    main()
