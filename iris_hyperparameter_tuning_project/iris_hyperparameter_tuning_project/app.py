import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

st.set_page_config(page_title="Iris ML Tuning Lab", page_icon="🌸", layout="wide")

st.title("🌸 Iris Classification — Hyperparameter Tuning Lab")
st.write(
    "Compare a default Random Forest with a tuned Random Forest using "
    "GridSearchCV and 5-fold cross-validation."
)

with st.sidebar:
    st.header("⚙️ Experiment settings")
    test_size = st.slider("Test set size (%)", 10, 40, 20, 5) / 100
    cv_folds = st.selectbox("Cross-validation folds", [3, 5, 10], index=1)
    n_estimators = st.multiselect(
        "n_estimators", [50, 100, 200], default=[50, 100, 200]
    )
    max_depth = st.multiselect(
        "max_depth", ["3", "5", "10", "None"], default=["3", "5", "10", "None"]
    )
    min_samples_split = st.multiselect(
        "min_samples_split", [2, 5], default=[2, 5]
    )
    criterion = st.multiselect(
        "criterion", ["gini", "entropy"], default=["gini", "entropy"]
    )
    run_button = st.button("🚀 Run experiment", type="primary", use_container_width=True)

st.info(
    "Note: Random Forest does not require feature scaling. "
    "This app intentionally trains on the original Iris measurements."
)

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

c1, c2, c3 = st.columns(3)
c1.metric("Total samples", X.shape[0])
c2.metric("Features", X.shape[1])
c3.metric("Classes", len(target_names))

with st.expander("View dataset sample"):
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = [target_names[i] for i in y]
    st.dataframe(df.head(10), use_container_width=True)

if run_button:
    if not all([n_estimators, max_depth, min_samples_split, criterion]):
        st.error("Please select at least one value in every hyperparameter list.")
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    baseline = RandomForestClassifier(random_state=42)
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_acc = accuracy_score(y_test, baseline_pred)

    depth_values = [None if d == "None" else int(d) for d in max_depth]
    param_grid = {
        "n_estimators": n_estimators,
        "max_depth": depth_values,
        "min_samples_split": min_samples_split,
        "criterion": criterion,
    }

    total_combinations = (
        len(n_estimators) * len(depth_values) *
        len(min_samples_split) * len(criterion)
    )

    with st.spinner("Running GridSearchCV. Please wait..."):
        search = GridSearchCV(
            estimator=RandomForestClassifier(random_state=42),
            param_grid=param_grid,
            cv=cv_folds,
            scoring="accuracy",
            n_jobs=-1,
            return_train_score=True
        )
        search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    roc_auc = roc_auc_score(
        y_test, y_prob, multi_class="ovr", average="weighted"
    )

    st.success("Experiment completed successfully!")
    st.subheader("🔍 Grid Search results")
    a, b, c = st.columns(3)
    a.metric("Parameter combinations", total_combinations)
    b.metric("Total CV model fits", total_combinations * cv_folds)
    c.metric("Best CV accuracy", f"{search.best_score_ * 100:.2f}%")

    st.write("**Best hyperparameters**")
    st.json(search.best_params_)

    st.subheader("📊 Model evaluation")
    metric_cols = st.columns(5)
    metric_values = [
        ("Accuracy", accuracy), ("Precision", precision),
        ("Recall", recall), ("F1 score", f1), ("ROC-AUC", roc_auc)
    ]
    for col, (label, value) in zip(metric_cols, metric_values):
        col.metric(label, f"{value:.3f}")

    improvement = (accuracy - baseline_acc) * 100
    left, right = st.columns(2)
    with left:
        st.markdown("#### Baseline vs tuned model")
        comparison = pd.DataFrame({
            "Model": ["Baseline", "Tuned"],
            "Test accuracy": [baseline_acc, accuracy]
        }).set_index("Model")
        st.bar_chart(comparison)
        st.write(f"Accuracy change: **{improvement:+.2f} percentage points**")

    with right:
        st.markdown("#### Confusion matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_names, yticklabels=target_names, ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("📋 Classification report")
    report = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True,
        zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    st.subheader("🧪 Cross-validation results")
    results = pd.DataFrame(search.cv_results_)
    show_cols = [
        "param_n_estimators", "param_max_depth",
        "param_min_samples_split", "param_criterion",
        "mean_test_score", "std_test_score", "rank_test_score"
    ]
    st.dataframe(
        results[show_cols].sort_values("rank_test_score").reset_index(drop=True),
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download CV results as CSV",
        data=results[show_cols].to_csv(index=False).encode("utf-8"),
        file_name="grid_search_cv_results.csv",
        mime="text/csv"
    )

    st.caption(
        "The test set is kept separate from GridSearchCV. "
        "Cross-validation is performed only on the training set; "
        "the test set is used for the final evaluation."
    )
else:
    st.warning("Choose your settings in the sidebar, then click **Run experiment**.")
    st.markdown(
        """
        ### What this project demonstrates
        1. Load the Iris flower dataset.
        2. Split data into training and testing sets.
        3. Measure a baseline Random Forest.
        4. Search hyperparameter combinations with GridSearchCV.
        5. Use K-fold cross-validation to compare configurations.
        6. Evaluate the best model on unseen test data.
        """
    )
