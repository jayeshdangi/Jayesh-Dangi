from flask import Flask, render_template, jsonify

import numpy as np
import pandas as pd

from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

app = Flask(__name__, template_folder='.', static_folder='.', static_url_path='/static')


# =====================================
# MACHINE LEARNING MODEL
# =====================================

def evaluate_model():

    # Load Dataset
    iris = load_iris()

    X = iris.data
    y = iris.target

    # Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_test = scaler.transform(X_test)

    # =====================================
    # BASELINE MODEL
    # =====================================

    baseline_model = RandomForestClassifier(
        random_state=42
    )

    baseline_model.fit(X_train, y_train)

    baseline_pred = baseline_model.predict(X_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_pred
    )

    # =====================================
    # HYPERPARAMETER TUNING
    # =====================================

    param_grid = {

        'n_estimators': [50, 100, 200],

        'max_depth': [3, 5, 10, None],

        'min_samples_split': [2, 5],

        'criterion': ['gini', 'entropy']

    }

    rf = RandomForestClassifier(
        random_state=42
    )

    grid_search = GridSearchCV(

        estimator=rf,

        param_grid=param_grid,

        cv=5,

        scoring='accuracy',

        n_jobs=-1

    )

    grid_search.fit(X_train, y_train)

    # Best Model
    best_model = grid_search.best_estimator_

    # Predictions
    y_pred = best_model.predict(X_test)

    y_prob = best_model.predict_proba(X_test)

    # =====================================
    # EVALUATION METRICS
    # =====================================

    accuracy = accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average='weighted'
    )

    recall = recall_score(
        y_test,
        y_pred,
        average='weighted'
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average='weighted'
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob,
        multi_class='ovr',
        average='weighted'
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred
    )

    # Classification Report
    report = classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names,
        output_dict=True
    )

    # =====================================
    # API RESPONSE DATA
    # =====================================

    result = {

        "dataset": {

            "name": "Iris Dataset",

            "samples": int(X.shape[0]),

            "features": int(X.shape[1]),

            "classes": iris.target_names.tolist(),

            "training_samples": int(X_train.shape[0]),

            "testing_samples": int(X_test.shape[0])

        },

        "metrics": {

            "accuracy": round(float(accuracy), 4),

            "precision": round(float(precision), 4),

            "recall": round(float(recall), 4),

            "f1_score": round(float(f1), 4),

            "roc_auc": round(float(roc_auc), 4)

        },

        "baseline_accuracy": round(
            float(baseline_accuracy), 4
        ),

        "improvement": round(
            float((accuracy - baseline_accuracy) * 100), 2
        ),

        "best_parameters": grid_search.best_params_,

        "best_cv_accuracy": round(
            float(grid_search.best_score_), 4
        ),

        "confusion_matrix": cm.tolist(),

        "classification_report": report

    }

    return result


# =====================================
# HOME PAGE
# =====================================

@app.route('/')

def home():

    return render_template('index.html')


# =====================================
# REST API
# =====================================

@app.route('/api/evaluate', methods=['GET'])

def api_evaluate():

    try:

        result = evaluate_model()

        return jsonify(result)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == '__main__':

    app.run(
        debug=True
    )