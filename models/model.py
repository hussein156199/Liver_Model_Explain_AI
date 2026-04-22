# model.py
"""
Train multiple classifiers on ILPD dataset, run GridSearchCV for each,
select best model by cross-validated ROC-AUC, evaluate on test set, and
save best model pipeline to models/ilpd_model.pkl
"""


import os
import warnings
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=UserWarning)

DATA_PATH = "data/ilpd.csv"
MODELS_DIR = "models"


def load_ilpd(path=DATA_PATH):
    # robust loader: auto-detect delimiter, skip bad lines
    df = pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")
    # standardize column names
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    # expected columns for ILPD (some versions use slightly different names)
    expected = {
        "Age",
        "Gender",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkaline_Phosphotase",
        "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase",
        "Total_Proteins",
        "Albumin",
        "Albumin_and_Globulin_Ratio",
        "Dataset",
    }
    # print helpful error if columns differ
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}. Found: {list(df.columns)}")

    # Map target: original dataset uses 1 = liver patient, 2 = non-patient
    df = df.copy()
    df["target"] = df["Dataset"].apply(lambda x: 1 if int(x) == 1 else 0)

    # Normalize Gender: some datasets are 'Male'/'Female', others 1/0
    if df["Gender"].dtype == object:
        df["Gender"] = df["Gender"].str.strip().map({"Male": 1, "Female": 0})
    else:
        # ensure 1/0
        df["Gender"] = df["Gender"].astype(int)

    # Fill Albumin_and_Globulin_Ratio missing values with mean
    if df["Albumin_and_Globulin_Ratio"].isnull().any():
        df["Albumin_and_Globulin_Ratio"].fillna(df["Albumin_and_Globulin_Ratio"].mean(), inplace=True)

    return df


def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def load_ilpd(path=DATA_PATH):
    """Load and clean the ILPD dataset with robust handling."""
    df = pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    # Validate columns
    required_cols = [
        "Age",
        "Gender",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkaline_Phosphotase",
        "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase",
        "Total_Proteins",
        "Albumin",
        "Albumin_and_Globulin_Ratio",
        "Dataset",
    ]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    # Clean target
    df["target"] = df["Dataset"].apply(lambda x: 1 if int(x) == 1 else 0)

    # Normalize Gender
    if df["Gender"].dtype == object:
        df["Gender"] = df["Gender"].str.strip().map({"Male": 1, "Female": 0})
    else:
        df["Gender"] = df["Gender"].astype(int)

    # Fill missing ratio
    df["Albumin_and_Globulin_Ratio"].fillna(df["Albumin_and_Globulin_Ratio"].mean(), inplace=True)
    return df


def build_preprocessor(numeric_features):
    """Build preprocessing pipeline for numeric columns."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_features)],
        remainder="passthrough",  # Gender is already numeric
    )
    return preprocessor


def main():
    print("🔹 Loading ILPD dataset...")
    df = load_ilpd()

    features = [
        "Age",
        "Gender",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkaline_Phosphotase",
        "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase",
        "Total_Proteins",
        "Albumin",
        "Albumin_and_Globulin_Ratio",
    ]
    X = df[features]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeric_features = [c for c in features if c != "Gender"]
    preprocessor = build_preprocessor(numeric_features)

    # Define boosting classifiers and parameter grids
    models = [
        (
            "XGBoost",
            XGBClassifier(eval_metric="logloss", use_label_encoder=False, random_state=42),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 5, 7],
                "clf__subsample": [0.8, 1.0],
            },
        ),
        (
            "LightGBM",
            LGBMClassifier(random_state=42),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [-1, 5, 10],
                "clf__num_leaves": [15, 31, 63],
            },
        ),
        (
            "CatBoost",
            CatBoostClassifier(verbose=0, random_state=42),
            {
                "clf__iterations": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__depth": [4, 6, 8],
            },
        ),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_model, best_name, best_score = None, None, -np.inf
    results = []

    for name, clf, grid in models:
        print(f"\n🚀 Running GridSearchCV for {name}...")
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("clf", clf)])

        gs = GridSearchCV(
            pipe,
            param_grid=grid,
            scoring="roc_auc",
            n_jobs=-1,
            cv=cv,
            refit=True,
            verbose=1,
        )
        gs.fit(X_train, y_train)

        y_proba = gs.predict_proba(X_test)[:, 1]
        y_pred = gs.predict(X_test)

        metrics = {
            "model": name,
            "cv_roc_auc": gs.best_score_,
            "test_roc_auc": roc_auc_score(y_test, y_proba),
            "test_acc": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "best_params": gs.best_params_,
        }
        results.append(metrics)

        print(f"✅ {name} done. CV ROC-AUC: {metrics['cv_roc_auc']:.4f}, "
              f"Test ROC-AUC: {metrics['test_roc_auc']:.4f}")

        if metrics["cv_roc_auc"] > best_score:
            best_score = metrics["cv_roc_auc"]
            best_model = gs.best_estimator_
            best_name = name

    # Summary
    print("\n📊 Summary of Boosting Models:")
    summary_df = pd.DataFrame(results)
    print(summary_df[["model", "cv_roc_auc", "test_roc_auc", "test_acc", "f1"]])

    # Save best model
    out_path = "models/ilpd_model.pkl"
    joblib.dump(best_model, out_path)
    summary_df.to_csv("boosting_results.csv", index=False)

    print(f"\n🏆 Best model: {best_name} with CV ROC-AUC={best_score:.4f}")
    print(f"💾 Saved best model pipeline to {out_path}")

if __name__ == "__main__":
    main()