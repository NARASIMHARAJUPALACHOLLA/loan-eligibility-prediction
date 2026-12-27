"""Loan eligibility prediction for Dream Housing Finance.

Run:  python loan_prediction.py
Needs: data/loan_sanction_train.csv and data/loan_sanction_test.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
SEED = 42

NUMERIC = ["ApplicantIncome_log", "CoapplicantIncome_sqrt", "LoanAmount_log",
           "Loan_Amount_Term", "Credit_History"]
CATEGORICAL = ["Gender", "Married", "Dependents", "Education",
               "Self_Employed", "Property_Area"]


def load_data():
    for name in ("loan_sanction_train.csv", "loan_sanction_test.csv"):
        if not (DATA / name).exists():
            raise SystemExit(f"Missing file: {DATA / name}")
    return (pd.read_csv(DATA / "loan_sanction_train.csv"),
            pd.read_csv(DATA / "loan_sanction_test.csv"))


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close("all")


def run_eda(df):
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nTarget share:\n", df["Loan_Status"].value_counts(normalize=True))

    df["Loan_Status"].value_counts().plot.bar(title="Loan_Status")
    save_plot("target_distribution.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]):
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
    save_plot("numeric_distributions.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    cols = ["Gender", "Married", "Education", "Self_Employed",
            "Credit_History", "Property_Area"]
    for ax, col in zip(axes.flat, cols):
        pd.crosstab(df[col], df["Loan_Status"], normalize="index").plot.bar(
            stacked=True, ax=ax)
    save_plot("features_vs_target.png")

    sns.heatmap(df.select_dtypes("number").corr(), annot=True, cmap="BuPu")
    save_plot("correlation_heatmap.png")


def engineer_features(df):
    """Log / square-root transforms to reduce skew. Same for train and test."""
    df = df.copy()
    df["ApplicantIncome_log"] = np.log1p(df["ApplicantIncome"])
    df["CoapplicantIncome_sqrt"] = np.sqrt(df["CoapplicantIncome"])
    df["LoanAmount_log"] = np.log1p(df["LoanAmount"])
    return df[NUMERIC + CATEGORICAL]


def build_pipeline(model):
    """Imputation, scaling and encoding are learned from training folds only."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore",
                                                     drop="if_binary"))])
    prep = ColumnTransformer([("num", numeric, NUMERIC),
                              ("cat", categorical, CATEGORICAL)])
    return Pipeline([("prep", prep), ("model", model)])


SEARCH_SPACE = {
    "KNN": (KNeighborsClassifier(),
            {"model__n_neighbors": list(range(3, 40, 2))}),
    "SVM": (SVC(),
            {"model__C": [0.1, 1, 10, 100],
             "model__kernel": ["linear", "rbf", "poly"],
             "model__gamma": ["scale", "auto", 0.1, 0.01]}),
    "Decision Tree": (DecisionTreeClassifier(criterion="entropy", random_state=SEED),
                      {"model__max_depth": [3, 5, 7, 10],
                       "model__min_samples_leaf": [1, 5, 10, 20]}),
}


def train_models(X_train, y_train):
    searches = {}
    for name, (model, grid) in SEARCH_SPACE.items():
        search = GridSearchCV(build_pipeline(model), grid, cv=5,
                              scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)
        searches[name] = search
        print(f"\n{name}: CV accuracy {search.best_score_:.4f}")
        print("Best parameters:", search.best_params_)
    return searches


def evaluate(searches, X_val, y_val):
    rows = []
    for name, search in searches.items():
        pred = search.predict(X_val)
        rows.append({"Model": name,
                     "CV accuracy": search.best_score_,
                     "Accuracy": accuracy_score(y_val, pred),
                     "Precision": precision_score(y_val, pred, pos_label="Y"),
                     "Recall": recall_score(y_val, pred, pos_label="Y"),
                     "F1": f1_score(y_val, pred, pos_label="Y")})
    results = pd.DataFrame(rows).round(4)
    results.to_csv(OUT / "model_results.csv", index=False)

    results.set_index("Model").plot.bar(rot=0, figsize=(9, 5), ylim=(0, 1))
    plt.legend(loc="lower right")
    save_plot("model_comparison.png")
    return results


def leave_one_feature_out(best_pipeline, X_train, y_train, X_val, y_val):
    """Accuracy drop on the validation set when each feature is removed."""
    baseline = accuracy_score(y_val, best_pipeline.predict(X_val))
    model = best_pipeline.named_steps["model"]
    drops = {}
    for feature in X_train.columns:
        pipe = build_pipeline(model.__class__(**model.get_params()))
        prep = pipe.named_steps["prep"]
        prep.transformers = [(n, t, [c for c in cols if c != feature])
                             for n, t, cols in prep.transformers]
        pipe.fit(X_train.drop(columns=feature), y_train)
        score = accuracy_score(y_val, pipe.predict(X_val.drop(columns=feature)))
        drops[feature] = baseline - score
    drops = pd.Series(drops).sort_values(ascending=False).round(4)
    drops.to_csv(OUT / "feature_importance.csv", header=["accuracy_drop"])
    return drops


def main():
    OUT.mkdir(exist_ok=True)
    train, test = load_data()
    run_eda(train)

    X = engineer_features(train)
    y = train["Loan_Status"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    searches = train_models(X_train, y_train)
    results = evaluate(searches, X_val, y_val)
    print("\n", results.to_string(index=False))

    # Choose by cross-validation, so the validation set stays an honest check
    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best = searches[best_name].best_estimator_
    print(f"\nBest model: {best_name}")
    print(classification_report(y_val, best.predict(X_val)))
    ConfusionMatrixDisplay.from_estimator(best, X_val, y_val)
    save_plot("confusion_matrix.png")

    print("Feature importance (accuracy drop):")
    print(leave_one_feature_out(best, X_train, y_train, X_val, y_val))

    best.fit(X, y)  # retrain on all labelled data before final predictions
    pd.DataFrame({"Loan_ID": test["Loan_ID"],
                  "Loan_Status": best.predict(engineer_features(test))}
                 ).to_csv(OUT / "test_predictions.csv", index=False)
    print(f"\nDone. Results saved in {OUT}")


if __name__ == "__main__":
    main()