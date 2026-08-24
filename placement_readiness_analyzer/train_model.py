"""Train, evaluate and save placement classification models."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_data.csv"
MODEL_DIR = ROOT / "models"
TARGET = "placement_status"
DROP_COLUMNS = ["student_id", TARGET]


def evaluate(model, x_test, y_test):
    prediction = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, prediction), 4),
        "precision": round(precision_score(y_test, prediction, zero_division=0), 4),
        "recall": round(recall_score(y_test, prediction, zero_division=0), 4),
        "f1": round(f1_score(y_test, prediction, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, probability), 4),
    }


def train():
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    x = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET].map({"Not Placed": 0, "Placed": 1})
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
    }
    metrics = {}
    for name, candidate in candidates.items():
        candidate.fit(x_train, y_train)
        metrics[name] = evaluate(candidate, x_test, y_test)

    best_name = max(metrics, key=lambda name: metrics[name]["roc_auc"])
    best_model = candidates[best_name]
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": best_model, "features": list(x.columns)}, MODEL_DIR / "readiness_model.joblib")
    report = {
        "dataset": "synthetic demonstration data",
        "rows": len(df),
        "best_model": best_name,
        "models": metrics,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
