"""Train the fight predictor on differential features with real outcomes.

The win model is a logistic regression: in the walk-forward backtest it beat
gradient boosting on the same features.

Evaluation uses a chronological split (train on older fights, test on the
most recent 15%) — the honest way to measure a sports prediction model.
The final saved model is refit on all data.
"""

import json

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mma_predictor.models import backtest
from mma_predictor.models.preprocess import DATA_DIR, METHOD_FEATURES, MODEL_FEATURES

MODEL_PATH = "mma_predictor/models/mma_fight_predictor.pkl"
METHOD_MODEL_PATH = "mma_predictor/models/mma_method_predictor.pkl"
METRICS_PATH = f"{DATA_DIR}/model_metrics.json"


def _impute():
    return SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)


def fit_win_model(df):
    """Fit on every fight from both corners, so there is no positional bias."""
    X, y = df[MODEL_FEATURES], df["label"]
    model = Pipeline([
        ("impute", _impute()),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.03, max_iter=5000)),
    ])
    return model.fit(pd.concat([X, -X]), pd.concat([y, 1 - y]))


def fit_method_model(df):
    """3-class (KO / Sub / Dec) probabilities from order-free matchup features."""
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.03, max_iter=5000)),
    ])
    return model.fit(df[METHOD_FEATURES], df["method"])


def train_method_model(df, test_frac=0.15):
    df = df.sort_values("date").reset_index(drop=True)
    split = int(len(df) * (1 - test_frac))
    train, test = df.iloc[:split], df.iloc[split:]

    model = fit_method_model(train)
    proba = model.predict_proba(test[METHOD_FEATURES])
    metrics = {
        "accuracy": accuracy_score(test["method"], model.classes_[proba.argmax(axis=1)]),
        "base_rate": test["method"].value_counts(normalize=True).max(),
        "log_loss": log_loss(test["method"], proba, labels=model.classes_),
    }
    return fit_method_model(df), metrics


def train_and_evaluate(df, test_frac=0.15):
    df = df.sort_values("date").reset_index(drop=True)
    split = int(len(df) * (1 - test_frac))
    train, test = df.iloc[:split], df.iloc[split:]

    X_test, y_test = test[MODEL_FEATURES], test["label"]

    model = fit_win_model(train)

    scores = backtest.score(y_test.to_numpy(), backtest.symmetric_proba(model, X_test))
    scores.pop("fights")
    metrics = {"test_fights": len(test), "test_from": str(test["date"].min().date()), **scores}

    # Refit on everything for the deployed model.
    final = fit_win_model(df)
    return final, metrics


def save_metrics(win_metrics, method_metrics, backtest_metrics, path=METRICS_PATH):
    """Persist evaluation metrics as the regression baseline for the next
    data refresh to compare against (see mma_predictor/models/refresh.py)."""
    payload = {"win_model": win_metrics, "method_model": method_metrics,
               "backtest": backtest_metrics}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def main():
    df = pd.read_csv("mma_predictor/data/training_data.csv", parse_dates=["date"])
    model, metrics = train_and_evaluate(df)
    joblib.dump(model, MODEL_PATH)
    print(f"Held-out test: {metrics['test_fights']} fights from {metrics['test_from']}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  ROC-AUC:  {metrics['roc_auc']:.4f}")
    print(f"  Log loss: {metrics['log_loss']:.4f}")
    print(f"  Brier:    {metrics['brier']:.4f}")
    print(f"Saved model -> {MODEL_PATH}")

    method_model, m = train_method_model(df)
    joblib.dump(method_model, METHOD_MODEL_PATH)
    print(f"Method model: accuracy {m['accuracy']:.4f} "
          f"(majority-class base rate {m['base_rate']:.4f})")
    print(f"Saved method model -> {METHOD_MODEL_PATH}")

    bt = backtest.run(df, fit_win_model)
    bt["method"] = backtest.run_method(df, fit_method_model)
    print(f"Walk-forward since {bt['since']}: {bt['fights']} fights, "
          f"accuracy {bt['accuracy']:.4f}, log loss {bt['log_loss']:.4f}")
    print(f"  method log loss {bt['method']['log_loss']:.4f} "
          f"(guessing class frequencies: {bt['method']['prior_log_loss']:.4f})")

    save_metrics(metrics, m, bt)
    print(f"Saved metrics -> {METRICS_PATH}")
    return metrics, m


if __name__ == "__main__":
    main()
