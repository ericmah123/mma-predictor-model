"""Walk-forward backtest: for each year, train on everything before it and
score that year. Much less noisy than a single held-out split.

    python -m mma_predictor.models.backtest
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from mma_predictor.models.preprocess import DATA_DIR, METHOD_FEATURES, MODEL_FEATURES

FIRST_YEAR = 2019
# Buckets of the favorite's predicted probability.
CALIBRATION_EDGES = [0.5, 0.55, 0.6, 0.7, 0.8, 1.01]


def symmetric_proba(model, X):
    """P(A wins), averaged over both corner orders. Every win-model feature is
    A minus B, so swapping corners just negates the row."""
    return (model.predict_proba(X)[:, 1] + 1 - model.predict_proba(-X)[:, 1]) / 2


def score(y, p):
    return {
        "fights": len(y),
        "accuracy": accuracy_score(y, p >= 0.5),
        "roc_auc": roc_auc_score(y, p),
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
    }


def calibration(y, p):
    """How often the favorite actually won, per confidence bucket."""
    confidence = np.maximum(p, 1 - p)
    hit = (p >= 0.5) == y
    out = []
    for lo, hi in zip(CALIBRATION_EDGES, CALIBRATION_EDGES[1:]):
        mask = (confidence >= lo) & (confidence < hi)
        if mask.any():
            out.append({"from": lo, "to": min(hi, 1.0), "fights": int(mask.sum()),
                        "predicted": float(confidence[mask].mean()),
                        "actual": float(hit[mask].mean())})
    return out


def yearly_folds(df, first_year=FIRST_YEAR):
    """(train, test) pairs; every training fight is strictly before its test year."""
    for year in range(first_year, df["date"].max().year + 1):
        train = df[df["date"] < pd.Timestamp(year, 1, 1)]
        test = df[df["date"].dt.year == year]
        if len(train) and len(test):
            yield train, test


def walk_forward(df, fit, first_year=FIRST_YEAR):
    """(y, p) over all test years for the win model."""
    ys, ps = [], []
    for train, test in yearly_folds(df, first_year):
        model = fit(train)
        ys.append(test["label"].to_numpy())
        ps.append(symmetric_proba(model, test[MODEL_FEATURES]))
    return np.concatenate(ys), np.concatenate(ps)


def run_method(df, fit, first_year=FIRST_YEAR):
    """Method-model log loss, against always predicting the past class mix."""
    truth, probs, priors = [], [], []
    for train, test in yearly_folds(df, first_year):
        model = fit(train)
        mix = train["method"].value_counts(normalize=True).reindex(model.classes_)
        truth += list(test["method"])
        probs.append(model.predict_proba(test[METHOD_FEATURES]))
        priors.append(np.tile(mix.to_numpy(), (len(test), 1)))
    classes = np.array(sorted(set(truth)))
    probs, priors = np.vstack(probs), np.vstack(priors)
    return {
        "accuracy": accuracy_score(truth, classes[probs.argmax(axis=1)]),
        "log_loss": log_loss(truth, probs, labels=classes),
        "prior_log_loss": log_loss(truth, priors, labels=classes),
    }


def run(df, fit):
    y, p = walk_forward(df, fit)
    return {"since": FIRST_YEAR, **score(y, p), "calibration": calibration(y, p)}


if __name__ == "__main__":
    from mma_predictor.models.train import fit_win_model

    result = run(pd.read_csv(f"{DATA_DIR}/training_data.csv", parse_dates=["date"]), fit_win_model)
    for bucket in result.pop("calibration"):
        print(f"  favorite at {bucket['predicted']:.0%} won {bucket['actual']:.0%} "
              f"of {bucket['fights']} fights")
    print(result)
