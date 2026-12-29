"""Head-to-head fight prediction from fighter snapshots."""

import json

import joblib
import pandas as pd

from mma_predictor.models.preprocess import (
    METHOD_FEATURES,
    MODEL_FEATURES,
    diff_row,
    method_row,
)

MODEL_PATH = "mma_predictor/models/mma_fight_predictor.pkl"
METHOD_MODEL_PATH = "mma_predictor/models/mma_method_predictor.pkl"
FIGHTER_DB_PATH = "mma_predictor/data/fighters.json"

# Snapshot stats surfaced in the UI comparison table.
COMPARE_STATS = [
    ("slpm", "Sig. strikes landed/min", True),
    ("sapm", "Sig. strikes absorbed/min", False),
    ("td_avg", "Takedowns/15 min", True),
    ("sub_avg", "Submission attempts/15 min", True),
    ("ko_rate", "KO win rate", True),
    ("sub_rate", "Submission win rate", True),
    ("win_streak", "Current streak", True),
    ("reach", "Reach (in)", True),
    ("elo", "Elo rating", True),
    ("kd_avg", "Knockdowns/15 min", True),
    ("ctrl_avg", "Control time (sec/min)", True),
    ("str_acc", "Striking accuracy (sample-adjusted)", True),
    ("str_def", "Striking defence (sample-adjusted)", True),
    ("td_acc", "Takedown accuracy (sample-adjusted)", True),
    ("td_def", "Takedown defence (sample-adjusted)", True),
    ("opp_elo", "Average opponent Elo", True),
]


# Related features are explained together: taken one at a time, correlated
# inputs get offsetting weights that read as nonsense.
FACTOR_GROUPS = {
    "Striking": ["slpm", "sapm", "kd_avg", "str_acc", "str_def", "slpm_shrunk",
                 "sapm_shrunk", "adj_off", "adj_def"],
    "Grappling": ["td_avg", "td_acc", "td_def", "td_shrunk", "sub_avg", "ctrl_avg",
                  "ctrl_abs", "ground"],
    "Finishing": ["ko_rate", "sub_rate"],
    "Durability": ["ko_losses", "kd_abs", "head_abs"],
    "Record and form": ["wins", "losses", "win_streak", "recent_form"],
    "Rating and opposition": ["elo", "elo_peak", "elo_drop", "elo_trend", "opp_elo"],
    "Activity and experience": ["layoff", "n_fights"],
    "Age": ["age"],
    "Size and stance": ["height", "reach", "southpaw"],
}


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def load_method_model(path=METHOD_MODEL_PATH):
    return joblib.load(path)


def load_fighter_db(path=FIGHTER_DB_PATH):
    """Unknown attributes are null on disk and NaN in memory."""
    with open(path) as f:
        db = json.load(f)
    return {name: {k: float("nan") if v is None else v for k, v in snap.items()}
            for name, snap in db.items()}


def _matchup_rows(snap_a, snap_b):
    """Model inputs in both corner orders. An unknown attribute on either side
    means no edge (0)."""
    rows = [diff_row(snap_a, snap_b), diff_row(snap_b, snap_a)]
    return pd.DataFrame(rows)[MODEL_FEATURES].fillna(0.0)


def predict_matchup(model, snap_a, snap_b):
    """Symmetric head-to-head probability that fighter A beats fighter B.

    Averages P(A wins | A-B) with 1 - P(B wins | B-A) so the answer doesn't
    depend on input order.
    """
    X = _matchup_rows(snap_a, snap_b)
    p = model.predict_proba(X)[:, 1]
    prob_a = (p[0] + (1 - p[1])) / 2
    return prob_a


def key_factors(model, snap_a, snap_b, top=3):
    """The feature groups that most move this matchup's win probability.

    Occlusion: zero a group of differential features (in both corner orders) and
    see how far P(A wins) drops. Positive impact = pushes toward A.
    """
    rows = _matchup_rows(snap_a, snap_b)

    def prob(X):
        p = model.predict_proba(X)[:, 1]
        return (p[0] + (1 - p[1])) / 2

    base = prob(rows)
    out = []
    for label, stats in FACTOR_GROUPS.items():
        X = rows.copy()
        X[[f"{s}_diff" for s in stats]] = 0.0
        out.append({"factor": label, "impact": round(float(base - prob(X)), 4)})
    out.sort(key=lambda r: -abs(r["impact"]))
    return out[:top]


def predict_method(method_model, snap_a, snap_b):
    """Fight-level finish-type probabilities; the features ignore input order."""
    X = pd.DataFrame([method_row(snap_a, snap_b)])[METHOD_FEATURES]
    probs = method_model.predict_proba(X)[0]
    return {cls: round(float(p), 4)
            for cls, p in zip(method_model.classes_, probs)}


def comparison(snap_a, snap_b):
    """Per-stat comparison for the UI: which fighter each stat favors."""
    out = []
    for key, label, higher_is_better in COMPARE_STATS:
        va, vb = snap_a.get(key, 0), snap_b.get(key, 0)
        if pd.isna(va) or pd.isna(vb) or va == vb:
            favors = None
        elif (va > vb) == higher_is_better:
            favors = "a"
        else:
            favors = "b"
        out.append({"stat": label,
                    "a": None if pd.isna(va) else round(float(va), 2),
                    "b": None if pd.isna(vb) else round(float(vb), 2),
                    "favors": favors})
    return out


if __name__ == "__main__":
    model = load_model()
    db = load_fighter_db()
    names = list(db)[:2]
    a, b = db[names[0]], db[names[1]]
    p = predict_matchup(model, a, b)
    print(f"{names[0]} vs {names[1]}: {p:.1%} / {1 - p:.1%}")
