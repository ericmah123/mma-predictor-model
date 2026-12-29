import json

from mma_predictor.models.predict import comparison, load_fighter_db, predict_matchup
from mma_predictor.models.preprocess import SNAPSHOT_COLS, save_fighter_db


class Model:
    def predict_proba(self, X):
        import numpy as np
        assert not X.isna().any().any()
        return np.tile([0.5, 0.5], (len(X), 1))


def test_fighter_without_reach_round_trips_and_predicts(tmp_path):
    a = {c: 1.0 for c in SNAPSHOT_COLS} | {"name": "A", "reach": float("nan")}
    b = {c: 2.0 for c in SNAPSHOT_COLS} | {"name": "B"}
    path = tmp_path / "db.json"
    save_fighter_db({"A": a, "B": b}, path)
    assert json.loads(path.read_text())["A"]["reach"] is None
    db = load_fighter_db(path)
    assert predict_matchup(Model(), db["A"], db["B"]) == 0.5
    reach = next(r for r in comparison(db["A"], db["B"]) if r["stat"] == "Reach (in)")
    assert reach == {"stat": "Reach (in)", "a": None, "b": 2.0, "favors": None}
