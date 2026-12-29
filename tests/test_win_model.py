import numpy as np
import pandas as pd

from mma_predictor.models.predict import FACTOR_GROUPS, predict_matchup
from mma_predictor.models.preprocess import METHOD_STATS, MODEL_FEATURES, SNAPSHOT_COLS, method_row
from mma_predictor.models.train import fit_win_model


def test_every_model_feature_is_in_exactly_one_factor_group():
    grouped = [f"{s}_diff" for stats in FACTOR_GROUPS.values() for s in stats]
    assert sorted(grouped) == sorted(MODEL_FEATURES)


def test_win_model_is_symmetric_and_tolerates_unknowns():
    rng = np.random.RandomState(0)
    df = pd.DataFrame(rng.normal(size=(60, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
    df.iloc[0, 0] = np.nan
    df["label"] = (df["elo_diff"] > 0).astype(int)
    model = fit_win_model(df)
    a = {c: 1.0 for c in SNAPSHOT_COLS} | {"elo": 3.0, "reach": np.nan}
    b = {c: 1.0 for c in SNAPSHOT_COLS}
    p = predict_matchup(model, a, b)
    assert p > 0.5 and np.isclose(p + predict_matchup(model, b, a), 1.0)


def test_method_features_ignore_fighter_order():
    a = {s: 1.0 for s in METHOD_STATS}
    b = {s: 4.0 for s in METHOD_STATS}
    assert method_row(a, b) == method_row(b, a)
