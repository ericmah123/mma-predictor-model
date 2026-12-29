import numpy as np
import pandas as pd

from mma_predictor.models.backtest import calibration, symmetric_proba, yearly_folds


def test_folds_never_train_on_the_test_year_or_later():
    df = pd.DataFrame({"date": pd.to_datetime(["2018-05-01", "2019-01-01", "2020-06-01"])})
    folds = list(yearly_folds(df, 2019))
    assert [len(train) for train, _ in folds] == [1, 2]
    assert all(train["date"].max() < test["date"].min() for train, test in folds)


def test_symmetric_proba_is_complementary():
    class Lopsided:
        def predict_proba(self, X):
            p = 0.5 + 0.1 * np.sign(X[:, 0]) + 0.2  # favors corner A regardless
            return np.c_[1 - p, p]

    X = np.array([[1.0], [-1.0]])
    p = symmetric_proba(Lopsided(), X)
    assert np.isclose(p.sum(), 1.0)


def test_calibration_uses_the_favorite_side():
    (bucket,) = calibration(np.array([0, 1]), np.array([0.2, 0.8]))
    assert bucket["actual"] == 1.0 and np.isclose(bucket["predicted"], 0.8)
