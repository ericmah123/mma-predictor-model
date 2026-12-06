import pytest

from mma_predictor.models.refresh import (
    RefreshCheckFailed,
    check_model_regression,
    check_row_growth,
)

BASE = {"win_model": {"accuracy": 0.65, "log_loss": 0.60}}


def metrics(acc, ll):
    return {"win_model": {"accuracy": acc, "log_loss": ll}}


def test_row_growth_ok():
    check_row_growth("f.csv", 1000, 1050)


@pytest.mark.parametrize("new", [999, 1300])
def test_row_growth_rejects_shrink_and_spike(new):
    with pytest.raises(RefreshCheckFailed):
        check_row_growth("f.csv", 1000, new)


def test_regression_ok_within_tolerance():
    check_model_regression(metrics(0.64, 0.62), baseline=BASE)


@pytest.mark.parametrize("new", [metrics(0.62, 0.60), metrics(0.65, 0.64)])
def test_regression_rejects_accuracy_drop_and_log_loss_rise(new):
    with pytest.raises(RefreshCheckFailed):
        check_model_regression(new, baseline=BASE)


def test_regression_noop_without_baseline(tmp_path):
    check_model_regression(BASE, baseline_path=tmp_path / "missing.json")
