from mma_predictor.models.justify import build_caveats, build_prompt

RESULT = {
    "fighter_a": {"name": "Aaa", "prob": 0.52, "record": "3-1"},
    "fighter_b": {"name": "Bbb", "prob": 0.48, "record": "10-2"},
    "method": {"KO": 0.4, "Sub": 0.1, "Dec": 0.5},
    "comparison": [],
    "key_factors": [{"factor": "Elo rating", "impact": 0.034}],
    "fights": {"a": 3, "b": 12},
    "model_accuracy": 0.632,
}


def test_caveats_flag_toss_up_thin_data_and_accuracy():
    notes = " ".join(build_caveats(RESULT))
    assert "coin flip" in notes and "Aaa has only 3" in notes and "Bbb has only" not in notes


def test_prompt_includes_factors_and_caveats():
    p = build_prompt(RESULT)
    assert "Elo rating: +3.4%" in p and "Reliability notes" in p and "63%" in p


def test_prompt_without_new_fields_still_builds():
    r = {k: RESULT[k] for k in ("fighter_a", "fighter_b", "method", "comparison")}
    r["fighter_a"] = {**r["fighter_a"], "prob": 0.7}  # confident pick: no caveats
    r["fighter_b"] = {**r["fighter_b"], "prob": 0.3}
    p = build_prompt(r)
    assert "Reliability notes" not in p and "Biggest drivers" not in p


def test_caveats_flag_a_division_mismatch():
    fly, heavy = {"weight_lbs": 125, "womens": 0}, {"weight_lbs": 265, "womens": 0}
    unknown = {"weight_lbs": float("nan"), "womens": 0}
    mismatch = lambda a, b: any("divisions" in n for n in build_caveats(RESULT, (a, b)))
    assert mismatch(fly, heavy)
    assert not mismatch(fly, fly) and not mismatch(fly, unknown)
