from mma_predictor.models.market import align, records_before
from tests.test_replay import FLY, raw

ODDS = {"f1_name": "Sam", "f2_name": "Bo", "winner": 1, "f1_age": 30, "f2_age": 25,
        "f1_open_prob_novig": 0.7, "f2_open_prob_novig": 0.3,
        "f1_close_prob_novig": 0.6, "f2_close_prob_novig": 0.4}


def test_swapped_corners_keep_odds_and_winner_with_their_fighter():
    same = align("Sam (125 lbs)", "Bo", ODDS)
    swapped = align("Bo", "Sam", ODDS)
    assert (same["open"], same["close"], same["winner"], same["age_a"]) == (0.7, 0.6, "a", 30)
    assert (swapped["open"], swapped["close"], swapped["winner"], swapped["age_a"]) == (0.3, 0.4, "b", 25)


def test_unusable_rows_are_skipped():
    assert align("Sam", "Cy", ODDS) is None
    assert align("Sam", "Bo", {**ODDS, "winner": float("nan")}) is None
    assert align("Sam", "Bo", {**ODDS, "f1_close_prob_novig": 0.5}) is None


def test_record_excludes_the_fight_itself():
    events, results, stats, fighters = raw(
        [("E1", "2000-01-01", "A vs. B", "W/L", FLY),
         ("E2", "2000-02-01", "A vs. B", "L/W", FLY)], [("A", 125), ("B", 125)])
    results["URL"] = ["x/fight2", "x/fight1"]  # newest first, like the source
    records = records_before((events, results, stats, fighters))
    assert records["x/fight1", "A"] == "0-0"
    assert (records["x/fight2", "A"], records["x/fight2", "B"]) == ("1-0", "0-1")
