import pandas as pd

from mma_predictor.models.preprocess import build_dataset


def raw(bouts, people):
    """bouts: oldest-first (event, date, bout, outcome, weightclass)."""
    events = pd.DataFrame([{"EVENT": e, "DATE": d} for e, d, *_ in bouts]).drop_duplicates()
    # The source files list newest first.
    results = pd.DataFrame([
        {"EVENT": e, "BOUT": b, "OUTCOME": o, "WEIGHTCLASS": w,
         "METHOD": "Decision", "ROUND": 3, "TIME": "5:00"}
        for e, _, b, o, w in bouts[::-1]])
    stats = pd.DataFrame(columns=["EVENT", "BOUT", "FIGHTER", "KD", "SIG.STR.", "TD",
                                  "SUB.ATT", "CTRL", "HEAD", "GROUND"])
    fighters = pd.DataFrame([
        {"FIGHTER": n, "HEIGHT": "5' 10\"", "REACH": '70"', "STANCE": "Orthodox",
         "DOB": "Jan 01, 1990", "WEIGHT": f"{w} lbs."} for n, w in people])
    return events, results, stats, fighters


FLY, MID = "Flyweight Bout", "Middleweight Bout"


def test_same_night_order_and_draws():
    bouts = [("E1", "2000-01-01", "A vs. B", "W/L", FLY),
             ("E1", "2000-01-01", "A vs. C", "L/W", FLY),
             ("E2", "2000-02-01", "A vs. D", "D/D", FLY)]
    _, snaps = build_dataset(raw=raw(bouts, [(n, 125) for n in "ABCD"]))
    a = snaps["A"]
    assert a["win_streak"] == -1  # won the first bout, then lost the second
    assert (a["n_fights"], a["wins"], a["losses"]) == (3, 1, 1)


def test_namesakes_are_separate_fighters():
    bouts = [("E1", "2000-01-01", "Sam vs. B", "W/L", FLY),
             ("E2", "2000-02-01", "Sam vs. C", "L/W", MID)]
    people = [("Sam", 125), ("Sam", 185), ("B", 125), ("C", 185)]
    _, snaps = build_dataset(raw=raw(bouts, people))
    assert snaps["Sam (125 lbs)"]["wins"] == 1 and snaps["Sam (185 lbs)"]["losses"] == 1
