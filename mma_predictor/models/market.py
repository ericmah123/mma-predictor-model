"""Score the model against betting odds on past fights.

    python -m mma_predictor.models.market path/to/ufc_all_fights_wide.csv

Odds: Noah Bair, "UFC Data", CC BY 4.0, https://github.com/nlbair/ufc-data
(odds originally from BestFightOdds). Run by hand: the weekly refresh does not
touch market.json, which the app reads.
"""

import json
import re
import sys

import pandas as pd

from mma_predictor.models.backtest import FIRST_YEAR, score, symmetric_proba, yearly_folds
from mma_predictor.models.preprocess import (
    DATA_DIR,
    MODEL_FEATURES,
    build_dataset,
    build_fighter_attributes,
    fighter_keys,
    load_raw,
)

MARKET_PATH = f"{DATA_DIR}/market.json"
LINES = ("model", "open", "close")


def _plain(name):
    """Drop the weight suffix that separates namesakes."""
    return re.sub(r" \(\d+ lbs\)$", "", name).strip().lower()


def align(fighter_a, fighter_b, odds):
    """Vegas numbers seen from fighter A's side, or None if this odds row can't
    be used: other names, no winner, a missing line or a 50/50 line."""
    names = (_plain(odds["f1_name"]), _plain(odds["f2_name"]))
    a, b = _plain(fighter_a), _plain(fighter_b)
    if (a, b) == names:
        me, other = "1", "2"
    elif (b, a) == names:
        me, other = "2", "1"
    else:
        return None
    lines = [odds[f"f{me}_open_prob_novig"], odds[f"f{me}_close_prob_novig"]]
    if odds["winner"] not in (1, 2) or any(pd.isna(p) or p == 0.5 for p in lines):
        return None
    return {"open": float(lines[0]), "close": float(lines[1]),
            "winner": "a" if int(odds["winner"]) == int(me) else "b",
            "age_a": odds.get(f"f{me}_age"), "age_b": odds.get(f"f{other}_age")}


def records_before(raw):
    """{(fight_id, fighter): "W-L"} going into each bout."""
    events, results, _, fighters = raw
    dates = dict(zip(events["EVENT"], pd.to_datetime(events["DATE"].str.strip(), format="mixed")))
    results = results.assign(date=results["EVENT"].map(dates)).dropna(subset=["date"])
    results = results.iloc[::-1].sort_values("date", kind="stable")
    key_of = fighter_keys(results, build_fighter_attributes(fighters))
    tally, out = {}, {}
    for r in results.itertuples(index=False):
        names = [n.strip() for n in r.BOUT.split(" vs. ")]
        if len(names) != 2:
            continue
        keys = [key_of(n, r.WEIGHTCLASS)[0] for n in names]
        for key in keys:
            w, l = tally.get(key, (0, 0))
            out[r.URL.strip()[-16:], key] = f"{w}-{l}"
        winner = {"W/L": 0, "L/W": 1}.get(r.OUTCOME.strip())
        if winner is not None:
            for i, key in enumerate(keys):
                w, l = tally.get(key, (0, 0))
                tally[key] = (w + (i == winner), l + (i != winner))
    return out


def walk_forward_predictions(df, fit):
    parts = [test.assign(p=symmetric_proba(fit(train), test[MODEL_FEATURES]))
             for train, test in yearly_folds(df)]
    return pd.concat(parts)


def build(odds_path, fit):
    raw = load_raw()
    records = records_before(raw)
    df, _ = build_dataset(raw=tuple(frame.copy() for frame in raw))
    odds = pd.read_csv(odds_path, low_memory=False).set_index("fight_id")

    games = []
    for r in walk_forward_predictions(df, fit).itertuples(index=False):
        if r.fight_id not in odds.index:
            continue
        row = odds.loc[r.fight_id]
        line = align(r.fighter_a, r.fighter_b, row)
        if line is None:
            continue
        side = lambda key, name, age: {
            "name": name, "record": records[r.fight_id, key],
            "age": None if pd.isna(age) else int(age)}
        games.append({
            "date": r.date.date().isoformat(), "event": row["event_name"],
            "a": side(r.fighter_a, r.fighter_a, line["age_a"]),
            "b": side(r.fighter_b, r.fighter_b, line["age_b"]),
            "model": round(float(r.p), 3), "open": round(line["open"], 3),
            "close": round(line["close"], 3), "winner": line["winner"],
        })

    y = pd.Series([g["winner"] == "a" for g in games]).astype(int).to_numpy()
    summary = {}
    for k in LINES:
        s = score(y, pd.Series([g[k] for g in games]).to_numpy())
        summary[k] = {"accuracy": round(s["accuracy"], 4), "log_loss": round(s["log_loss"], 4)}
    return {"since": FIRST_YEAR, "through": max(g["date"] for g in games),
            "fights": len(games), **summary, "games": games}


if __name__ == "__main__":
    from mma_predictor.models.train import fit_win_model

    result = build(sys.argv[1], fit_win_model)
    with open(MARKET_PATH, "w") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
    print({k: v for k, v in result.items() if k != "games"})
