"""Build a leakage-free training set from real UFC fight data.

Data files (scraped from ufcstats.com, via github.com/Greco1899/scrape_ufc_stats):
  - ufc_event_details.csv   event name -> date
  - ufc_fight_results.csv   one row per bout: outcome, method, round, time
  - ufc_fight_stats.csv     one row per fighter per round: strikes, TDs, control...
  - ufc_fighter_tott.csv    fighter physical attributes: height, reach, stance, DOB

For every fight (in chronological order) we snapshot each fighter's career
stats *before* that fight, so features never contain information from the
fight being predicted. The model trains on differential features (A - B).
"""

import json
import re
import warnings

import numpy as np
import pandas as pd

DATA_DIR = "mma_predictor/data"

# numpy < 2.1 on macOS (Accelerate) raises false overflow warnings from matmul.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

# Features stored per fighter snapshot.
SNAPSHOT_COLS = [
    "height", "reach", "age", "stance_code",
    "wins", "losses", "win_streak", "elo",
    "slpm", "sapm", "td_avg", "sub_avg", "kd_avg", "ctrl_avg",
    "ko_rate", "sub_rate",
    # accuracy and defence
    "str_acc", "str_def", "td_acc", "td_def",
    # durability and activity
    "layoff", "ko_losses", "kd_abs", "head_abs", "ctrl_abs", "ground", "recent_form",
    # strength of schedule
    "opp_elo", "elo_peak", "elo_drop", "elo_trend", "n_fights",
    # sample-size-shrunk and opponent-adjusted rates
    "slpm_shrunk", "sapm_shrunk", "td_shrunk", "adj_off", "adj_def",
]

# Elo settings: standard logistic Elo, larger K for finishes.
ELO_START = 1500.0
ELO_K = 32.0
ELO_K_FINISH = 40.0

# Differential features fed to the model (A minus B for each).
DIFF_FEATURES = [f"{c}_diff" for c in SNAPSHOT_COLS if c != "stance_code"]
MODEL_FEATURES = DIFF_FEATURES + ["southpaw_diff"]

# How a fight ends depends on both fighters together, not on who has the edge,
# so the method model sees each stat's pair total and pair gap (order-free).
METHOD_STATS = [
    "ko_per_fight", "sub_per_fight", "ko_loss_rate", "avg_minutes", "slpm", "sapm",
    "td_avg", "sub_avg", "kd_avg", "kd_abs", "ctrl_avg", "str_def", "td_def", "age",
    "height", "n_fights", "weight_lbs", "womens",
]
METHOD_FEATURES = [f"{s}_{kind}" for s in METHOD_STATS for kind in ("sum", "gap")]

MIN_PRIOR_FIGHTS = 2  # both fighters need this many prior UFC fights
# Roughly league-average sig. strikes and takedowns per minute, and the number
# of minutes of that average mixed into the shrunk rates.
LEAGUE_SLPM, LEAGUE_TDPM, SHRINK_MINUTES = 3.3, 0.1, 5.0
MAX_LAYOFF_DAYS = 900


def _parse_of(value):
    """'23 of 38' -> (23, 38)."""
    if isinstance(value, str):
        m = re.match(r"\s*(\d+)\s+of\s+(\d+)", value)
        if m:
            return int(m.group(1)), int(m.group(2))
    return 0, 0


def _parse_ctrl(value):
    """'1:44' -> seconds."""
    if isinstance(value, str) and ":" in value:
        try:
            mins, secs = value.strip().split(":")
            return int(mins) * 60 + int(secs)
        except ValueError:
            return 0
    return 0


def _parse_height(value):
    """`5' 11"` -> inches."""
    if isinstance(value, str):
        m = re.match(r"\s*(\d+)'\s*(\d+)", value)
        if m:
            return int(m.group(1)) * 12 + int(m.group(2))
    return np.nan


def _parse_reach(value):
    """'72"' -> inches."""
    if isinstance(value, str):
        m = re.match(r"\s*(\d+)", value)
        if m:
            return float(m.group(1))
    return np.nan


def _fight_seconds(round_num, time_str):
    """Total fight duration assuming 5-minute rounds."""
    try:
        completed = (int(round_num) - 1) * 300
    except (TypeError, ValueError):
        return 300.0
    mins, secs = 0, 0
    if isinstance(time_str, str) and ":" in time_str:
        try:
            mins, secs = (int(x) for x in time_str.strip().split(":"))
        except ValueError:
            pass
    return float(max(completed + mins * 60 + secs, 60))


def load_raw():
    events = pd.read_csv(f"{DATA_DIR}/ufc_event_details.csv")
    results = pd.read_csv(f"{DATA_DIR}/ufc_fight_results.csv")
    stats = pd.read_csv(f"{DATA_DIR}/ufc_fight_stats.csv")
    fighters = pd.read_csv(f"{DATA_DIR}/ufc_fighter_tott.csv")
    for df, cols in ((events, ["EVENT"]), (results, ["EVENT", "BOUT", "OUTCOME", "METHOD"]),
                     (stats, ["EVENT", "BOUT", "FIGHTER"]), (fighters, ["FIGHTER"])):
        for c in cols:
            df[c] = df[c].astype(str).str.strip()
    return events, results, stats, fighters


# Upper limit in lbs. Longer names first: "Light Heavyweight" contains "Heavyweight".
WEIGHT_CLASSES = [
    ("Light Heavyweight", 205), ("Strawweight", 115), ("Flyweight", 125),
    ("Bantamweight", 135), ("Featherweight", 145), ("Lightweight", 155),
    ("Welterweight", 170), ("Middleweight", 185), ("Heavyweight", 265),
]
# Namesakes listed at least this far apart are treated as two different people.
NAMESAKE_GAP_LBS = 30


def weight_limit(weightclass):
    """'UFC Flyweight Title Bout' -> 125; None for catch/open weight."""
    return next((lbs for name, lbs in WEIGHT_CLASSES if name in str(weightclass)), None)


def _listed_weight(value):
    m = re.match(r"\s*(\d+)", str(value))
    return int(m.group(1)) if m else None


def build_fighter_attributes(fighters):
    """name -> list of attribute dicts, one per distinct person with that name."""
    by_name = {}
    for _, row in fighters.iterrows():
        dob = pd.to_datetime(str(row["DOB"]).strip(), errors="coerce", format="mixed")
        stance = row["STANCE"] if isinstance(row["STANCE"], str) else ""
        by_name.setdefault(row["FIGHTER"], []).append({
            "height": _parse_height(row["HEIGHT"]),
            "reach": _parse_reach(row["REACH"]),
            "stance": stance.strip(),
            "dob": dob,
            "weight": _listed_weight(row["WEIGHT"]),
        })

    def completeness(a):
        return sum(pd.notna(a[k]) and a[k] != "" for k in ("height", "reach", "stance", "dob"))

    attrs = {}
    for name, entries in by_name.items():
        people = []
        for entry in sorted(entries, key=completeness, reverse=True):
            if all(entry["weight"] and p["weight"]
                   and abs(entry["weight"] - p["weight"]) >= NAMESAKE_GAP_LBS for p in people):
                people.append(entry)
        attrs[name] = people
    return attrs


def _which_person(people, weightclass):
    """Index of the namesake whose listed weight is closest to the bout's class."""
    lbs = weight_limit(weightclass)
    if len(people) < 2 or lbs is None:
        return 0
    return min(range(len(people)), key=lambda i: abs(people[i]["weight"] - lbs))


def fighter_keys(results, attrs):
    """Returns key(name, weightclass) -> (career key, attributes). Keys are the
    plain name unless two namesakes have both fought in the UFC."""
    seen = {}
    for bout, weightclass in zip(results["BOUT"], results["WEIGHTCLASS"]):
        for name in (f.strip() for f in bout.split(" vs. ")):
            seen.setdefault(name, set()).add(_which_person(attrs.get(name, []), weightclass))

    def key(name, weightclass):
        people = attrs.get(name, [])
        i = _which_person(people, weightclass)
        person = people[i] if people else {}
        if len(seen.get(name, ())) > 1:
            return f"{name} ({person['weight']} lbs)", person
        return name, person

    return key


def aggregate_fight_stats(stats):
    """Sum per-round rows into one row per (event, bout, fighter)."""
    parsed = stats.copy()
    sig = parsed["SIG.STR."].map(_parse_of)
    td = parsed["TD"].map(_parse_of)
    parsed["sig_landed"] = [x[0] for x in sig]
    parsed["sig_att"] = [x[1] for x in sig]
    parsed["td_landed"] = [x[0] for x in td]
    parsed["td_att"] = [x[1] for x in td]
    for column, source in (("head_landed", "HEAD"), ("ground_landed", "GROUND")):
        parsed[column] = [_parse_of(v)[0] for v in parsed[source]]
    parsed["kd"] = pd.to_numeric(parsed["KD"], errors="coerce").fillna(0)
    parsed["sub_att"] = pd.to_numeric(parsed["SUB.ATT"], errors="coerce").fillna(0)
    parsed["ctrl_sec"] = parsed["CTRL"].map(_parse_ctrl)
    agg = parsed.groupby(["EVENT", "BOUT", "FIGHTER"], as_index=False)[
        ["sig_landed", "sig_att", "td_landed", "td_att", "head_landed", "ground_landed",
         "kd", "sub_att", "ctrl_sec"]
    ].sum()
    return {(r.EVENT, r.BOUT, r.FIGHTER): r for r in agg.itertuples(index=False)}


def _method_class(method):
    """Collapse the METHOD string into KO / Sub / Dec."""
    if "KO/TKO" in method:
        return "KO"
    if "Submission" in method:
        return "Sub"
    return "Dec"


def _new_career():
    return {
        "n": 0, "wins": 0, "losses": 0, "streak": 0, "elo": ELO_START,
        "sig_landed": 0.0, "sig_absorbed": 0.0, "td": 0.0, "sub_att": 0.0,
        "kd": 0.0, "ctrl": 0.0, "seconds": 0.0, "total_seconds": 0.0, "ko_wins": 0, "sub_wins": 0,
        "attrs": {},
        "sig_att": 0.0, "sig_absorbed_att": 0.0, "td_att": 0.0, "td_absorbed": 0.0,
        "td_absorbed_att": 0.0, "kd_absorbed": 0.0, "ctrl_absorbed": 0.0,
        "head_absorbed": 0.0, "ground": 0.0, "ko_losses": 0, "results": [],
        "opp_elo_sum": 0.0, "elo_history": [ELO_START], "adj_off": 0.0, "adj_def": 0.0,
        "last_date": None, "weight_lbs": np.nan, "womens": 0.0,
    }


def _snapshot(career, attrs, fight_date):
    """Pre-fight feature snapshot for one fighter."""
    minutes = career["seconds"] / 60.0
    age = np.nan
    dob = attrs.get("dob")
    if dob is not None and pd.notna(dob):
        age = (fight_date - dob).days / 365.25
    wins, losses = career["wins"], career["losses"]
    history = career["elo_history"]
    peak = max(history)
    last = career["last_date"]
    shrunk_minutes = minutes + SHRINK_MINUTES

    def per_minute(key, scale=1.0):
        return career[key] / minutes * scale if minutes > 0 else 0.0

    fights = career["n"] or 1
    return {
        "ko_per_fight": career["ko_wins"] / fights,
        "sub_per_fight": career["sub_wins"] / fights,
        "ko_loss_rate": career["ko_losses"] / fights,
        "avg_minutes": career["total_seconds"] / 60.0 / fights,
        # From the previous bout: the app doesn't know the next one's class.
        "weight_lbs": career["weight_lbs"],
        "womens": career["womens"],
        # Smoothed toward typical values so a 1-for-1 debut isn't "100%".
        "str_acc": (career["sig_landed"] + 45) / (career["sig_att"] + 100),
        "str_def": 1 - (career["sig_absorbed"] + 45) / (career["sig_absorbed_att"] + 100),
        "td_acc": (career["td"] + 2) / (career["td_att"] + 5),
        "td_def": 1 - (career["td_absorbed"] + 2) / (career["td_absorbed_att"] + 5),
        "layoff": np.nan if last is None else float(min((fight_date - last).days, MAX_LAYOFF_DAYS)),
        "ko_losses": float(career["ko_losses"]),
        "kd_abs": per_minute("kd_absorbed", 15),
        "head_abs": per_minute("head_absorbed"),
        "ctrl_abs": per_minute("ctrl_absorbed"),
        "ground": per_minute("ground"),
        "recent_form": float(np.mean(career["results"][-3:])) if career["results"] else 0.5,
        "opp_elo": career["opp_elo_sum"] / career["n"] if career["n"] else ELO_START,
        "elo_peak": peak,
        "elo_drop": peak - career["elo"],
        "elo_trend": career["elo"] - history[-4 if len(history) > 3 else 0],
        "slpm_shrunk": (career["sig_landed"] + LEAGUE_SLPM * SHRINK_MINUTES) / shrunk_minutes,
        "sapm_shrunk": (career["sig_absorbed"] + LEAGUE_SLPM * SHRINK_MINUTES) / shrunk_minutes,
        "td_shrunk": (career["td"] + LEAGUE_TDPM * SHRINK_MINUTES) / shrunk_minutes * 15,
        # Output relative to what each opponent usually allows / throws.
        "adj_off": career["adj_off"] / shrunk_minutes,
        "adj_def": career["adj_def"] / shrunk_minutes,
        "height": attrs.get("height", np.nan),
        "reach": attrs.get("reach", np.nan),
        "age": age,
        "stance_code": 1.0 if attrs.get("stance") == "Southpaw" else 0.0,
        "wins": float(wins),
        "losses": float(losses),
        "win_streak": float(career["streak"]),
        "elo": career["elo"],
        "slpm": career["sig_landed"] / minutes if minutes > 0 else 0.0,
        "sapm": career["sig_absorbed"] / minutes if minutes > 0 else 0.0,
        "td_avg": career["td"] / minutes * 15 if minutes > 0 else 0.0,
        "sub_avg": career["sub_att"] / minutes * 15 if minutes > 0 else 0.0,
        "kd_avg": career["kd"] / minutes * 15 if minutes > 0 else 0.0,
        "ctrl_avg": career["ctrl"] / minutes if minutes > 0 else 0.0,
        "ko_rate": career["ko_wins"] / wins if wins > 0 else 0.0,
        "sub_rate": career["sub_wins"] / wins if wins > 0 else 0.0,
        "n_fights": float(career["n"]),
    }


def diff_row(a, b):
    """Differential feature dict from two snapshots (A minus B)."""
    row = {}
    for c in SNAPSHOT_COLS:
        if c == "stance_code":
            continue
        row[f"{c}_diff"] = a[c] - b[c]
    row["southpaw_diff"] = a["stance_code"] - b["stance_code"]
    return row


def method_row(a, b):
    """Order-free matchup features for the finish-type model."""
    row = {}
    for s in METHOD_STATS:
        row[f"{s}_sum"] = a[s] + b[s]
        row[f"{s}_gap"] = abs(a[s] - b[s])
    return row


def build_dataset(seed=42, raw=None):
    """Returns (train_df, latest fighter snapshots)."""
    events, results, stats, fighters = raw or load_raw()
    attrs = build_fighter_attributes(fighters)
    stat_lookup = aggregate_fight_stats(stats)

    events["date"] = pd.to_datetime(events["DATE"].astype(str).str.strip(),
                                    errors="coerce", format="mixed")
    event_dates = dict(zip(events["EVENT"], events["date"]))

    results["date"] = results["EVENT"].map(event_dates)
    results = results.dropna(subset=["date"])
    results = results[results["date"] <= pd.Timestamp.now()]
    # The file is newest-first with the main event first. Reverse before a stable
    # sort so one-night tournament rounds replay in the order they happened.
    results = results.iloc[::-1].sort_values("date", kind="stable").reset_index(drop=True)
    key_of = fighter_keys(results, attrs)

    careers = {}
    rows = []
    rng = np.random.RandomState(seed)

    for r in results.itertuples(index=False):
        bout_fighters = [f.strip() for f in r.BOUT.split(" vs. ")]
        if len(bout_fighters) != 2:
            continue
        n1, n2 = bout_fighters
        f1, a1 = key_of(n1, r.WEIGHTCLASS)
        f2, a2 = key_of(n2, r.WEIGHTCLASS)
        outcome = r.OUTCOME.strip()
        decided = outcome in ("W/L", "L/W")
        winner = {"W/L": f1, "L/W": f2}.get(outcome)

        c1 = careers.setdefault(f1, _new_career())
        c2 = careers.setdefault(f2, _new_career())
        c1["attrs"], c2["attrs"] = a1, a2

        if decided and c1["n"] >= MIN_PRIOR_FIGHTS and c2["n"] >= MIN_PRIOR_FIGHTS:
            s1 = _snapshot(c1, a1, r.date)
            s2 = _snapshot(c2, a2, r.date)
            # Randomize corner assignment to avoid label bias.
            if rng.rand() < 0.5:
                a, b, fa, fb = s1, s2, f1, f2
            else:
                a, b, fa, fb = s2, s1, f2, f1
            row = {"fight_id": str(getattr(r, "URL", "")).strip()[-16:],
                   "fighter_a": fa, "fighter_b": fb, "date": r.date,
                   "label": 1 if winner == fa else 0,
                   "method": _method_class(str(r.METHOD))}
            row.update(diff_row(a, b))
            row.update(method_row(a, b))
            rows.append(row)

        # Draws and no-contests still count as cage time and strikes.
        seconds = _fight_seconds(r.ROUND, r.TIME)
        method = str(r.METHOD)
        # Opponent's rating and typical output going into this bout.
        before = {
            key: (c["elo"],
                  c["sig_landed"] * 60 / c["seconds"] if c["seconds"] else LEAGUE_SLPM,
                  c["sig_absorbed"] * 60 / c["seconds"] if c["seconds"] else LEAGUE_SLPM)
            for key, c in ((f1, c1), (f2, c2))
        }
        for me, name, opp_name, opp in ((f1, n1, n2, f2), (f2, n2, n1, f1)):
            career = careers[me]
            opp_elo, opp_slpm, opp_sapm = before[opp]
            mine = stat_lookup.get((r.EVENT, r.BOUT, name))
            theirs = stat_lookup.get((r.EVENT, r.BOUT, opp_name))
            career["n"] += 1
            career["total_seconds"] += seconds
            career["weight_lbs"] = weight_limit(r.WEIGHTCLASS) or career["weight_lbs"]
            career["womens"] = float("Women" in str(r.WEIGHTCLASS))
            career["last_date"] = r.date
            career["opp_elo_sum"] += opp_elo
            # Rates are per minute of fights that actually have stats.
            if mine is not None and theirs is not None:
                career["seconds"] += seconds
                career["sig_landed"] += mine.sig_landed
                career["td"] += mine.td_landed
                career["sub_att"] += mine.sub_att
                career["kd"] += mine.kd
                career["ctrl"] += mine.ctrl_sec
                career["sig_absorbed"] += theirs.sig_landed
                career["sig_att"] += mine.sig_att
                career["sig_absorbed_att"] += theirs.sig_att
                career["td_att"] += mine.td_att
                career["td_absorbed"] += theirs.td_landed
                career["td_absorbed_att"] += theirs.td_att
                career["kd_absorbed"] += theirs.kd
                career["ctrl_absorbed"] += theirs.ctrl_sec
                career["head_absorbed"] += theirs.head_landed
                career["ground"] += mine.ground_landed
                career["adj_off"] += mine.sig_landed - opp_sapm * seconds / 60
                career["adj_def"] += opp_slpm * seconds / 60 - theirs.sig_landed
            if not decided:
                continue
            if me == winner:
                career["wins"] += 1
                career["results"].append(1)
                career["streak"] = max(career["streak"], 0) + 1
                if "KO/TKO" in method:
                    career["ko_wins"] += 1
                elif "Submission" in method:
                    career["sub_wins"] += 1
            else:
                career["losses"] += 1
                career["results"].append(0)
                career["ko_losses"] += "KO/TKO" in method
                career["streak"] = min(career["streak"], 0) - 1

        # Elo: a draw scores half; a no-contest moves nothing.
        score = {"W/L": 1.0, "L/W": 0.0, "D/D": 0.5}.get(outcome)
        if score is not None:
            finish = "KO/TKO" in method or "Submission" in method
            expected = 1.0 / (1.0 + 10 ** ((c2["elo"] - c1["elo"]) / 400.0))
            delta = (ELO_K_FINISH if finish else ELO_K) * (score - expected)
            c1["elo"] += delta
            c2["elo"] -= delta
            c1["elo_history"].append(c1["elo"])
            c2["elo_history"].append(c2["elo"])

    columns = ["fight_id", "fighter_a", "fighter_b", "date", "label", "method", *MODEL_FEATURES, *METHOD_FEATURES]
    # Unknown attributes stay NaN; the models impute "no difference".
    df = pd.DataFrame(rows, columns=columns)

    # Latest snapshot per fighter, for the app's lookup database.
    now = pd.Timestamp.now()
    snapshots = {}
    for name, career in careers.items():
        if career["n"] < 1:
            continue
        snap = _snapshot(career, career["attrs"], now)
        snap["name"] = name
        snapshots[name] = snap
    return df, snapshots


def save_fighter_db(snapshots, path=f"{DATA_DIR}/fighters.json"):
    clean = {}
    for name, snap in snapshots.items():
        clean[name] = {
            k: v if isinstance(v, str) else None if pd.isna(v) else round(float(v), 3)
            for k, v in snap.items()
        }
    with open(path, "w") as f:
        json.dump(clean, f, allow_nan=False)
    return path


if __name__ == "__main__":
    df, snapshots = build_dataset()
    df.to_csv(f"{DATA_DIR}/training_data.csv", index=False)
    save_fighter_db(snapshots)
    print(f"Training rows: {len(df)}")
    print(f"Date range: {df['date'].min()} -> {df['date'].max()}")
    print(f"Fighter snapshots: {len(snapshots)}")
    print(f"Label balance: {df['label'].mean():.3f}")
