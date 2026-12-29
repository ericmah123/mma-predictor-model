"""AI-generated fight analysis via the Google Gemini free tier.

Requires the GEMINI_API_KEY environment variable. The prompt is built
strictly from the model's own prediction payload so the blurb stays
grounded in the data.
"""

import os
import re
import time

import requests

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    "models/gemini-flash-latest:generateContent"
)
TIMEOUT_SECONDS = 30
RETRY_DELAY_SECONDS = 2
MAX_ATTEMPTS = 3
RETRY_STATUS = {429, 503}


class JustificationUnavailable(Exception):
    """GEMINI_API_KEY is not configured."""


class JustificationFailed(Exception):
    """The upstream Gemini call failed."""


def build_caveats(result, snapshots=None):
    """Plain-language reliability warnings, computed here so Gemini can't skip them."""
    a, b = result["fighter_a"], result["fighter_b"]
    notes = []
    top = max(a["prob"], b["prob"])
    if top < 0.58:
        notes.append(f"The model sees this as close to a coin flip ({top:.0%} for the favorite).")
    fights = result.get("fights", {})
    for key, f in (("a", a), ("b", b)):
        n = fights.get(key)
        if n is not None and n < 4:
            notes.append(f"{f['name']} has only {n} UFC fight{'' if n == 1 else 's'} on record, so their stats are thin.")
    if snapshots:
        wa, wb = (s.get("weight_lbs") for s in snapshots)
        ga, gb = (s.get("womens") for s in snapshots)
        # NaN (unknown class) is never equal to itself, so compare only known ones.
        if ga != gb or (wa == wa and wb == wb and wa != wb):
            notes.append("These fighters last competed in different divisions. The model learned "
                         "almost entirely from same-division fights and ignores the size gap.")
    return notes


def build_prompt(result):
    a, b = result["fighter_a"], result["fighter_b"]
    favorite = a if a["prob"] >= b["prob"] else b
    method = result.get("method", {})

    stat_lines = []
    for row in result["comparison"]:
        favors = {"a": a["name"], "b": b["name"]}.get(row["favors"], "even")
        stat_lines.append(
            f"- {row['stat']}: {a['name']} {'unknown' if row['a'] is None else row['a']}"
            f" vs {b['name']} {'unknown' if row['b'] is None else row['b']}"
            f" (favors {favors})"
        )

    factors = result.get("key_factors", [])
    factors_block = ""
    if factors:
        factors_block = (
            "Biggest drivers of the model's pick (impact on win probability, "
            "positive = toward " + a["name"] + "):\n"
            + "\n".join(f"- {f['factor']}: {f['impact']:+.1%}" for f in factors) + "\n"
        )
    caveats = list(result.get("caveats") or build_caveats(result))
    acc = result.get("model_accuracy")
    if acc:
        caveats.append(f"In backtests on past fights this model picked the winner about {acc:.0%} of the time.")
    caveats_block = (
        "Reliability notes (work the relevant ones into the SUMMARY; do not "
        "overstate certainty):\n" + "\n".join(f"- {c}" for c in caveats) + "\n"
    ) if caveats else ""

    return (
        "You are an MMA analyst. A statistical model compared two UFC fighters.\n\n"
        f"Matchup: {a['name']} (UFC record {a['record']}) vs "
        f"{b['name']} (UFC record {b['record']})\n"
        f"Model win probability: {a['name']} {a['prob']:.0%}, {b['name']} {b['prob']:.0%}\n"
        f"Likely finish: KO/TKO {method.get('KO', 0):.0%}, "
        f"Submission {method.get('Sub', 0):.0%}, Decision {method.get('Dec', 0):.0%}\n"
        "Stat comparison:\n" + "\n".join(stat_lines) + "\n"
        + factors_block + caveats_block + "\n"
        "Respond with exactly three labeled lines, in this exact order, and "
        "nothing before, between, or after them (no markdown, no headers, no "
        "bullet points, no extra commentary):\n"
        f"SUMMARY: <3-4 sentences explaining why the model favors {favorite['name']}, "
        "referencing the biggest drivers and statistics above, and noting any reliability caveat>\n"
        f"A_PATH: <one short sentence, 20 words or fewer, on {a['name']}'s clearest "
        "path to victory in this fight, grounded only in the stats above>\n"
        f"B_PATH: <one short sentence, 20 words or fewer, on {b['name']}'s clearest "
        "path to victory in this fight, grounded only in the stats above>\n\n"
        "Each labeled field must be plain text on a single line with no internal "
        "line breaks. Do not invent facts, fights, or injuries not present in "
        "the data. Write for a fan, not a statistician."
    )


_LABEL_PATTERN = re.compile(
    r"^[\s*_#-]*(SUMMARY|A_PATH|B_PATH)[\s*_#-]*:\s*\**\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)
_KEY_MAP = {"summary": "summary", "a_path": "path_a", "b_path": "path_b"}


def parse_justification(text):
    """Parse the SUMMARY/A_PATH/B_PATH labeled Gemini response into a dict
    with keys "summary", "path_a", "path_b". Falls back to treating the whole
    response as the summary if the model didn't follow the label format, so a
    formatting slip never takes down the feature.
    """
    result = {"summary": "", "path_a": "", "path_b": ""}
    matches = list(_LABEL_PATTERN.finditer(text))
    if not matches:
        result["summary"] = text.strip()
        return result

    for i, m in enumerate(matches):
        key = _KEY_MAP.get(m.group(1).lower())
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        value = " ".join((m.group(2) + text[m.end():end]).split())
        if key and value:
            result[key] = value

    if not result["summary"]:
        result["summary"] = text.strip()
    return result


def _call_gemini(api_key, prompt):
    resp = requests.post(
        GEMINI_URL,
        headers={"x-goog-api-key": api_key},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _is_transient(exc):
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    return isinstance(exc, requests.HTTPError) and exc.response.status_code in RETRY_STATUS


def generate_justification(result):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise JustificationUnavailable()

    prompt = build_prompt(result)

    # Free-tier Gemini often returns 503 "high demand" or times out briefly.
    # shortcut: worst case is MAX_ATTEMPTS * TIMEOUT_SECONDS if every try times out.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text = _call_gemini(api_key, prompt)
            break
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            body = exc.response.text[:500] if isinstance(exc, requests.HTTPError) else "n/a"
            if attempt == MAX_ATTEMPTS or not _is_transient(exc):
                raise JustificationFailed(f"{exc!r} - body: {body}") from exc
            print(f"[justify] Gemini attempt {attempt} failed, retrying: {exc!r}", flush=True)
            time.sleep(RETRY_DELAY_SECONDS * attempt)

    return parse_justification(text)
