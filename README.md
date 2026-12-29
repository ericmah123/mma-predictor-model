# MMA Fight Predictor

Predict UFC fight outcomes head-to-head. Pick two fighters by name and get
win probabilities from a model trained on
**thousands of real UFC fight results** (1997–present).

## How it works

1. **Real data** — fight results, per-round stats, and fighter attributes
   scraped from ufcstats.com (via the pre-scraped CSVs published by
   [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats)).
2. **Leakage-free features** — fights are replayed in chronological order and
   each fighter is snapshotted *before* every fight: striking and takedown
   accuracy and defence, opponent-adjusted output, Elo and strength of
   schedule, durability, form, layoff and physical attributes.
3. **Win model** — logistic regression on the *differences* between the two
   fighters. It beat gradient boosting in backtests, and swapping the fighters
   mirrors the probability. The UI shows which feature groups drove each pick.
4. **Finish-type model** — KO/TKO, submission or decision, from the pair's
   combined stats, the gap between them, and their weight class.
5. **Honest evaluation** — a walk-forward backtest trains on everything before
   each year since 2019 and scores that year.

**Backtest** (2,599 fights, data through December 2026):

| Metric | Value |
|---|---|
| Winner accuracy | 64.3% |
| Log loss | 0.636 |
| Finish-type log loss | 0.952 (class frequencies alone: 1.010) |

MMA is volatile. These are modest edges, not certainties. Current numbers are
in `mma_predictor/data/model_metrics.json`; rerun the backtest alone with
`python -m mma_predictor.models.backtest`.

## Model vs the betting market

On 2,429 fights (2019 to October 2026), each predicted using only earlier fights:

| Picker | Winners picked | Log loss (lower is better) |
|---|---|---|
| This model | 65.0% | 0.632 |
| Opening betting favorite | 65.8% | 0.621 |
| Closing betting favorite | 68.1% | 0.604 |

The model's features and settings were chosen on this same period, so its
numbers are slightly flattering. This is not betting advice. To regenerate
`market.json`, download the CSV below and run
`python -m mma_predictor.models.market path/to/ufc_all_fights_wide.csv`.

Odds data: Noah Bair, [UFC Data](https://github.com/nlbair/ufc-data),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); odds originally from
BestFightOdds. `market.json` is derived from it (vig removed, fights with a
50/50 line or no winner dropped).

## Stack

- **Model**: scikit-learn logistic regression
- **Backend**: Flask JSON API (`/api/fighters`, `/api/predict`, `/api/meta`)
- **Frontend**: React + TypeScript (Vite); run `npm install && npm run build`
  in `frontend/` before `python app.py`

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Train the models first (model files are gitignored; the data CSVs ship with
the repo — this rebuilds the training set, fighter DB, and both models in a
couple of minutes):

```bash
python -m mma_predictor.models.main
```

Then run the app:

```bash
python app.py
# open http://127.0.0.1:5000
```

Refresh the underlying data by re-downloading the CSVs in
`mma_predictor/data/` from
[Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats),
then retrain.

## API

```bash
# Search fighters by name
curl 'http://127.0.0.1:5000/api/fighters?q=jones'

# Predict a matchup (win probs + likely finish + stat comparison)
curl -X POST http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"fighter_a": "Jon Jones", "fighter_b": "Stipe Miocic"}'

# AI-generated analysis of the pick (requires GEMINI_API_KEY)
curl -X POST http://127.0.0.1:5000/api/justify \
  -H 'Content-Type: application/json' \
  -d '{"fighter_a": "Jon Jones", "fighter_b": "Stipe Miocic"}'
```

## AI justification (optional)

The "✨ Explain this pick" button asks Google Gemini (free tier) for a short
analyst-style blurb grounded in the model's own numbers. To enable it, get a
free API key from https://aistudio.google.com/apikey and add it to a `.env`
file in the repo root:

```
GEMINI_API_KEY=your-key
```

Then run the app as usual (`python app.py`) — it's loaded automatically via
`python-dotenv`.

Without the key the app works normally — the button simply hides.

## Disclaimer

Predictions are informed estimates from historical statistics — not betting
advice. MMA is one of the most volatile sports to predict.
