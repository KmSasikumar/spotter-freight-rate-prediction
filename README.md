# Freight Rate Prediction — Spotter ML Engineer Assessment

Predict the posted rate (USD) for truck loads from lane, equipment, weight,
date and market features. Built for Spotter's Machine Learning Engineer
assessment (December 2026).

**Candidate:** Komma Sasikumar Yadav

## Results (time-based holdout: train Jan–Aug 2025, validate Sep–Oct 2025)

| Model | RMSE | MAE | R² | MAPE |
|---|---|---|---|---|
| Median-rate baseline | $1,569 | $1,149 | −0.06 | 70.1% |
| Distance × median $/mile | $684 | $257 | 0.799 | 11.6% |
| Ridge (log target) | $726 | $264 | 0.774 | 11.1% |
| Random forest (log target) | $647 | $150 | 0.821 | 6.8% |
| **Gradient boosting (log target)** | **$641** | **$131** | **0.824** | **5.5%** |

Selected model: histogram gradient boosting on `log1p(posted_rate)`.
The final model was refit on all January–October 2025 data before predicting
the 12,000 November–December loads and the December chart inputs.

## How to run

Place the assessment files in `data/` (they are Spotter's data and are not
committed here): `train-test.csv`, `validation.csv`,
`december-chart-inputs.csv`.

```bash
pip install -r requirements.txt
python train.py
python score.py --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
```

`train.py` trains and validates the model, writes
`validation_predictions.csv` (12,000 rows) and fills
`data/december_chart_inputs.csv` (31 rows). `score.py` (provided by Spotter)
validates both files and creates `scorer_results/candidate_december.png`.

## Approach

- **Validation:** a time-based holdout (train Jan–Aug, validate Sep–Oct)
  instead of a random split, because the real task predicts November–December
  loads strictly after the training window. A random split would leak lanes
  and seasonal patterns and overstate performance.
- **Target:** the model trains on `log1p(posted_rate)` (target skew 1.90,
  median $2,031, max $25,533) and predictions are exponentiated back, so
  every prediction is positive.
- **Features:** distance, weight, market index, quote signal, pickup/delivery
  coordinates, haversine distance, coordinate differences, equipment
  (Dry Van / Reefer / Flatbed), month, day, day of year, day of week, weekend
  flag, and interactions (distance × market index, distance × quote signal,
  weight per mile).
- **Data-quality fixes:**
  - Negative weights (down to −47,500 lb) are impossible payloads — treated
    as missing and filled with the training median.
  - Missing weight (300 train rows) and market index (374 rows) filled with
    training medians; no rows dropped.
  - 8 cities in the Nov–Dec loads never appear in training, so city identity
    is not a feature — lanes use coordinates, which generalise to new cities.
  - December chart inputs carry no market index, quote signal or coordinates:
    city coordinates are looked up from training lanes and the two signals
    are set to their December validation-period medians.

## Files

- `train.py` — training, validation, prediction (the full pipeline)
- `eda.py` — exploratory analysis
- `score.py` — Spotter's provided scorer / December chart generator
- `requirements.txt` — dependencies
- `data/december_chart_inputs.csv` — the 31 filled December predictions
- `outputs/` (generated, not committed) — `metrics.json`, `model.joblib`

## Deliverables submitted

- This repository
- `validation_predictions.csv` (12,000 rows: `load_id,predicted_rate`)
- PDF report with validation results and the December chart
- 2–3 minute walkthrough video
