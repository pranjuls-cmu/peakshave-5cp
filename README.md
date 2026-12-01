# PeakShave: forecasting PJM 5CP peak days so large buildings can cut capacity charges

**Question:** Can we tell a large building, the morning before, that today will be one of PJM's 5 summer coincident peaks (5CP), so it can curtail and cut next year's capacity charge?

## Headline results (walk-forward backtest, 10 summers 2017–2026, 50 peak days)
| Approach (threshold learned from past summers only) | Alerts / summer | Peak days caught (of 5) | Value for a 2 MW curtailment |
|---|---|---|---|
| **PeakShave model** | **8.6** | **4.1 (41 of 50 = 82%)** | **$194.5K / yr** |
| Grid forecast threshold (PJM DA forecast vs last year's 5CP) | 8.3 | 4.0 | $189.8K / yr |
| "It's hot" rule (heat index, day-ahead temp forecast) | 10.8 | 3.9 | $187.0K / yr |
| Perfect foresight | 5 | 5 | $237.3K / yr |

* Last 4 summers (2023–2026): 20 of 20 peaks caught. **Summer 2026: 5 of 5 with 8 alerts.**
* Our derived 2026 peak days match PJM's official 5CP list exactly (Jul 1, 2, 15, 16, Sep 1).
* 88% of 5CP peaks fall between 4 and 6 PM ET (hours ending 17–18).
* Day-ahead peak forecast error: PJM's forecast 2.0%, our weather model 3.8%, naive 5.8%.
* Value = 2 MW × (caught/5) × $325/MW-day × 365. $325/MW-day is the PJM 2028/29 auction price.

**Honest caveats (be ready for these in Q&A):**
* At equal alert counts the simple grid-forecast threshold is about as good as our ML model, and slightly better on the trade-off curve below 10 alerts. Most of the signal is PJM's own day-ahead forecast. Our value is the season-aware decision layer, alert budgeting, dollar framing and the building workflow, not a better grid forecast.
* Load source is EIA-930 PJM demand, a close proxy for PJM's settlement "unrestricted" load. Three telemetry spikes in 2020 were cleaned.
* Weather inputs use actual temperatures plus simulated day-ahead forecast error (N(0, 2.5°F), 20 runs).
* We tested a week-ahead weather outlook feature. It made results worse (5-day forecasts are too noisy), so we dropped it.

## Method
1. **Stage 1: day-ahead peak-load forecast.** Gradient boosting on forecast temperature and heat index, yesterday's load, day of week and season. Walk-forward: each summer is predicted from earlier summers only.
2. **Stage 2: 5CP probability.** Logistic regression on three inputs:
   * how far today's forecast exceeds last summer's 5CP level;
   * how far it exceeds the season's current 5th-highest peak (known each morning);
   * how much of the season is left.

   The input load is PJM's day-ahead forecast, with our model as fallback. The alert cutoff is set from past summers to give about 10 alerts per summer.
3. **Eligibility:** non-holiday weekdays, June 1 to September 30. Excludes July 4 (observed) and Labor Day.

## Files
* `data/pjm_summer_daily.csv`: 1,434 summer days (daily peak, PJM DA forecast, peak hour, temperatures)
* `fetch_data.py`: rebuilds the data from EIA + Open-Meteo (no keys)
* `backtest.py`: the full backtest; writes `results/summary.json` etc. (about 90 s)
* `charts.py`: slide charts in `charts/`
* `results/backtest_daily.csv`: daily probabilities, alerts and 5CP labels

Run: `pip install pandas numpy scikit-learn matplotlib requests` then `python backtest.py && python charts.py`
