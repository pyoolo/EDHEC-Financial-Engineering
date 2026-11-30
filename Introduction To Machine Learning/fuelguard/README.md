# FuelGuard: forecasting volatility with machine learning to hedge diesel costs for small Italian hauliers

Group project, *Introduction to Machine Learning*, MSc in Financial Engineering, EDHEC Business School (2026–2027).

**Product.** A monthly signal, offered by a bank to its SME transport clients. It forecasts next month's
diesel volatility and turns it into:

1. **a hedge ratio**: lock 0%, 50% or 100% of next month's diesel;
2. **a 95% worst case**: "5% chance that next month costs more than X% above the price you can fix today".

**Report:** [`paper/main.pdf`](paper/main.pdf), 8 pages plus references and appendix.

## How to run

```bash
pip install -r requirements.txt
python scripts/run_all.py      # steps 01 -> 04, about 15 minutes on a laptop (2 cores)
python -m pytest -q            # leakage tests
cd paper && latexmk -pdf main.tex   # optional: rebuild the report from the new results
```

Order of execution:

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `scripts/01_build_dataset.py` | Builds the target (next-month realised volatility) and 30 features for 22 markets, plus the diesel cost in EUR/litre | ~1 min |
| 2 | `scripts/02_validation_design.py` | Chooses the ML design on a validation period (2010–2011) that precedes all test years | ~1 min |
| 3 | `scripts/03_walk_forward.py` | Walk-forward 2012–2026: benchmarks (random walk, HAR, HAR-IV) and ML models (Lasso, random forest, gradient boosting, neural network) | ~12 min |
| 4 | `scripts/04_evaluate.py` | Accuracy and Diebold–Mariano tests, diesel hedging backtest, 95% bound, all figures and tables | ~1 min |

`scripts/00_build_data_file.py` is optional. It rebuilds the data file from the original Bloomberg/ECB
downloads, which are not included. Seeds are fixed, so a rerun reproduces every number in the report.

## Data

**One file: `data/fuelguard_data.csv`**, with 111,020 rows (one per market and trading day, 2007–2026) and 21 columns:

- 15 Bloomberg variables per market: open, high, low, settlement, volume, 2nd-month price, and the
  30-day implied volatility at 7 strikes plus the 1st- and 2nd-month at-the-money volatility;
- 3 common risk series: VIX, VIX3M, VSTOXX;
- the ECB EUR/USD reference rate.

The 22 markets:

- Energy: diesel (NY Harbor ULSD), Brent, WTI, natural gas
- Metals: gold, silver, copper
- Grains: corn, wheat, soybeans
- Softs: sugar, coffee, cotton
- Livestock: live cattle, lean hogs
- Government bonds: US Treasury 2/5/10/30y; Euro Bund, Bobl, Schatz

The column dictionary is in the report, Appendix B.

## Repository structure

```
data/fuelguard_data.csv     the single data file
src/fuelguard/
  config.py       all parameters: horizon, hedge cost, test years, seeds
  data.py         loading the data file; diesel cost and lockable price (futures strip)
  features.py     target (Garman-Klass realised volatility) and the 30 features
  experiment.py   benchmarks, ML models, purged walk-forward, permutation importance
  evaluate.py     Newey-West variance for the Diebold-Mariano tests
  report.py       figure style and LaTeX table export
scripts/          00 (optional) and 01-04, run_all.py
tests/            leakage tests: features never use future prices; folds are purged
results/          out-of-sample predictions, tables (.csv/.tex), figures (.pdf), key numbers (.json)
paper/            LaTeX source of the report (reads results/)
```

## Main results (out of sample, 2012–2026)

| | Result |
|---|---|
| Benchmarks | HAR-IV (HAR + implied volatility, per market) is very strong: R² 74% for diesel |
| ML alone | Matches HAR-IV (−0.2%, not significant). The neural network overfits |
| **FuelGuard = HAR-IV + ML ensemble** | **−2.3% forecast error vs HAR-IV (DM p < 0.001)**, −26% vs HAR, −37% vs random walk. Better in 20/22 markets (6 significant, none significantly worse) and in 13/15 years |
| Diesel only | +0.7% vs HAR-IV, not significant |
| Hedging (178 months, 1% margin) | Cost of the worst 5% of months: 16.7% above the lockable price without hedging → **6.6%** with FuelGuard. Average cost not higher (about 900 EUR/year lower at 25,000 litres/month, not statistically significant) |

What we cannot claim, and why the ML design was chosen on 2010–2011: see the report, Sections 3 and 6.

## Data licence

Bloomberg data were downloaded through the EDHEC terminal for academic use and are included only so the
code can be rerun for the course. Do not redistribute them. ECB data are public.
