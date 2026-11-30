"""All parameters of the product and of the evaluation, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATA_FILE = DATA / "fuelguard_data.csv"      # the single data file used by the code
SOURCES = DATA / "sources"                   # original Bloomberg / ECB downloads (not committed)
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

# ---------------------------------------------------------------- product
HORIZON = 21              # trading days in the forecast / hedged month
EXECUTION_LAG = 1         # hedge decided at the close of t, price locked at the settlement of t+1
HEDGE_COST = 0.01         # supplier margin on a fixed-price contract (share of the lockable price)
MONTHLY_LITRES = 25_000   # diesel used by a ~10-truck haulier, to express results in EUR
LITRES_PER_GALLON = 3.785411784

# ---------------------------------------------------------------- evaluation
SAMPLE_START = "2007-01-01"
FIRST_TEST_YEAR = 2012    # walk-forward test years: 2012, 2013, ..., 2026
INNER_FOLDS = 3           # purged time-series CV folds for hyper-parameter tuning
SEED = 42
N_JOBS = 2
