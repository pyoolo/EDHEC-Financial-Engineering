"""Step 1. Build the modelling dataset (target + 30 features, 22 markets) and the diesel cost."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fuelguard import config as C  # noqa: E402
from fuelguard.data import NAMES, diesel_cost, load_data  # noqa: E402
from fuelguard.features import FEATURES, GROUPS, build_vol_dataset  # noqa: E402

if __name__ == "__main__":
    panel, common, fx = load_data()
    d = build_vol_dataset(panel, common)
    for p in (C.PROCESSED, C.TABLES, C.FIGURES):
        p.mkdir(parents=True, exist_ok=True)
    d.to_csv(C.PROCESSED / "vol_dataset.csv.gz", index=False, float_format="%.6g")
    diesel_cost(panel, fx).to_csv(C.PROCESSED / "diesel_cost.csv")
    ok = d.dropna(subset=["y", "lrv_22"])
    desc = ok.groupby("market").agg(start=("date", "min"), end=("date", "max"), days=("y", "size"),
                                    vol_median=("y", lambda s: np.exp(s.median())),
                                    vol_p95=("y", lambda s: np.exp(s.quantile(0.95))),
                                    iv_median=("liv", lambda s: np.exp(s.median())))
    desc.insert(0, "name", [NAMES[m] for m in desc.index])
    desc.to_csv(C.TABLES / "vol_markets.csv")
    print(f"Dataset: {len(ok)} market-days, {ok['market'].nunique()} markets, "
          f"{len(FEATURES)} features in {len(GROUPS)} groups; diesel cost saved")
