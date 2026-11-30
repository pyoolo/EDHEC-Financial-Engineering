"""Leakage tests:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fuelguard import config as C  # noqa: E402
from fuelguard.data import diesel_cost, load_data  # noqa: E402
from fuelguard.experiment import PurgedDateSplit, folds  # noqa: E402
from fuelguard.features import FEATURES, build_vol_dataset  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_data()


@pytest.fixture(scope="module")
def dataset(raw):
    panel, common, _ = raw
    d = build_vol_dataset(panel, common)
    d = d.dropna(subset=["y", "lrv_1", "lrv_5", "lrv_22", "label_end_date"]).reset_index(drop=True)
    d["label_end_date"] = pd.to_datetime(d["label_end_date"])
    return d


def _scramble(panel, common, cut, seed=1):
    p2, c2 = panel.copy(), common.copy()
    rng = np.random.default_rng(seed)
    num = [c for c in p2.columns if c not in ("date", "market")]
    after = p2["date"] > cut
    p2.loc[after, num] = p2.loc[after, num].to_numpy() * rng.uniform(0.5, 1.5, (after.sum(), len(num)))
    ca = c2.index > cut
    c2.loc[ca] = c2.loc[ca].to_numpy() * rng.uniform(0.5, 1.5, (ca.sum(), c2.shape[1]))
    return p2, c2


@pytest.mark.parametrize("cut", ["2014-06-30", "2020-03-02"])
def test_features_do_not_use_future_data(raw, cut):
    """Scramble every price after `cut`: no feature dated up to `cut` may change,
    while the target near the cut must change (it looks 21 days ahead)."""
    panel, common, _ = raw
    base = build_vol_dataset(panel, common).set_index(["date", "market"])
    new = build_vol_dataset(*_scramble(panel, common, cut)).set_index(["date", "market"])
    m = base.index.get_level_values("date") <= cut
    pd.testing.assert_frame_equal(base.loc[m, FEATURES], new.loc[m, FEATURES], rtol=1e-10)
    near = (base.index.get_level_values("date") > pd.Timestamp(cut) - pd.Timedelta(days=10)) & m
    y = base.loc[near, "y"].dropna()
    assert not np.allclose(y, new.loc[near, "y"].reindex(y.index))


def test_outer_folds_are_purged(dataset):
    """Every training label is fully observed at least 30 days before its test year."""
    for y, tr, te in folds(dataset):
        assert dataset["label_end_date"].iloc[tr].max() < pd.Timestamp(y, 1, 1) - pd.Timedelta(days=29)
        assert (dataset["date"].iloc[te].dt.year == y).all()


def test_inner_cv_is_purged(dataset):
    sub = dataset[dataset["date"] < "2016-01-01"]
    cv = PurgedDateSplit(sub["date"].to_numpy(), sub["label_end_date"].to_numpy())
    for tr, va in cv.split(sub):
        assert sub["label_end_date"].to_numpy()[tr].max() < sub["date"].to_numpy()[va].min()


def test_diesel_lock_price_is_known_at_decision(raw):
    """The lockable price of a decision at t uses only prices settled at t+1."""
    panel, _, fx = raw
    base = diesel_cost(panel, fx)
    t = base.index[2000]
    p2, _ = _scramble(panel, pd.DataFrame(index=[]), base.index[2000 + C.EXECUTION_LAG])
    new = diesel_cost(p2, fx)
    assert np.isclose(base.loc[t, "lock_price"], new.loc[t, "lock_price"])
    assert not np.isclose(base.loc[t, "market_cost"], new.loc[t, "market_cost"])
