"""Data: the single data file, and the diesel cost used by the hedging backtest.

``data/fuelguard_data.csv`` has one row per market and trading day:
  15 Bloomberg variables of the market (open, high, low, settle, volume, 2nd-month settle and
  the implied-volatility smile) + 3 common risk series (VIX, VIX3M, V2X) + the ECB EUR/USD rate
  of that day. ``scripts/00_build_data_file.py`` rebuilds it from the original downloads.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

# market code: (Bloomberg file, sheet, ticker, asset class)
MARKETS = {
    "HO": ("BBG_Download_Blocco2.xlsx", "Heating oil", "HO1 Comdty", "Energy"),
    "CO": ("BBG_Download_Blocco2.xlsx", "Brent", "CO1 Comdty", "Energy"),
    "CL": ("BBG_Download_Blocco1.xlsx", "Oil", "CL1 COMB Comdty", "Energy"),
    "NG": ("BBG_Download_Blocco1.xlsx", "NatGas", "NG1 COMB Comdty", "Energy"),
    "GC": ("BBG_Download_Blocco1.xlsx", "Gold", "GC1 COMB Comdty", "Metals"),
    "SI": ("BBG_Download_Blocco1.xlsx", "Silver", "SI1 COMB Comdty", "Metals"),
    "HG": ("BBG_Download_Blocco1.xlsx", "Copper", "HG1 COMB Comdty", "Metals"),
    "C": ("BBG_Download_Blocco1.xlsx", "Corn", "C 1 COMB Comdty", "Grains"),
    "W": ("BBG_Download_Blocco1.xlsx", "Wheat", "W 1 COMB Comdty", "Grains"),
    "S": ("BBG_Download_Blocco1.xlsx", "Soybean", "S 1 COMB Comdty", "Grains"),
    "SB": ("BBG_Download_Blocco2.xlsx", "Sugar", "SB1 Comdty", "Softs"),
    "KC": ("BBG_Download_Blocco2.xlsx", "Coffee", "KC1 Comdty", "Softs"),
    "CT": ("BBG_Download_Blocco2.xlsx", "Cotton", "CT1 Comdty", "Softs"),
    "LC": ("BBG_Download_Blocco2.xlsx", "Live cattle", "LC1 Comdty", "Livestock"),
    "LH": ("BBG_Download_Blocco2.xlsx", "Lean hogs", "LH1 Comdty", "Livestock"),
    "TU": ("BBG_Download_Blocco1.xlsx", "Treasury 2 anni", "TU1 Comdty", "Rates"),
    "FV": ("BBG_Download_Blocco1.xlsx", "Treasury 5 anni", "FV1 Comdty", "Rates"),
    "TY": ("BBG_Download_Blocco1.xlsx", "Treasury 10 anni", "TY1 Comdty", "Rates"),
    "US": ("BBG_Download_Blocco1.xlsx", "Treasury 30 anni", "US1 Comdty", "Rates"),
    "RX": ("BBG_Download_Blocco1.xlsx", "Bund 10Y", "RX1 Comdty", "Rates"),
    "OE": ("BBG_Download_Blocco2.xlsx", "Bobl", "OE1 Comdty", "Rates"),
    "DU": ("BBG_Download_Blocco2.xlsx", "Schatz", "DU1 Comdty", "Rates"),
}
NAMES = {"HO": "Diesel (NY Harbor ULSD)", "CO": "Brent crude", "CL": "WTI crude", "NG": "Natural gas",
         "GC": "Gold", "SI": "Silver", "HG": "Copper", "C": "Corn", "W": "Wheat", "S": "Soybeans",
         "SB": "Sugar", "KC": "Coffee", "CT": "Cotton", "LC": "Live cattle", "LH": "Lean hogs",
         "TU": "US Treasury 2y", "FV": "US Treasury 5y", "TY": "US Treasury 10y", "US": "US Treasury 30y",
         "RX": "Euro Bund 10y", "OE": "Euro Bobl 5y", "DU": "Euro Schatz 2y"}

MARKET_COLS = ["settle", "open", "high", "low", "volume", "settle2",
               "iv", "iv_m1", "iv_m2", "iv90", "iv95", "iv975", "iv1025", "iv105", "iv110"]
COMMON_COLS = ["VIX", "VIX3M", "V2X"]

# Bloomberg sheet layout: col 0 date | 1 settle | 2 open | 3 high | 4 low | 5 volume (1st generic);
# col 8 date | 9 settle (2nd generic); col 11 date | 12..20 implied vols
_PX = {"settle": 1, "open": 2, "high": 3, "low": 4, "volume": 5}
_IV = {"iv": 12, "iv_m1": 13, "iv_m2": 14, "iv90": 15, "iv95": 16, "iv975": 17,
       "iv1025": 18, "iv105": 19, "iv110": 20}
_COMMON = [("BBG_Download_Blocco1.xlsx", "Market", {"VIX": 0, "VIX3M": 2}),
           ("BBG_Download_Blocco1.xlsx", "Euro equity", {"V2X": 0})]


# ------------------------------------------------------------------ building the single file
def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def build_data_file(src=C.SOURCES) -> pd.DataFrame:
    """Read the Bloomberg Excel exports and the ECB SDMX file; return the single long table."""
    import openpyxl
    books = {}

    def rows(fname, sheet):
        if fname not in books:
            books[fname] = openpyxl.load_workbook(src / fname, read_only=True, data_only=True)
        return list(books[fname][sheet].iter_rows(values_only=True))[2:]

    frames = []
    for code, (fname, sheet, _, _) in MARKETS.items():
        px, f2, iv = {}, {}, {}
        for r in rows(fname, sheet):
            r = list(r) + [None] * 21
            if hasattr(r[0], "year"):
                px[pd.Timestamp(r[0])] = {k: _num(r[c]) for k, c in _PX.items()}
            if hasattr(r[8], "year") and _num(r[9]) is not None:
                f2[pd.Timestamp(r[8])] = _num(r[9])
            if hasattr(r[11], "year"):
                iv[pd.Timestamp(r[11])] = {k: _num(r[c]) for k, c in _IV.items()}
        df = pd.DataFrame.from_dict(px, orient="index")
        df["settle2"] = pd.Series(f2)
        df = df.join(pd.DataFrame.from_dict(iv, orient="index"), how="left")
        df.index.name = "date"
        df.insert(0, "market", code)
        frames.append(df.reset_index())
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[panel["date"] >= C.SAMPLE_START]

    common = []
    for fname, sheet, cols in _COMMON:
        rr = rows(fname, sheet)
        for name, c in cols.items():
            common.append(pd.Series({pd.Timestamp(r[c]): _num(r[c + 1]) for r in rr
                                     if c + 1 < len(r) and hasattr(r[c], "year") and _num(r[c + 1]) is not None},
                                    name=name))
    common = pd.concat(common, axis=1)
    txt = (src / "ecb_eurusd.xml").read_text(encoding="utf-8")
    fx = pd.Series({pd.Timestamp(d): float(v) for d, v in
                    re.findall(r'TIME_PERIOD="([\d-]+)" OBS_VALUE="([\d.]+)"', txt)}, name="EURUSD")
    out = panel.merge(common, left_on="date", right_index=True, how="left")
    out = out.merge(fx, left_on="date", right_index=True, how="left")
    return out.sort_values(["date", "market"])[["date", "market"] + MARKET_COLS + COMMON_COLS + ["EURUSD"]]


# ------------------------------------------------------------------ loading
def load_data():
    """Return (panel, common, fx): market rows, common risk series by date, EUR/USD by date."""
    d = pd.read_csv(C.DATA_FILE, parse_dates=["date"])
    panel = d[["date", "market"] + MARKET_COLS]
    common = d.groupby("date")[COMMON_COLS].first().dropna(how="all")
    fx = d.groupby("date")["EURUSD"].first().dropna()
    return panel, common, fx


# ------------------------------------------------------------------ diesel cost for the backtest
def diesel_cost(panel: pd.DataFrame, fx: pd.Series) -> pd.DataFrame:
    """Daily diesel cost in EUR/litre and the hedging outcome of a decision taken on each day.

    Decision at the close of t, executed at the settlement of t+1; hedged month = t+2 ... t+22.
    * market_cost: average diesel price over the hedged month (buying at the prevailing price);
    * lock_price:  a strip of futures settled at t+1, each day of the month priced with the contract
      that is front month on that day (NYMEX diesel rolls on the first trading day of the month),
      so that locking is not compared with a different delivery month;
    * premium = market_cost / lock_price - 1.
    """
    ho = panel[panel["market"] == "HO"].set_index("date")[["settle", "settle2"]]
    ho = ho.dropna().rename(columns={"settle": "HO1", "settle2": "HO2"})
    eur = fx.reindex(ho.index.union(fx.index)).ffill(limit=5).reindex(ho.index)
    df = ho.assign(EURUSD=eur)
    df = df[df.index >= C.SAMPLE_START]
    k = 1 / 100 / C.LITRES_PER_GALLON / df["EURUSD"]          # US cents/gallon -> EUR/litre
    df["diesel_eur"], df["lock_eur"] = df["HO1"] * k, df["HO2"] * k
    n, h, lag = len(df), C.HORIZON, C.EXECUTION_LAG
    price, f = df["diesel_eur"].to_numpy(), df["EURUSD"].to_numpy()
    ho1, ho2 = df["HO1"].to_numpy(), df["HO2"].to_numpy()
    month = df.index.to_period("M").to_numpy()
    market, lock = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n):
        e = t + lag
        a, b = e + 1, e + h
        if b >= n:
            break
        market[t] = price[a:b + 1].mean()
        same = (month[a:b + 1] == month[e]).mean()
        lock[t] = (same * ho1[e] + (1 - same) * ho2[e]) / 100 / C.LITRES_PER_GALLON / f[e]
    df["market_cost"], df["lock_price"] = market, lock
    df["premium"] = df["market_cost"] / df["lock_price"] - 1
    return df
