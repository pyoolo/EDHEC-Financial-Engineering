"""OPTIONAL. Rebuild data/fuelguard_data.csv from the original downloads.

The data file is already in the repository. To rebuild it, put in data/sources/:
  BBG_Download_Blocco1.xlsx, BBG_Download_Blocco2.xlsx  (Bloomberg BDH exports, values saved)
  ecb_eurusd.xml                                        (ECB EUR/USD reference rate, SDMX-ML)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fuelguard import config as C  # noqa: E402
from fuelguard.data import build_data_file  # noqa: E402

if __name__ == "__main__":
    d = build_data_file()
    d.to_csv(C.DATA_FILE, index=False, float_format="%.6g")
    print(f"Saved {C.DATA_FILE}: {d.shape[0]} rows x {d.shape[1]} columns, {d['market'].nunique()} markets")
