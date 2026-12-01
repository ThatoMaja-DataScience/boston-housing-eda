import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "boston_house_prices.csv"
os.environ.setdefault("EDA_OUTPUT", "/tmp/boston_eda_test_figs/")
os.makedirs(os.environ["EDA_OUTPUT"], exist_ok=True)
