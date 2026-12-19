"""Run the full pipeline on the synthetic folios (end-to-end check).

  python scripts/make_synthetic.py
  python scripts/run_synthetic.py
Outputs: results/synthetic/summary.md and CSVs.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from make_synthetic import FEATURES, YEARS  # noqa: E402
from pipeline import run_rolling  # noqa: E402

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "synthetic", "folios.parquet")
    df = pd.read_parquet(path)
    run_rolling(df, YEARS, FEATURES, "TEAM", "APPEAL", "TAXYR", os.path.join(HERE, "..", "results", "synthetic"))
