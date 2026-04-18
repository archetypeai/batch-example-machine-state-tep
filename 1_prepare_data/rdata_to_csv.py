#!/usr/bin/env python3
"""
Convert TEP .RData files to CSV format.

Usage:
    python 1_prepare_data/rdata_to_csv.py

Reads the 4 Rieth et al. .RData files from data/ and writes CSV files
with standardized column names.

Prerequisites:
    pip install pyreadr

Output:
    - data/TEP_FaultFree_Training.csv
    - data/TEP_FaultFree_Testing.csv
    - data/TEP_Faulty_Training.csv
    - data/TEP_Faulty_Testing.csv
"""

import os
import sys
import time

try:
    import pyreadr
except ImportError:
    print("ERROR: pyreadr not installed. Run: pip install pyreadr")
    sys.exit(1)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

FILES = [
    "TEP_FaultFree_Training",
    "TEP_FaultFree_Testing",
    "TEP_Faulty_Training",
    "TEP_Faulty_Testing",
]


def main():
    print("=" * 60)
    print(" TEP RData to CSV Converter")
    print("=" * 60)
    print()

    for name in FILES:
        rdata_path = os.path.join(DATA_DIR, f"{name}.RData")
        csv_path = os.path.join(DATA_DIR, f"{name}.csv")

        if not os.path.exists(rdata_path):
            print(f"  SKIP: {name}.RData not found")
            continue

        if os.path.exists(csv_path):
            size_mb = os.path.getsize(csv_path) / 1024 / 1024
            print(f"  SKIP: {name}.csv already exists ({size_mb:.0f} MB)")
            continue

        rdata_size = os.path.getsize(rdata_path) / 1024 / 1024
        print(f"  Converting {name}.RData ({rdata_size:.0f} MB)...")
        t0 = time.time()

        result = pyreadr.read_r(rdata_path)
        # RData files contain one or more named objects
        # Get the first (and usually only) dataframe
        key = list(result.keys())[0]
        df = result[key]

        # Standardize column names
        col_map = {}
        for col in df.columns:
            clean = col.strip().lower().replace("(", "_").replace(")", "").replace(" ", "_")
            col_map[col] = clean
        df = df.rename(columns=col_map)

        # Write CSV
        df.to_csv(csv_path, index=False)

        csv_size = os.path.getsize(csv_path) / 1024 / 1024
        elapsed = time.time() - t0
        print(f"    -> {name}.csv ({csv_size:.0f} MB, {len(df):,} rows, {len(df.columns)} cols) in {elapsed:.1f}s")
        print(f"    Columns: {', '.join(df.columns[:5])}... {', '.join(df.columns[-3:])}")

    print()
    print("  Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
