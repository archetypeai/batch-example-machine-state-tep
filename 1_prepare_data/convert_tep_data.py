#!/usr/bin/env python3
"""
Convert Tennessee Eastman Process (TEP) dataset into a format suitable
for the Archetype AI Machine State pipeline.

Usage:
    python 1_prepare_data/convert_tep_data.py

Reads the 4 Rieth et al. CSV files (from Kaggle afrniomelo/tep-csv),
combines training and testing data, creates per-simulation contiguous
time series with sequential timestamps, and labels each row as
"normal" or "fault".

Prerequisites:
    - Download from Kaggle: https://www.kaggle.com/datasets/afrniomelo/tep-csv
    - Place CSV files in data/ directory

Output:
    - data/tep_raw_labeled.csv
"""

import csv
import os
import sys
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# Use all 52 process variables
SENSOR_COLS = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]

CLASS_NORMAL = "normal"
CLASS_FAULT = "fault"

# In faulty training data, fault is introduced at sample 20 (hour 1)
# In faulty testing data, fault is introduced at sample 160 (hour 8)
FAULT_START_TRAIN = 20
FAULT_START_TEST = 160


def find_csv_files() -> dict:
    """Find TEP CSV files in data/."""
    expected = {
        "fault_free_train": "TEP_FaultFree_Training.csv",
        "fault_free_test": "TEP_FaultFree_Testing.csv",
        "faulty_train": "TEP_Faulty_Training.csv",
        "faulty_test": "TEP_Faulty_Testing.csv",
    }

    files = {}
    for key, name in expected.items():
        path = os.path.join(DATA_DIR, name)
        if os.path.exists(path):
            files[key] = path
        else:
            # Try lowercase
            path_lower = os.path.join(DATA_DIR, name.lower())
            if os.path.exists(path_lower):
                files[key] = path_lower

    if len(files) < 4:
        available = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
        print(f"  ERROR: Missing TEP CSV files in {DATA_DIR}/")
        print(f"  Expected: {list(expected.values())}")
        print(f"  Found: {available}")
        print()
        print(f"  Download from: https://www.kaggle.com/datasets/afrniomelo/tep-csv")
        sys.exit(1)

    return files


def process_file(fpath: str, is_faulty: bool, is_test: bool,
                 writer, seq_ts: int) -> tuple:
    """Process one TEP CSV file and write rows to output.

    Returns (seq_ts, row_count, normal_count, fault_count).
    """
    fault_start = FAULT_START_TEST if is_test else FAULT_START_TRAIN
    row_count = 0
    normal_count = 0
    fault_count = 0

    with open(fpath, "r") as f:
        reader = csv.DictReader(f)

        # Group by (faultNumber, simulationRun) to keep simulations contiguous
        current_sim = None
        sim_rows = []

        for row in reader:
            fault_num = int(float(row.get("faultNumber", row.get("faultnumber", 0))))
            sim_run = int(float(row.get("simulationRun", row.get("simulationrun", 0))))
            sample = int(float(row["sample"]))
            sim_key = (fault_num, sim_run)

            if sim_key != current_sim:
                # Write previous simulation
                if sim_rows:
                    for ts_offset, (s_row, label) in enumerate(sim_rows):
                        out_row = [seq_ts + ts_offset] + s_row + [label]
                        writer.writerow(out_row)
                    seq_ts += len(sim_rows)
                    row_count += len(sim_rows)

                current_sim = sim_key
                sim_rows = []

            # Determine label
            if not is_faulty or fault_num == 0:
                label = CLASS_NORMAL
                normal_count += 1
            elif sample < fault_start:
                # Before fault introduction — still normal
                label = CLASS_NORMAL
                normal_count += 1
            else:
                label = CLASS_FAULT
                fault_count += 1

            # Extract sensor values
            vals = []
            for col in SENSOR_COLS:
                vals.append(row[col])

            sim_rows.append((vals, label))

        # Write last simulation
        if sim_rows:
            for ts_offset, (s_row, label) in enumerate(sim_rows):
                out_row = [seq_ts + ts_offset] + s_row + [label]
                writer.writerow(out_row)
            seq_ts += len(sim_rows)
            row_count += len(sim_rows)

    return seq_ts, row_count, normal_count, fault_count


def main():
    print("=" * 70)
    print(" Tennessee Eastman Process - Data Converter")
    print("=" * 70)
    print()

    # Find files
    print("[1/3] Finding TEP CSV files...")
    files = find_csv_files()
    for key, path in files.items():
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f"  {key}: {os.path.basename(path)} ({size_mb:.0f} MB)")
    print()

    print(f"  Sensor columns: {len(SENSOR_COLS)} (41 measured + 11 manipulated)")
    print()

    # Process all files
    print("[2/3] Processing TEP files...")
    t0 = time.time()

    output_path = os.path.join(DATA_DIR, "tep_raw_labeled.csv")
    header = ["timestamp"] + SENSOR_COLS + ["label"]

    total_rows = 0
    total_normal = 0
    total_fault = 0
    seq_ts = 0

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        # Process in order: fault-free first, then faulty
        processing_order = [
            ("fault_free_train", False, False),
            ("fault_free_test", False, True),
            ("faulty_train", True, False),
            ("faulty_test", True, True),
        ]

        for key, is_faulty, is_test in processing_order:
            print(f"  Processing {key}...")
            pt0 = time.time()
            seq_ts, rows, normals, faults = process_file(
                files[key], is_faulty, is_test, writer, seq_ts
            )
            total_rows += rows
            total_normal += normals
            total_fault += faults
            print(f"    {rows:,} rows ({normals:,} normal, {faults:,} fault) in {time.time()-pt0:.1f}s")

    elapsed = time.time() - t0
    print(f"  Total: {elapsed:.1f}s")
    print()

    # Summary
    file_size_mb = os.path.getsize(output_path) / 1024 / 1024
    print("=" * 70)
    print(" Summary")
    print("=" * 70)
    print(f"  Output:       {output_path}")
    print(f"  File size:    {file_size_mb:.0f} MB ({file_size_mb/1024:.1f} GB)")
    print(f"  Total rows:   {total_rows:,}")
    print(f"  Columns:      {len(SENSOR_COLS)} process variables")
    print(f"  Timestamp:    Sequential integers (0 to {seq_ts-1})")
    print()
    print(f"  Label distribution:")
    print(f"    normal:  {total_normal:>12,} ({total_normal/total_rows*100:.1f}%)")
    print(f"    fault:   {total_fault:>12,} ({total_fault/total_rows*100:.1f}%)")
    print()
    print(f"  Fault start: sample {FAULT_START_TRAIN} (training), sample {FAULT_START_TEST} (testing)")
    print(f"  Sampling rate: 3 minutes per row")
    print("=" * 70)


if __name__ == "__main__":
    main()
