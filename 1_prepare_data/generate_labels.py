#!/usr/bin/env python3
"""
Generate n-shot example files, inference file, and quick test file
from tep_raw_labeled.csv using streaming (no full dataset in memory).

Usage:
    python 1_prepare_data/generate_labels.py

Two-pass approach:
  Pass 1: Scan for label boundaries and select n-shot/quick-test row ranges
  Pass 2: Stream through, writing each row to the appropriate output file

Prerequisites:
    - Run convert_tep_data.py first
"""

import csv
import os
import sys
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

N_SHOT_PER_CLASS = 2000
QUICK_TEST_ROWS = 200

CLASS_NORMAL = "normal"
CLASS_FAULT = "fault"


def main():
    print("=" * 70)
    print(" Tennessee Eastman Process - Generate Labels & Splits (streaming)")
    print("=" * 70)
    print()

    labeled_file = os.path.join(DATA_DIR, "tep_raw_labeled.csv")
    if not os.path.exists(labeled_file):
        print(f"  ERROR: {labeled_file} not found.")
        print(f"  Run 'python 1_prepare_data/convert_tep_data.py' first.")
        sys.exit(1)

    # --- Pass 1: Scan for label runs and pick row ranges ---
    print("[1/3] Pass 1: Scanning label distribution...")
    t0 = time.time()

    total_rows = 0
    normal_count = 0
    fault_count = 0

    # Track contiguous runs of each class
    normal_runs = []  # (start, length)
    fault_runs = []
    current_label = None
    run_start = 0
    run_len = 0

    with open(labeled_file, "r") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames

        for row in reader:
            label = row["label"]
            total_rows += 1

            if label == CLASS_NORMAL:
                normal_count += 1
            else:
                fault_count += 1

            if label != current_label:
                if current_label is not None and run_len > 0:
                    if current_label == CLASS_NORMAL:
                        normal_runs.append((run_start, run_len))
                    else:
                        fault_runs.append((run_start, run_len))
                current_label = label
                run_start = total_rows - 1
                run_len = 1
            else:
                run_len += 1

            if total_rows % 3_000_000 == 0:
                print(f"    Scanned {total_rows:,} rows...")

    # Last run
    if run_len > 0:
        if current_label == CLASS_NORMAL:
            normal_runs.append((run_start, run_len))
        else:
            fault_runs.append((run_start, run_len))

    elapsed = time.time() - t0
    print(f"    {total_rows:,} rows ({normal_count:,} normal, {fault_count:,} fault) in {elapsed:.1f}s")
    print(f"    Normal runs: {len(normal_runs)}, Fault runs: {len(fault_runs)}")
    print()

    sensor_cols = [c for c in header if c not in ("timestamp", "label")]
    inference_header = ["timestamp"] + sensor_cols

    # Select n-shot normal: from longest normal run, take from middle
    normal_runs.sort(key=lambda x: x[1], reverse=True)
    best_normal = normal_runs[0]
    nshot_normal_start = best_normal[0] + (best_normal[1] // 2) - (N_SHOT_PER_CLASS // 2)
    nshot_normal_start = max(best_normal[0], nshot_normal_start)
    nshot_normal_end = nshot_normal_start + N_SHOT_PER_CLASS
    print(f"  N-shot normal: rows {nshot_normal_start:,} to {nshot_normal_end:,} (from run of {best_normal[1]:,})")

    # Select n-shot fault: from longest fault run
    fault_runs.sort(key=lambda x: x[1], reverse=True)
    best_fault = fault_runs[0]
    nshot_fault_start = best_fault[0] + (best_fault[1] // 2) - (N_SHOT_PER_CLASS // 2)
    nshot_fault_start = max(best_fault[0], nshot_fault_start)
    nshot_fault_end = nshot_fault_start + N_SHOT_PER_CLASS
    print(f"  N-shot fault:  rows {nshot_fault_start:,} to {nshot_fault_end:,} (from run of {best_fault[1]:,})")

    # Select quick test: find a fault run that doesn't overlap with n-shot
    exclude_ranges = [
        (nshot_normal_start, nshot_normal_end),
        (nshot_fault_start, nshot_fault_end),
    ]

    def overlaps(start, end):
        for es, ee in exclude_ranges:
            if start < ee and end > es:
                return True
        return False

    qt_start = None
    qt_end = None
    # Try to find a transition (normal→fault boundary)
    for fstart, flen in fault_runs:
        candidate_start = max(0, fstart - 100)
        candidate_end = candidate_start + QUICK_TEST_ROWS
        if not overlaps(candidate_start, candidate_end):
            qt_start = candidate_start
            qt_end = candidate_end
            break

    # Fallback: deep in a fault run
    if qt_start is None:
        for fstart, flen in fault_runs:
            candidate_start = fstart + N_SHOT_PER_CLASS + 200
            candidate_end = candidate_start + QUICK_TEST_ROWS
            if candidate_end <= fstart + flen and not overlaps(candidate_start, candidate_end):
                qt_start = candidate_start
                qt_end = candidate_end
                break

    if qt_start is not None:
        print(f"  Quick test:    rows {qt_start:,} to {qt_end:,}")
    else:
        print(f"  Quick test:    NONE (could not find non-overlapping block)")
    print()

    # --- Pass 2: Stream through and write output files ---
    print("[2/3] Pass 2: Writing output files (streaming)...")
    t0 = time.time()

    nshot_normal_path = os.path.join(DATA_DIR, "tep_normal.csv")
    nshot_fault_path = os.path.join(DATA_DIR, "tep_fault.csv")
    qt_path = os.path.join(DATA_DIR, "tep_quick_test_200.csv")
    inference_path = os.path.join(DATA_DIR, "tep_inference.csv")

    f_normal = open(nshot_normal_path, "w", newline="")
    f_fault = open(nshot_fault_path, "w", newline="")
    f_qt = open(qt_path, "w", newline="") if qt_start is not None else None
    f_inf = open(inference_path, "w", newline="")

    w_normal = csv.writer(f_normal)
    w_fault = csv.writer(f_fault)
    w_qt = csv.writer(f_qt) if f_qt else None
    w_inf = csv.writer(f_inf)

    # Write headers
    for w in [w_normal, w_fault, w_inf] + ([w_qt] if w_qt else []):
        w.writerow(inference_header)

    nshot_normal_count = 0
    nshot_fault_count = 0
    qt_count = 0
    inference_count = 0

    with open(labeled_file, "r") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            out_row = [row["timestamp"]] + [row[c] for c in sensor_cols]

            written = False

            if nshot_normal_start <= row_idx < nshot_normal_end:
                w_normal.writerow(out_row)
                nshot_normal_count += 1
                written = True

            if nshot_fault_start <= row_idx < nshot_fault_end:
                w_fault.writerow(out_row)
                nshot_fault_count += 1
                written = True

            if qt_start is not None and qt_start <= row_idx < qt_end:
                w_qt.writerow(out_row)
                qt_count += 1
                written = True

            if not written:
                w_inf.writerow(out_row)
                inference_count += 1

            if (row_idx + 1) % 3_000_000 == 0:
                print(f"    Processed {row_idx + 1:,} rows...")

    f_normal.close()
    f_fault.close()
    if f_qt:
        f_qt.close()
    f_inf.close()

    elapsed = time.time() - t0
    inf_size_mb = os.path.getsize(inference_path) / 1024 / 1024
    print(f"    Done in {elapsed:.1f}s")
    print()

    # Summary
    print("=" * 70)
    print(" Output Files")
    print("=" * 70)
    print()
    print(f"  {'File':<30s} {'Rows':>12} {'Description'}")
    print(f"  {'-'*70}")
    print(f"  {'tep_normal.csv':<30s} {nshot_normal_count:>12,} N-shot: normal operation")
    print(f"  {'tep_fault.csv':<30s} {nshot_fault_count:>12,} N-shot: fault periods")
    print(f"  {'tep_inference.csv':<30s} {inference_count:>12,} Batch inference ({inf_size_mb:.0f} MB)")
    print(f"  {'tep_quick_test_200.csv':<30s} {qt_count:>12} Quick test (contiguous)")
    print(f"  {'tep_raw_labeled.csv':<30s} {total_rows:>12,} Full labeled dataset")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
