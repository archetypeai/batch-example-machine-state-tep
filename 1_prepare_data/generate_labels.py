#!/usr/bin/env python3
"""
Generate n-shot example files, inference file, quick test file, and
class-balanced optimizer slice from tep_raw_labeled.csv using streaming
(no full dataset in memory).

Usage:
    python 1_prepare_data/generate_labels.py            # default: z-scored
    python 1_prepare_data/generate_labels.py --no-zscore # raw sensor values

Two-pass approach:
  Pass 1: Scan for label boundaries, accumulate per-channel z-score stats,
          and select n-shot/quick-test/opt-slice row ranges
  Pass 2: Stream through, applying z-scoring (if enabled) and writing
          each row to the appropriate output file

Why z-scoring is on by default:
    Preflight flags tep_normal.csv with a feature_scale gap of ~3.7-4.1
    decades -- with metric=euclidean, the largest-range column dominates
    and small-scale columns are effectively ignored. Global per-channel
    z-scoring closes the gap.

Prerequisites:
    - Run convert_tep_data.py first
"""

import argparse
import csv
import json
import math
import os
import sys
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
ZSCORE_STATS_FILE = os.path.join(DATA_DIR, "tep_zscore_stats.json")

N_SHOT_PER_CLASS = 2000
QUICK_TEST_ROWS = 200
OPT_SLICE_PER_CLASS = 2000     # class-balanced slice for the optimizer

CLASS_NORMAL = "normal"
CLASS_FAULT = "fault"


def fmt_zscored(v, mean, std):
    """Apply z-scoring to a single string value; return formatted string."""
    if v == "" or v is None:
        return v
    try:
        x = float(v)
        if math.isnan(x):
            return v
        return f"{(x - mean) / std:.6f}"
    except (ValueError, TypeError):
        return v


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate contiguous n-shot, inference, quick-test, and opt-slice "
            "files for the TEP dataset. Z-scoring is applied by default; pass "
            "--no-zscore to skip it."
        )
    )
    parser.add_argument(
        "--no-zscore",
        dest="zscore",
        action="store_false",
        help="Skip global per-channel z-scoring. Output CSVs keep raw sensor "
             "values; tep_zscore_stats.json is not written.",
    )
    parser.set_defaults(zscore=True)
    args = parser.parse_args()

    print("=" * 70)
    print(" Tennessee Eastman Process - Generate Labels & Splits (streaming)")
    print("=" * 70)
    print()

    labeled_file = os.path.join(DATA_DIR, "tep_raw_labeled.csv")
    if not os.path.exists(labeled_file):
        print(f"  ERROR: {labeled_file} not found.")
        print(f"  Run 'python 1_prepare_data/convert_tep_data.py' first.")
        sys.exit(1)

    # --- Pass 1: Scan label distribution + per-channel z-score stats ---
    print("[1/3] Pass 1: Scanning label distribution + accumulating z-score stats...")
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

    # Per-channel running stats (used iff args.zscore)
    sums = {}
    sumsq = {}
    counts = {}

    with open(labeled_file, "r") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        sensor_cols_pass1 = [c for c in header if c not in ("timestamp", "label")]
        for c in sensor_cols_pass1:
            sums[c] = 0.0
            sumsq[c] = 0.0
            counts[c] = 0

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

            if args.zscore:
                for c in sensor_cols_pass1:
                    v = row.get(c, "")
                    if v == "" or v is None:
                        continue
                    try:
                        x = float(v)
                    except ValueError:
                        continue
                    if math.isnan(x):
                        continue
                    sums[c] += x
                    sumsq[c] += x * x
                    counts[c] += 1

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

    # --- Pass 1b: finalize z-score stats ---
    if args.zscore:
        means, stds = {}, {}
        for c in sensor_cols:
            n = counts[c]
            if n == 0:
                means[c] = 0.0
                stds[c] = 1.0
                continue
            m = sums[c] / n
            var = max(0.0, sumsq[c] / n - m * m)
            s = math.sqrt(var)
            means[c] = m
            stds[c] = s if s >= 1e-12 else 1.0
        stats_doc = {
            "n_rows": total_rows,
            "columns": sensor_cols,
            "mean": {c: means[c] for c in sensor_cols},
            "std": {c: stds[c] for c in sensor_cols},
        }
        with open(ZSCORE_STATS_FILE, "w") as f:
            json.dump(stats_doc, f, indent=2)
        print(f"  Z-score stats: written to {os.path.basename(ZSCORE_STATS_FILE)}")
        ranges = sorted(((c, stds[c]) for c in sensor_cols), key=lambda x: -x[1])[:5]
        print(f"    top 5 channels by std: {', '.join(f'{c}={s:.2f}' for c, s in ranges)}")
        label_suffix = " (z-scored)"
    else:
        means, stds = None, None
        if os.path.exists(ZSCORE_STATS_FILE):
            os.remove(ZSCORE_STATS_FILE)
            print(f"  --no-zscore: removed stale {os.path.basename(ZSCORE_STATS_FILE)}")
        else:
            print("  --no-zscore: skipping z-score computation")
        label_suffix = " (raw values)"
    print()

    # Select n-shot normal: from longest normal run, take from middle
    normal_runs.sort(key=lambda x: x[1], reverse=True)
    best_normal = normal_runs[0]
    nshot_normal_start = best_normal[0] + (best_normal[1] // 2) - (N_SHOT_PER_CLASS // 2)
    nshot_normal_start = max(best_normal[0], nshot_normal_start)
    nshot_normal_end = nshot_normal_start + N_SHOT_PER_CLASS
    print(f"  N-shot normal: rows {nshot_normal_start:,} to {nshot_normal_end:,} (from run of {best_normal[1]:,})")

    # Select n-shot fault: STITCH multiple fault runs to reach N_SHOT_PER_CLASS rows.
    # In TEP the longest individual fault run is ~800 rows (each simulation has
    # ~480 fault rows after onset; longer runs come from adjacent same-fault
    # simulations). The original prep took rows [start, start + 2000), which
    # silently included normal rows past the end of the run — a real
    # mislabeling bug. This stitched approach takes contiguous fault-only
    # segments from the longest fault runs, accepting (N − 1) chimeric
    # boundary windows in exchange for an honest fault library.
    fault_runs.sort(key=lambda x: x[1], reverse=True)

    def stitch_fault_block(runs_sorted, target_size, reserved=None):
        """Return list of (start, end) segments that together total `target_size`
        rows of fault, drawn from the longest fault runs that don't overlap
        any range in `reserved`."""
        out = []
        remaining = target_size
        for rstart, rlen in runs_sorted:
            if remaining <= 0:
                break
            seg_start = rstart
            seg_end = rstart + rlen
            # Trim against reserved ranges (take the largest sub-segment that
            # avoids all reserved ranges, simplest approach: just check overlap)
            if reserved is not None and any(
                seg_start < re and seg_end > rs for rs, re in reserved
            ):
                continue
            take = min(rlen, remaining)
            out.append((seg_start, seg_start + take))
            remaining -= take
        return out, target_size - remaining

    nshot_fault_segments, nshot_fault_total = stitch_fault_block(
        fault_runs, N_SHOT_PER_CLASS, reserved=None
    )
    if nshot_fault_segments:
        seg_summary = ", ".join(
            f"[{s:,},{e:,})" for s, e in nshot_fault_segments[:3]
        )
        if len(nshot_fault_segments) > 3:
            seg_summary += f", … ({len(nshot_fault_segments)} segments total)"
        print(f"  N-shot fault:  {nshot_fault_total:,} rows, stitched from {len(nshot_fault_segments)} fault runs: {seg_summary}")
    else:
        print(f"  N-shot fault:  NONE (no fault runs available)")

    # Build exclude_ranges from normal n-shot range + all n-shot fault segments
    exclude_ranges = [
        (nshot_normal_start, nshot_normal_end),
    ] + list(nshot_fault_segments)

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

    # --- Select opt_slice ranges: 2000 normal + 2000 fault from non-shot regions ---
    # Reuses the same "find a contiguous block not overlapping reserved ranges"
    # pattern as quick_test but for the full OPT_SLICE_PER_CLASS size.
    qt_range = [(qt_start, qt_end)] if qt_start is not None else []
    reserved_ranges = exclude_ranges + qt_range

    def find_block(runs, size):
        for rstart, rlen in runs:
            if rlen < size:
                continue
            # Try several offsets within the run to dodge reserved ranges
            for offset in (0, rlen // 4, rlen // 2, rlen - size, rlen // 3):
                if offset + size > rlen:
                    continue
                s = rstart + offset
                e = s + size
                if not any(s < re and e > rs for rs, re in reserved_ranges):
                    return s, e
        return None, None

    opt_normal_start, opt_normal_end = find_block(normal_runs, OPT_SLICE_PER_CLASS)
    if opt_normal_start is not None:
        reserved_ranges.append((opt_normal_start, opt_normal_end))
    # Stitch fault opt_slice too (same reason as n-shot fault).
    opt_fault_segments, opt_fault_total = stitch_fault_block(
        fault_runs, OPT_SLICE_PER_CLASS, reserved=reserved_ranges
    )

    if opt_normal_start is not None and opt_fault_segments:
        print(f"  Opt slice norm: rows {opt_normal_start:,} to {opt_normal_end:,}")
        seg_summary = ", ".join(f"[{s:,},{e:,})" for s, e in opt_fault_segments[:3])
        if len(opt_fault_segments) > 3:
            seg_summary += f", … ({len(opt_fault_segments)} segments total)"
        print(f"  Opt slice fault: {opt_fault_total:,} rows, stitched from {len(opt_fault_segments)} fault runs: {seg_summary}")
    else:
        print(f"  Opt slice:     INCOMPLETE — normal={opt_normal_start is not None}, "
              f"fault_segments={len(opt_fault_segments)}")
    print()

    # --- Pass 2: Stream through and write output files ---
    print("[2/3] Pass 2: Writing output files (streaming)...")
    t0 = time.time()

    nshot_normal_path = os.path.join(DATA_DIR, "tep_normal.csv")
    nshot_fault_path = os.path.join(DATA_DIR, "tep_fault.csv")
    qt_path = os.path.join(DATA_DIR, "tep_quick_test_200.csv")
    inference_path = os.path.join(DATA_DIR, "tep_inference.csv")
    opt_slice_path = os.path.join(DATA_DIR, "tep_opt_slice.csv")

    opt_slice_enabled = opt_normal_start is not None and bool(opt_fault_segments)

    f_normal = open(nshot_normal_path, "w", newline="")
    f_fault = open(nshot_fault_path, "w", newline="")
    f_qt = open(qt_path, "w", newline="") if qt_start is not None else None
    f_inf = open(inference_path, "w", newline="")
    f_opt = open(opt_slice_path, "w", newline="") if opt_slice_enabled else None

    w_normal = csv.writer(f_normal)
    w_fault = csv.writer(f_fault)
    w_qt = csv.writer(f_qt) if f_qt else None
    w_inf = csv.writer(f_inf)
    w_opt = csv.writer(f_opt) if f_opt else None

    # Write headers
    for w in [w_normal, w_fault, w_inf] + ([w_qt] if w_qt else []) + ([w_opt] if w_opt else []):
        w.writerow(inference_header)

    nshot_normal_count = 0
    nshot_fault_count = 0
    qt_count = 0
    inference_count = 0
    opt_count = 0

    with open(labeled_file, "r") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            # Build output row with optional z-scoring on sensor columns
            if args.zscore:
                out_row = [row["timestamp"]] + [
                    fmt_zscored(row[c], means[c], stds[c]) for c in sensor_cols
                ]
            else:
                out_row = [row["timestamp"]] + [row[c] for c in sensor_cols]

            written = False

            if nshot_normal_start <= row_idx < nshot_normal_end:
                w_normal.writerow(out_row)
                nshot_normal_count += 1
                written = True

            # Stitched fault n-shot: write if row_idx falls in any fault segment
            for fs, fe in nshot_fault_segments:
                if fs <= row_idx < fe:
                    w_fault.writerow(out_row)
                    nshot_fault_count += 1
                    written = True
                    break

            if qt_start is not None and qt_start <= row_idx < qt_end:
                w_qt.writerow(out_row)
                qt_count += 1
                written = True

            if opt_slice_enabled and (
                (opt_normal_start <= row_idx < opt_normal_end)
                or any(fs <= row_idx < fe for fs, fe in opt_fault_segments)
            ):
                w_opt.writerow(out_row)
                opt_count += 1
                # opt_slice rows are also written to inference (in-distribution
                # eval target reused during full inference; only n-shot rows
                # must be excluded to prevent leakage)

            if not written:
                w_inf.writerow(out_row)
                inference_count += 1

            if (row_idx + 1) % 3_000_000 == 0:
                print(f"    Processed {row_idx + 1:,} rows...")

    f_normal.close()
    f_fault.close()
    if f_qt:
        f_qt.close()
    if f_opt:
        f_opt.close()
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
    print(f"  {'tep_normal.csv':<30s} {nshot_normal_count:>12,} N-shot: normal operation{label_suffix}")
    print(f"  {'tep_fault.csv':<30s} {nshot_fault_count:>12,} N-shot: fault periods{label_suffix}")
    print(f"  {'tep_inference.csv':<30s} {inference_count:>12,} Batch inference ({inf_size_mb:.0f} MB){label_suffix}")
    print(f"  {'tep_quick_test_200.csv':<30s} {qt_count:>12} Quick test (contiguous){label_suffix}")
    print(f"  {'tep_opt_slice.csv':<30s} {opt_count:>12} Optimizer slice (class-balanced contiguous){label_suffix}")
    print(f"  {'tep_raw_labeled.csv':<30s} {total_rows:>12,} Full labeled dataset")
    if args.zscore:
        print(f"  {'tep_zscore_stats.json':<30s} {'':>12} Per-channel mean/std for re-applying normalization")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
