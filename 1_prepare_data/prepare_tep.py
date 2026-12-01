#!/usr/bin/env python3
"""
Turn the four Rieth et al. TEP CSVs into the files this example uploads.

Usage:
    python 1_prepare_data/prepare_tep.py [--input DIR]    # DIR holds the 4 Kaggle CSVs (default: data/)

Every simulation run is its own time series, so runs are never joined into one
window: each head file holds one run, and the scorer skips windows that cross runs.
Runs are split by role:

    TEP_*_Training.csv   500-sample runs, fault introduced after sample 20
        head training     fault-free runs 1-40, runs 1-3 of each fault
        head validation   fault-free runs 41-48, run 4 of each fault
        n-shot files      fault-free runs 49-52, the last 120 samples of run 5 of each fault
        validation        fault-free runs 53-80, runs 6-15 of each fault (for choosing the head)
        quick test        fault-free run 81, then fault 1 run 16
        z-score stats     every fault-free training run

    TEP_*_Testing.csv    960-sample runs, fault introduced after sample 160
        test              all 500 runs of fault-free and of each fault, ~8.6M rows (scored once)

Faults 3, 9 and 15 are left out: they are widely reported as indistinguishable from
normal operation in this benchmark. That leaves 17 faults.

Writes (z-scored with the fault-free training mean and std):
    data/head/tep_head_{train,val}_normal_r<run>.csv
    data/head/tep_head_{train,val}_fault_f<fault>_r<run>.csv
    data/tep_normal.csv, data/tep_fault.csv         n-shot files
    data/tep_{quick_test,validation,test}.csv       what the batch jobs classify
    data/tep_{quick_test,validation,test}_truth.csv run, fault and label of every row,
                                                    in the same order, for 5_evaluate
    data/tep_zscore_stats.json
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402

EXCLUDED_FAULTS = (3, 9, 15)
FAULTS = [f for f in range(1, 21) if f not in EXCLUDED_FAULTS]
FAULT_START = {"train": 20, "test": 160}  # last normal sample of a faulty run
SAMPLE_SECONDS = 180

HEAD_TRAIN = {"normal": range(1, 41), "fault": range(1, 4)}
HEAD_VAL = {"normal": range(41, 49), "fault": range(4, 5)}
NSHOT_NORMAL_RUNS = range(49, 53)
NSHOT_FAULT_RUN, NSHOT_FAULT_ROWS = 5, 120
VALIDATION_RUNS = {"normal": range(53, 81), "fault": range(6, 16)}
QUICK_RUNS = [(0, 81), (1, 16)]

FILES = {
    ("normal", "train"): "TEP_FaultFree_Training.csv",
    ("normal", "test"): "TEP_FaultFree_Testing.csv",
    ("fault", "train"): "TEP_Faulty_Training.csv",
    ("fault", "test"): "TEP_Faulty_Testing.csv",
}


def stream(path: str, wanted):
    """(fault, run, sample, [52 floats]) for the rows of the runs wanted(fault, run) accepts,
    in file order. Each run must be one contiguous block with its samples in order (the
    faulty files go run 1 of faults 1-20, then run 2, ...); anything else stops."""
    with open(path) as f:
        header = f.readline().strip().split(",")
        if header[3:] != atai.CHANNELS:
            sys.exit(f"{path}: unexpected columns {header[:5]}...")
        block, last_sample, done = None, 0, set()
        for line in f:
            fault, run, rest = line.split(",", 2)
            fault, run = int(float(fault)), int(float(run))
            if not wanted(fault, run):
                continue
            sample, values = rest.split(",", 1)
            sample = int(float(sample))
            if (fault, run) != block:
                if (fault, run) in done:
                    sys.exit(f"{path}: fault {fault} run {run} is split across the file")
                done.add(block)
                block, last_sample = (fault, run), 0
            if sample <= last_sample:
                sys.exit(f"{path}: fault {fault} run {run} samples out of order at {sample}")
            last_sample = sample
            yield fault, run, sample, [float(v) for v in values.split(",")]


def read_runs(path: str, wanted) -> dict:
    """{(fault, run): [(sample, [52 floats]), ...]} for the runs wanted(fault, run) accepts."""
    runs: dict = {}
    t = time.time()
    for fault, run, sample, v in stream(path, wanted):
        runs.setdefault((fault, run), []).append((sample, v))
    print(f"  {os.path.basename(path)}: {len(runs):,} runs kept ({time.time() - t:.0f} s)")
    return runs


def zscore_stats(runs: dict) -> tuple:
    n = 0
    s = [0.0] * len(atai.CHANNELS)
    ss = [0.0] * len(atai.CHANNELS)
    for rows in runs.values():
        for _, v in rows:
            n += 1
            for i, x in enumerate(v):
                s[i] += x
                ss[i] += x * x
    means = [a / n for a in s]
    stds = [math.sqrt(max(b / n - m * m, 0.0)) for b, m in zip(ss, means)]
    flat = [c for c, sd in zip(atai.CHANNELS, stds) if sd < 1e-9]
    if flat:
        sys.exit(f"Channels with no variation in fault-free training data: {flat}")
    return n, means, stds


def label(fault: int, sample: int, split: str) -> str:
    return "normal" if fault == 0 or sample <= FAULT_START[split] else "fault"


class Writer:
    """A z-scored CSV of timestamp + channels; optionally a truth CSV alongside it."""

    def __init__(self, path, means, stds, truth=False):
        self.means, self.stds, self.rows = means, stds, 0
        self.f = open(path, "w")
        self.f.write(",".join([atai.TIMESTAMP] + atai.CHANNELS) + "\n")
        self.t = None
        if truth:
            self.t = open(path.replace(".csv", "_truth.csv"), "w")
            self.t.write("run,fault,label\n")
        self.path = path

    def write(self, ts, values, run_id=None, fault=None, lab=None):
        z = ",".join(f"{(x - m) / sd:.6f}" for x, m, sd in zip(values, self.means, self.stds))
        self.f.write(f"{ts},{z}\n")
        if self.t:
            self.t.write(f"{run_id},{fault},{lab}\n")
        self.rows += 1

    def close(self):
        self.f.close()
        if self.t:
            self.t.close()
        print(f"  {os.path.relpath(self.path)}: {self.rows:,} rows")


def write_run_file(path, rows, means, stds):
    w = Writer(path, means, stds)
    for sample, v in rows:
        w.write((sample - 1) * SAMPLE_SECONDS, v)
    w.f.close()
    return w.rows


def write_rows(w, fault, run, rows, split):
    for sample, v in rows:
        w.write((sample - 1) * SAMPLE_SECONDS, v, f"f{fault:02d}-r{run:03d}", fault, label(fault, sample, split))


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare the TEP files for upload.")
    ap.add_argument("--input", default=str(atai.DATA_DIR), help="folder with the 4 TEP CSVs (default: data/)")
    args = ap.parse_args()
    src = os.path.expanduser(args.input)
    for name in FILES.values():
        if not os.path.exists(os.path.join(src, name)):
            sys.exit(f"Missing {os.path.join(src, name)}. Download the CSVs first (see README).")

    print("Reading the training runs")
    last_fault_run = max(VALIDATION_RUNS["fault"][-1], dict(QUICK_RUNS)[1])
    train_runs = {**read_runs(os.path.join(src, FILES[("normal", "train")]), lambda f, r: True),
                  **read_runs(os.path.join(src, FILES[("fault", "train")]),
                              lambda f, r: f in FAULTS and r <= last_fault_run)}

    n, means, stds = zscore_stats({k: v for k, v in train_runs.items() if k[0] == 0})
    with open(atai.DATA_DIR / "tep_zscore_stats.json", "w") as f:
        json.dump({"source": "every fault-free training run", "n_rows": n, "excluded_faults": list(EXCLUDED_FAULTS),
                   "channels": atai.CHANNELS, "mean": means, "std": stds}, f, indent=1)
    print(f"Z-score stats from {n:,} fault-free training rows")

    print("Head files")
    atai.HEAD_DIR.mkdir(parents=True, exist_ok=True)
    for old in atai.HEAD_DIR.glob("tep_head_*.csv"):
        old.unlink()
    for split, plan in (("train", HEAD_TRAIN), ("val", HEAD_VAL)):
        counts = {"normal": 0, "fault": 0}
        for run in plan["normal"]:
            counts["normal"] += write_run_file(atai.HEAD_DIR / f"tep_head_{split}_normal_r{run:03d}.csv",
                                               train_runs[(0, run)], means, stds)
        for fault in FAULTS:
            for run in plan["fault"]:
                rows = [r for r in train_runs[(fault, run)] if r[0] > FAULT_START["train"]]
                counts["fault"] += write_run_file(
                    atai.HEAD_DIR / f"tep_head_{split}_fault_f{fault:02d}_r{run:03d}.csv", rows, means, stds)
        print(f"  {split}: {counts['normal']:,} normal and {counts['fault']:,} fault rows")

    print("N-shot files")
    for cls, pieces in (
        ("normal", [train_runs[(0, r)] for r in NSHOT_NORMAL_RUNS]),
        ("fault", [train_runs[(f, NSHOT_FAULT_RUN)][-NSHOT_FAULT_ROWS:] for f in FAULTS]),
    ):
        w = Writer(str(atai.DATA_DIR / atai.NSHOT_FILES[cls]), means, stds)
        for rows in pieces:
            for _, v in rows:
                w.write(w.rows * SAMPLE_SECONDS, v)
        w.close()

    print("Files to classify")
    w = Writer(str(atai.DATA_DIR / "tep_validation.csv"), means, stds, truth=True)
    for run in VALIDATION_RUNS["normal"]:
        write_rows(w, 0, run, train_runs[(0, run)], "train")
    for fault in FAULTS:
        for run in VALIDATION_RUNS["fault"]:
            write_rows(w, fault, run, train_runs[(fault, run)], "train")
    w.close()
    w = Writer(str(atai.DATA_DIR / "tep_quick_test.csv"), means, stds, truth=True)
    for fault, run in QUICK_RUNS:
        write_rows(w, fault, run, train_runs[(fault, run)], "train")
    w.close()

    # The test set is ~8.6M rows: streamed straight from the testing CSVs, fault-free
    # runs first, then the faulty runs in the file's order.
    t = time.time()
    w = Writer(str(atai.DATA_DIR / "tep_test.csv"), means, stds, truth=True)
    for cls, wanted in (("normal", lambda f, r: True), ("fault", lambda f, r: f in FAULTS)):
        for fault, run, sample, v in stream(os.path.join(src, FILES[(cls, "test")]), wanted):
            w.write((sample - 1) * SAMPLE_SECONDS, v, f"f{fault:02d}-r{run:03d}", fault, label(fault, sample, "test"))
    w.close()
    print(f"  ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
