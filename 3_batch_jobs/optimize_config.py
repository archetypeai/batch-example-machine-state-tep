#!/usr/bin/env python3
"""
Automatically optimize Machine State pipeline config using the quick test dataset.

Usage:
    python 3_batch_jobs/optimize_config.py
"""

import csv
import io
import itertools
import json
import os
import sys
import time

import requests

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
with open(ENV_PATH) as f:
    for line in f:
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)

# --env {dev,stage,prod} — picks which credential pair to use.
# Defaults to dev (ATAI_API_KEY / ATAI_API_ENDPOINT).
_env_arg = "dev"
if "--env" in sys.argv:
    _i = sys.argv.index("--env")
    if _i + 1 < len(sys.argv):
        _env_arg = sys.argv[_i + 1].lower()
        sys.argv = sys.argv[:_i] + sys.argv[_i + 2:]

_suffix = {"dev": "", "stage": "_STAGE", "prod": "_PROD"}.get(_env_arg)
if _suffix is None:
    print(f"Unknown --env: {_env_arg}. Use dev | stage | prod.", file=sys.stderr)
    sys.exit(1)

API_KEY = os.environ[f"ATAI_API_KEY{_suffix}"]
API_ENDPOINT = os.environ[f"ATAI_API_ENDPOINT{_suffix}"]
print(f"  Using env: {_env_arg} ({API_ENDPOINT})")
BASE_URL = f"{API_ENDPOINT}/v0.5"
AUTH = {"Authorization": f"Bearer {API_KEY}"}
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def get_data_columns() -> list:
    inference_path = os.path.join(DATA_DIR, "tep_inference.csv")
    with open(inference_path) as f:
        header = next(csv.reader(f))
    return [c for c in header if c != "timestamp"]


DATA_COLUMNS = get_data_columns()

PARAM_GRID = {
    "window_size": [16, 32, 64, 128],
    "n_neighbors": [3, 5, 7, 11],
    "metric": ["euclidean", "cosine", "manhattan"],
    "weights": ["uniform", "distance"],
}

CLASS_NAMES = ["normal", "fault"]

FIXED_PARAMS = {
    "batch_size": 32,
    "flush_every_n_iteration": 150,
    "model_type": "omega_1_4_base",
}

INFERENCE_FILE = "tep_opt_slice_v3.csv"
N_SHOT_FILES = [
    {"file_id": "tep_normal_v3.csv", "metadata": {"class": "normal"}},
    {"file_id": "tep_fault_v3.csv", "metadata": {"class": "fault"}},
]

TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}


def create_job(name, config):
    payload = {
        "name": name, "pipeline_type": "batch",
        "pipeline_key": "machine-state-classification",
        "inputs": {"worker.inference": [{"file_id": INFERENCE_FILE}], "worker.n_shots": N_SHOT_FILES},
        "parameters": {"worker": {"parallelism": 1, "config": config}},
    }
    resp = requests.post(f"{BASE_URL}/batch/jobs", headers={**AUTH, "Content-Type": "application/json"}, json=payload)
    resp.raise_for_status()
    return resp.json()


def get_predictions(job_id):
    predictions = {}
    offset = 0
    while True:
        resp = requests.get(f"{BASE_URL}/batch/jobs/{job_id}/outputs", headers=AUTH, params={"limit": 50, "offset": offset})
        resp.raise_for_status()
        data = resp.json()
        for out in data["outputs"]:
            r = requests.get(out["data"]["ref"])
            r.raise_for_status()
            for row in csv.DictReader(io.StringIO(r.text)):
                for candidate in ("timestamp", "TimePoint", "line_index"):
                    if candidate in row:
                        predictions[int(row[candidate])] = row["Prediction"]
                        break
        if offset + 50 >= data["total"]:
            break
        offset += 50
    return predictions


def load_labels():
    labels = {}
    with open(os.path.join(DATA_DIR, "tep_raw_labeled.csv")) as f:
        for row in csv.DictReader(f):
            labels[int(row["timestamp"])] = row["label"]
    return labels


def evaluate(predictions, labels):
    correct = matched = 0
    tp = {c: 0 for c in CLASS_NAMES}
    fp = {c: 0 for c in CLASS_NAMES}
    fn = {c: 0 for c in CLASS_NAMES}
    for ts, pred in predictions.items():
        if ts not in labels:
            continue
        matched += 1
        actual = labels[ts]
        if pred == actual:
            correct += 1
            tp[pred] += 1
        else:
            fp[pred] += 1
            fn[actual] += 1
    accuracy = correct / matched if matched else 0
    f1s = []
    for c in CLASS_NAMES:
        p = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0
        r = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0
        f1s.append(2 * p * r / (p + r) if (p + r) else 0)
    return {"accuracy": accuracy, "macro_f1": sum(f1s) / len(f1s), "matched": matched, "predictions": len(predictions)}


def main():
    print("=" * 80)
    print(" Machine State Config Optimizer (TEP Binary Classification)")
    print("=" * 80)
    print()

    print("Loading ground truth labels...")
    labels = load_labels()
    print(f"  {len(labels):,} labels loaded")
    print()

    keys = list(PARAM_GRID.keys())
    combos = list(itertools.product(*PARAM_GRID.values()))
    print(f"Total combinations: {len(combos)}")
    print()

    results_file = os.path.join(DATA_DIR, "optimization_results.json")
    previous = {}
    if os.path.exists(results_file):
        with open(results_file) as f:
            for r in json.load(f):
                if r.get("status") == "COMPLETED":
                    previous[f"w{r['window_size']}-k{r['n_neighbors']}-{r['metric']}-{r['weights']}"] = r

    results = []
    jobs_to_run = []
    for combo in combos:
        params = dict(zip(keys, combo))
        rkey = f"w{params['window_size']}-k{params['n_neighbors']}-{params['metric']}-{params['weights']}"
        if rkey in previous:
            results.append(previous[rkey])
            continue
        name = f"opt-w{params['window_size']}-k{params['n_neighbors']}-{params['metric'][:3]}-{params['weights'][:3]}"
        config = {
            **FIXED_PARAMS,
            "reader_config": {"data_columns": DATA_COLUMNS, "step_size": 1, "timestamp_column": "timestamp", "window_size": params["window_size"]},
            "classifier_config": {"n_neighbors": params["n_neighbors"], "metric": params["metric"], "weights": params["weights"], "normalize_embeddings": False},
        }
        jobs_to_run.append({"params": params, "config": config, "name": name})

    BATCH_SIZE = 10
    start_time = time.time()

    for batch_start in range(0, len(jobs_to_run), BATCH_SIZE):
        batch = jobs_to_run[batch_start:batch_start + BATCH_SIZE]
        batch_num = batch_start // BATCH_SIZE + 1
        total_batches = (len(jobs_to_run) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"--- Batch {batch_num}/{total_batches}: submitting {len(batch)} jobs ---")

        pending = []
        for ji in batch:
            try:
                job = create_job(ji["name"], ji["config"])
                pending.append({**ji, "job_id": job["id"]})
                print(f"  Submitted: {ji['name']} -> {job['id']}")
            except Exception as e:
                results.append({**ji["params"], "accuracy": 0, "macro_f1": 0, "status": f"ERROR: {e}"})

        while pending:
            still = []
            for p in pending:
                try:
                    resp = requests.get(f"{BASE_URL}/batch/jobs/{p['job_id']}", headers=AUTH)
                    status = resp.json()["status"]
                    if status in TERMINAL_STATUSES:
                        if status == "COMPLETED":
                            preds = get_predictions(p["job_id"])
                            m = evaluate(preds, labels)
                            print(f"\n  {p['name']}: acc={m['accuracy']:.3f} f1={m['macro_f1']:.3f}", end="", flush=True)
                            results.append({**p["params"], **m, "status": "COMPLETED", "job_id": p["job_id"]})
                        else:
                            print(f"\n  {p['name']}: {status}", end="", flush=True)
                            results.append({**p["params"], "accuracy": 0, "macro_f1": 0, "status": status})
                    else:
                        still.append(p)
                except Exception as e:
                    results.append({**p["params"], "accuracy": 0, "macro_f1": 0, "status": f"ERROR: {e}"})
            pending = still
            if pending:
                time.sleep(5)
        print()
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

    results.sort(key=lambda r: r.get("accuracy", 0), reverse=True)
    print()
    print("=" * 80)
    print(" Results (sorted by accuracy)")
    print("=" * 80)
    for rank, r in enumerate(results[:20], 1):
        if r.get("status") == "COMPLETED":
            print(f"  {rank:>2}. w={r['window_size']:>3} k={r['n_neighbors']:>2} {r['metric']:<10} {r['weights']:<8} acc={r['accuracy']:.3f} f1={r['macro_f1']:.3f}")

    best = results[0]
    print(f"\n  Best: window={best['window_size']}, k={best['n_neighbors']}, {best['metric']}, {best['weights']}")
    print(f"  Accuracy: {best.get('accuracy',0):.4f}  Macro F1: {best.get('macro_f1',0):.4f}")
    print(f"  Total time: {(time.time()-start_time)/60:.1f} min")

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
