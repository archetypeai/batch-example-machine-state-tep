#!/usr/bin/env python3
"""
Create and monitor a Machine State batch job on the Archetype AI platform.

Classifies TEP process variable windows into binary classes
(normal vs fault) using n-shot examples and KNN over Newton embeddings.

Usage:
    python create_machine_state_job.py

NOTE: data_columns are read from the first line of tep_inference.csv.
"""

import csv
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

# --env {dev,stage,prod} — picks credential pair. Defaults to dev.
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

N_SHOT_FILES = [
    {"file_id": "tep_normal_v3.csv", "metadata": {"class": "normal"}},
    {"file_id": "tep_fault_v3.csv", "metadata": {"class": "fault"}},
]

def make_payload(name: str, window_size: int, n_neighbors: int, metric: str, weights: str) -> dict:
    return {
        "name": name,
        "pipeline_type": "batch",
        "pipeline_key": "machine-state-classification",
        "inputs": {
            "worker.inference": [{"file_id": "tep_inference_v3.csv"}],
            "worker.n_shots": N_SHOT_FILES,
        },
        "parameters": {
            "worker": {
                "parallelism": 1,
                "config": {
                    "batch_size": 32,
                    "classifier_config": {
                        "metric": metric,
                        "n_neighbors": n_neighbors,
                        "normalize_embeddings": False,
                        "weights": weights,
                    },
                    "flush_every_n_iteration": 150,
                    "model_type": "omega_1_4_base",
                    "reader_config": {
                        "data_columns": DATA_COLUMNS,
                        "step_size": 1,
                        "timestamp_column": "timestamp",
                        "window_size": window_size,
                    },
                },
            }
        },
    }


# Default config (used when no CLI overrides are passed)
JOB_PAYLOAD = make_payload(
    name="tep-classification",
    window_size=64,
    n_neighbors=5,
    metric="euclidean",
    weights="uniform",
)

TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}


def create_job(payload: dict) -> dict:
    resp = requests.post(f"{BASE_URL}/batch/jobs", headers={**AUTH, "Content-Type": "application/json"}, json=payload)
    resp.raise_for_status()
    return resp.json()


def get_job(job_id: str) -> dict:
    resp = requests.get(f"{BASE_URL}/batch/jobs/{job_id}", headers=AUTH)
    resp.raise_for_status()
    return resp.json()


def get_events(job_id: str, limit: int = 100) -> dict:
    resp = requests.get(f"{BASE_URL}/batch/jobs/{job_id}/events", headers=AUTH, params={"limit": limit})
    resp.raise_for_status()
    return resp.json()


def main():
    # CLI: optional config overrides
    #   --name <str> --window <int> --k <int> --metric <str> --weights <str>
    payload = dict(JOB_PAYLOAD)
    name = payload["name"]
    cfg = payload["parameters"]["worker"]["config"]
    ws = cfg["reader_config"]["window_size"]
    k = cfg["classifier_config"]["n_neighbors"]
    metric = cfg["classifier_config"]["metric"]
    weights = cfg["classifier_config"]["weights"]
    args = sys.argv[1:]

    def take(flag, cast):
        nonlocal args
        if flag in args:
            i = args.index(flag)
            v = cast(args[i + 1])
            args = args[:i] + args[i + 2:]
            return v
        return None

    name = take("--name", str) or name
    ws = take("--window", int) or ws
    k = take("--k", int) or k
    metric = take("--metric", str) or metric
    weights = take("--weights", str) or weights

    payload = make_payload(name, ws, k, metric, weights)

    print("=" * 60)
    print(" Archetype AI Batch Job (TEP Classification)")
    print("=" * 60)
    print(f"  Data columns: {len(DATA_COLUMNS)} process variables")
    print(f"  Config:  window={ws} k={k} {metric} {weights}")
    print(f"  Name:    {name}")
    print()

    print("[1/3] Creating batch job...")
    job = create_job(payload)
    job_id = job["id"]
    print(f"      job_id:   {job_id}")
    print(f"      name:     {job['name']}")
    print(f"      status:   {job['status']}")
    print()

    print("[2/3] Monitoring job status...")
    prev_status = None
    while True:
        job = get_job(job_id)
        status = job["status"]
        if status != prev_status:
            print(f"      [{time.strftime('%H:%M:%S')}] {status}")
            prev_status = status
        if status in TERMINAL_STATUSES:
            break
        time.sleep(5)
    print()

    print("[3/3] Job events:")
    events = get_events(job_id)
    for event in reversed(events.get("events", [])):
        level = event["level"]
        msg = event["message"]
        ts = event["created_at"][11:19]
        marker = "!!" if level == "ERROR" else "  "
        print(f"  {marker} [{ts}] {level:<5} {msg}")

    print()
    print("=" * 60)
    print(f" Job {job_id}")
    print(f" Status: {job['status']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
