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
            os.environ[k] = v

API_KEY = os.environ["ATAI_API_KEY"]
API_ENDPOINT = os.environ["ATAI_API_ENDPOINT"]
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
    {"file_id": "tep_normal.csv", "metadata": {"class": "normal"}},
    {"file_id": "tep_fault.csv", "metadata": {"class": "fault"}},
]

JOB_PAYLOAD = {
    "name": "tep-classification",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-classification",
    "inputs": {
        "worker.inference": [{"file_id": "tep_inference.csv"}],
        "worker.n_shots": N_SHOT_FILES,
    },
    "parameters": {
        "worker": {
            "parallelism": 1,
            "config": {
                "batch_size": 32,
                "classifier_config": {
                    "metric": "euclidean",
                    "n_neighbors": 5,
                    "normalize_embeddings": False,
                    "weights": "uniform",
                },
                "flush_every_n_iteration": 150,
                "model_type": "omega_1_4_base",
                "reader_config": {
                    "data_columns": DATA_COLUMNS,
                    "step_size": 1,
                    "timestamp_column": "timestamp",
                    "window_size": 64,
                },
            },
        }
    },
}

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
    print("=" * 60)
    print(" Archetype AI Batch Job (TEP Classification)")
    print("=" * 60)
    print(f"  Data columns: {len(DATA_COLUMNS)} process variables")
    print()

    print("[1/3] Creating batch job...")
    job = create_job(JOB_PAYLOAD)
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
