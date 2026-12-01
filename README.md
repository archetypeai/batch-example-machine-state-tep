# Machine State with a fine-tuned Omega head: Tennessee Eastman Process

Detect faults in a simulated chemical plant on the Archetype AI platform. A classification head is fine-tuned on Omega embeddings of a few hundred simulation runs, then used by a Machine State batch job to classify the whole TEP testing set as `normal` or `fault`: one 4.35 GB file of 8.64M rows and 52 channels, from 9,000 simulation runs the head has never seen.

```mermaid
flowchart LR
    A["Rieth et al. TEP CSVs<br/>15.3M rows"] -->|"prepare_tep.py<br/>split by simulation run"| R["Training runs<br/>head files, n-shots, z-score stats"]
    A --> V["Other training runs<br/>validation, 99K rows"]
    A --> T["All testing runs<br/>tep_test.csv, 8.64M rows"]
    R --> F["Fine-tuning job<br/>model omega, method head"]
    F --> K["checkpoint<br/>ckp_…"]
    K --> M["Machine State batch job<br/>worker.fine_tune_checkpoint"]
    V -->|choose the head| M
    T -->|scored once| M
    M --> E["evaluate_results.py<br/>accuracy, macro-F1, recall per fault"]
```

| Step | Script | What it does |
|---|---|---|
| 1. Prepare | `1_prepare_data/prepare_tep.py` | Split the TEP CSVs by simulation run, z-score, write the files |
| 2. Upload | `2_upload/upload_files.py` | Multipart upload of the files the jobs read |
| 3. Fine-tune | `3_fine_tune/create_fine_tune_job.py` | Train an Omega head on training runs, save the best checkpoint |
| 4. Classify | `4_batch_job/create_machine_state_job.py` | Machine State job that uses the head |
| 5. Evaluate | `5_evaluate/evaluate_results.py` | Score the predictions against the ground truth |

**Quick start:** the head files, n-shot files, quick test and validation set are in `data/` (validation via Git LFS). After [Setup](#1-setup) you can go straight to [Step 2: Upload](#step-2-upload). The 4.35 GB test file is too big for the repo: [Step 1](#step-1-prepare-the-data) builds it from the downloaded CSVs in about 2 minutes.

## 1. Setup

```bash
git clone https://github.com/archetypeai/batch-example-machine-state-tep.git
cd batch-example-machine-state-tep
git lfs pull

cp .env.example .env          # then set ATAI_API_KEY
python3 -m venv myenv
source myenv/bin/activate
pip install requests
```

`.env` holds `ATAI_API_KEY` and `ATAI_API_ENDPOINT` (`.env.example` points at production, `https://platform.u1.archetypeai.app`). A variable already exported in your shell takes precedence over `.env`, and the scripts warn when that happens.

The upload, fine-tune and batch job scripts take `--background [LOG]`: the script keeps running after you close the terminal, keeps a Mac awake, and writes to a log under `outputs/logs/`.

## 2. Dataset

The Tennessee Eastman Process (Downs & Vogel, 1993) simulates a chemical plant with a reactor, condenser, separator, recycle compressor and stripper. It is the most widely used benchmark for process fault detection. This example uses the extended simulation set by [Rieth et al. (2017)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1): 500 independent runs of fault-free operation and of each of 20 faults.

| File | Runs | Samples per run | Fault introduced after |
|---|---|---:|---:|
| `TEP_FaultFree_Training.csv` | 500 | 500 | – |
| `TEP_Faulty_Training.csv` | 20 faults × 500 | 500 | sample 20 (1 h) |
| `TEP_FaultFree_Testing.csv` | 500 | 960 | – |
| `TEP_Faulty_Testing.csv` | 20 faults × 500 | 960 | sample 160 (8 h) |

Each row is one sample, taken every 3 minutes, of 52 channels: 41 measurements (`xmeas_1`–`xmeas_41`: temperatures, pressures, flows, levels, compositions) and 11 manipulated variables (`xmv_1`–`xmv_11`: valve positions and setpoints).

**Labels:** every row of a fault-free run is `normal`. In a faulty run, rows up to the fault's introduction are `normal` and the rest are `fault`.

**Faults 3, 9 and 15 are left out.** They are widely reported as indistinguishable from normal operation in this benchmark, so their `fault` labels can't be learned from the data. That leaves 17 faults:

| Faults | Type |
|---|---|
| 1, 2, 4, 5, 6, 7 | Step changes (feed ratio, composition, coolant temperatures, feed loss, header pressure) |
| 8, 10, 11, 12 | Random variation (feed composition and temperatures, coolant temperatures) |
| 13 | Slow drift in reaction kinetics |
| 14 | Sticking reactor coolant valve |
| 16–20 | Unknown mechanisms |

## 3. Steps

### Step 1: Prepare the data

Download the CSV version of the Rieth et al. data from [Kaggle](https://www.kaggle.com/datasets/afrniomelo/tep-csv) (free account, ~1.9 GB zip, 5.7 GB unzipped) and put the 4 CSVs in `data/`. Then:

```bash
python 1_prepare_data/prepare_tep.py        # ~2 min; --input DIR if the CSVs are elsewhere
```

Every simulation run is its own time series, so a window must never span two runs. The script splits **by run** and writes one head file per run:

| Role | Source | Runs | Rows | Used for |
|---|---|---|---:|---|
| Head training | Training files | Fault-free 1–40; runs 1–3 of each fault | 44,480 | Training the head |
| Head validation | Training files | Fault-free 41–48; run 4 of each fault | 12,160 | The fine-tune's own checkpoint selection |
| N-shot files | Training files | Fault-free 49–52; run 5 of each fault (last 120 samples) | 4,040 | Required by the job (see Step 4) |
| Validation | Training files | Fault-free 53–80; runs 6–15 of each fault | 99,000 | Choosing between heads |
| Test | Testing files | All 500 runs of fault-free and of each fault | 8,640,000 | Scored once, at the end |

Every channel is z-scored with the mean and std of all 500 fault-free training runs (`tep_zscore_stats.json`), the usual practice for TEP. Faulty runs keep only their `fault` rows for head training, because the 20 normal rows before the fault are shorter than a window.

| File | Rows | Contents |
|---|---:|---|
| `head/tep_head_train_normal_r<run>.csv` | 40 × 500 | Head training data, normal |
| `head/tep_head_train_fault_f<fault>_r<run>.csv` | 51 × 480 | Head training data, fault |
| `head/tep_head_val_*.csv` | 25 files | The fine-tune's own validation data |
| `tep_normal.csv`, `tep_fault.csv` | 2,000, 2,040 | N-shot files |
| `tep_quick_test.csv` | 1,000 | Fault-free run 81, then fault 1 run 16 |
| `tep_validation.csv` | 99,000 | The validation runs |
| `tep_test.csv` | 8,640,000 | The test runs, 4.35 GB (not in the repo) |
| `tep_<input>_truth.csv` | | The run, fault number and label of every row of each of the three files above, in the same order |

### Step 2: Upload

```bash
python 2_upload/upload_files.py           # head files, n-shots, quick test, validation (~80 MB)
python 2_upload/upload_files.py --full    # also tep_test.csv (4.35 GB, multipart)
```

A file's name becomes its file id. If a file of that name is already uploaded with the same size, it is skipped. If the size differs, the script stops: rerun with `--replace` to delete the old copy and upload again, otherwise jobs would read the old data.

### Step 3: Fine-tune the head

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 0    # ~6 min
```

```json
POST /api/fine-tuning/jobs
{
  "model": "omega",
  "seed": 0,
  "method": {"type": "head", "head": {
    "hyperparameters": {"batch_size": 32, "n_epochs": 30},
    "reader": {"window_size": 64, "step_size": 4, "data_columns": ["xmeas_1", "...", "xmv_11"]}
  }},
  "training_files":   [{"type": "n_shot", "file_id": "tep_head_train_normal_r001.csv",    "label": "normal", "format": "csv"},
                       {"type": "n_shot", "file_id": "tep_head_train_fault_f01_r001.csv", "label": "fault",  "format": "csv"}, "..."],
  "validation_files": [{"type": "n_shot", "file_id": "tep_head_val_normal_r041.csv",      "label": "normal", "format": "csv"}, "..."]
}
```

The Omega encoder stays frozen; only a small head on top of its embeddings is trained. The job saves a checkpoint each time its validation score improves, so the highest step is the best. Its id goes to `data/checkpoint_id.txt`, which Step 4 uses.

Heads vary by seed, so train a few and keep the one that scores best on the validation runs. Checkpoints belong to your organization, so you fine-tune your own.

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 1 --tag s1                    # saves data/checkpoint_id_s1.txt
python 4_batch_job/create_machine_state_job.py --input validation --tag s1
python 5_evaluate/evaluate_results.py --input validation --tag s1
```

### Step 4: Classify with the head

```bash
python 4_batch_job/create_machine_state_job.py                                      # quick test, 1,000 rows (~30 s)
python 4_batch_job/create_machine_state_job.py --input validation                   # 99,000 rows (~15 min)
python 4_batch_job/create_machine_state_job.py --input test --step 8 --background   # 8.64M rows (~3 h)
```

The head is attached on `worker.fine_tune_checkpoint`:

```json
POST /api/batch/jobs
{
  "pipeline_type": "batch",
  "pipeline_key": "machine-state-classification",
  "inputs": {
    "worker.inference": [{"file_id": "tep_test.csv"}],
    "worker.n_shots": [
      {"file_id": "tep_normal.csv", "metadata": {"class": "normal"}},
      {"file_id": "tep_fault.csv",  "metadata": {"class": "fault"}}
    ],
    "worker.fine_tune_checkpoint": [{"kind": "checkpoint", "checkpoint_id": "ckp_...", "metadata": {}}]
  },
  "parameters": {"worker": {"parallelism": 1, "config": {
    "model_type": "omega_1_5_base",
    "reader_config": {"window_size": 64, "step_size": 8, "timestamp_column": "timestamp", "data_columns": ["xmeas_1", "..."]},
    "classifier_config": {"n_neighbors": 5, "metric": "euclidean", "weights": "uniform"},
    "batch_size": 32,
    "flush_every_n_iteration": 1000
  }}}
}
```

- **The step sets the run time.** Inference costs about 9.3 ms per window with 52 channels, so the test file at step 1 (8.64M windows) would take ~22 h. At step 8 a new 64-row window starts every 8 rows: 1.08M windows in ~3 h, and every row of the file is still read and covered.
- `window_size` must match the window the head was trained on; the script reads it from `data/finetune_window.txt`.
- `worker.n_shots` is required even with a checkpoint; the head ignores it.
- A job whose checkpoint isn't loaded can still complete, and its output looks the same. The script checks the job's events for `Loading fine-tuned configuration` and stops if it's missing.
- The output is a CSV of `timestamp,Prediction`, one row per window, where `timestamp` is the window's first row. A long output repeats the header row about every 475K rows ([PLDEV-2973](https://linear.app/archetype-ai/issue/PLDEV-2973)); Step 5 skips those rows.

`--knn` runs the same job without the checkpoint, classifying by a k-nearest-neighbour vote over the n-shot files. Use it for comparison.

### Step 5: Evaluate

```bash
python 5_evaluate/evaluate_results.py --input validation
python 5_evaluate/evaluate_results.py --input test
python 5_evaluate/evaluate_results.py --input validation --compare    # head vs the KNN baseline
```

Window *k* covers input rows *k* × step to *k* × step + 63, so each prediction is matched to its rows by position (and its timestamp checked) using `tep_<input>_truth.csv`. A window is scored only if all its rows come from one run and carry one label; windows across two runs or the fault onset are skipped. The script prints accuracy, the confusion matrix, per-class precision, recall and F1, macro-F1, and fault recall per fault number. Only about 20% of rows are `normal`, so macro-F1 matters more than accuracy: always answering `fault` would already score close to 80% accuracy.

## 4. Results

Production, `omega_1_5_base`, window 64.

**Choosing the head (validation runs, step 1):**

| Head | Accuracy | Normal recall | Fault recall | Macro-F1 |
|---|---:|---:|---:|---:|
| **Seed 0** | **98.8%** | 99.5% | 98.7% | **0.977** |
| Seed 1 | 98.7% | 99.6% | 98.5% | 0.974 |
| Seed 2 | 98.7% | 99.5% | 98.5% | 0.975 |

83,126 scored windows. The three seeds land within 0.003 of each other, so on TEP the seed matters little. Every fault is recalled at 94% or better except fault 10 (C feed temperature variation, 83–88%). Seed 0 is used below.

**Test runs (scored once, step 8):**

The whole 8.64M-row `tep_test.csv` (all 500 testing runs of fault-free operation and of each of the 17 faults) in one job: 1,079,993 windows in 10,133 s (about 2.8 h).

| Head | Accuracy | Normal recall | Fault recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Seed 0 | 98.9% | 99.6% | 98.7% | 0.981 |

| Actual / predicted | normal | fault |
|---|---:|---:|
| normal | 166,304 | 696 |
| fault | 10,298 | 780,202 |

957,500 scored windows (122,493 span a run change or the fault onset). Fault recall by fault number:

| Fault | 1 | 2 | 4 | 5 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Recall | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 87% | 100% | 100% | 99% | 100% | 94% | 100% | 99% | 100% | 99% |

The test runs score the same as the validation runs (macro-F1 0.981 vs 0.977), so the head carries over to runs it never saw, which are also twice as long as the training runs. False alarms are rare: 0.4% of normal windows are called `fault`. Most misses (about 8,800 of 10,298) are in faults 10 and 16, the same two that trail on the validation runs.

## Data attribution

Tennessee Eastman Process simulation data from Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017), [Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1), Harvard Dataverse, released under the dataset's own terms (a public domain dedication). Original process by Downs & Vogel (1993), Eastman Chemical Company. CSV version from [Kaggle (afrniomelo)](https://www.kaggle.com/datasets/afrniomelo/tep-csv).

## License

The code is licensed under [Apache 2.0](LICENSE). The dataset is subject to its own terms; see [Data attribution](#data-attribution).
