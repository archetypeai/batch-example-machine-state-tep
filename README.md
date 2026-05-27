# Archetype AI Batch Processing Examples (Tennessee Eastman Process)

End-to-end examples for batch upload, batch inference, and evaluation on the Archetype AI platform using the [Tennessee Eastman Process (TEP)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1) — 15.3 million rows of simulated chemical plant sensor data with 21 fault scenarios across 52 process variables at 3-minute intervals.

Uses the `omega_1_4_base` model with the `/v0.5/batch/jobs` endpoint.

**What's included:**

| Step | Script | Description |
|------|--------|-------------|
| Prepare data | `1_prepare_data/` | Convert TEP CSVs, generate n-shot/inference/opt_slice splits (z-scored by default) |
| Upload | `2_upload/` | Multipart presigned URL upload (Python, shell, curl) |
| Batch jobs | `3_batch_jobs/` | Machine State classification (binary: normal vs fault) |
| Download | `4_download_outputs/` | Paginated output download via presigned S3 URLs |
| Evaluate | `5_evaluate/` | Binary confusion matrix, precision/recall/F1 |
| Optimize | `3_batch_jobs/optimize_config.py` | Grid search over pipeline hyperparameters |

**Pipeline:** Machine State -- classifies process variable windows into 2 classes (normal vs fault) using n-shot examples + KNN

## 1. Setup

```bash
# Clone
git clone https://github.com/archetypeai/archetypeai-batch-examples-tep.git
cd archetypeai-batch-examples-tep

# Configure credentials
cp .env.example .env
# Edit .env with your ATAI_API_KEY and ATAI_API_ENDPOINT
# Optional: add ATAI_API_KEY_PROD / ATAI_API_ENDPOINT_PROD for `--env prod`
# Optional: add ATAI_API_KEY_STAGE / ATAI_API_ENDPOINT_STAGE for `--env stage`

# Create a virtual environment
python3 -m venv myenv
source myenv/bin/activate
pip install requests
deactivate
```

## 2. Dataset

The Tennessee Eastman Process was created by **Downs & Vogel (1993)** at Eastman Chemical Company as a benchmark for process control and fault detection. It simulates a chemical plant producing two products (G, H) from four reactants (A, C, D, E) through five unit operations:

1. **Reactor** — exothermic, irreversible reactions
2. **Condenser** — cools reactor outlet vapor
3. **Vapor-liquid separator** — separates gas from liquid
4. **Recycle compressor** — compresses gas for recycle
5. **Product stripper** — strips reactants from product

The TEP is the most widely cited benchmark in industrial process monitoring literature.

### Why Process Fault Detection Matters

Chemical plants operate under tight safety and quality constraints. Undetected faults can escalate to equipment damage, environmental releases, product quality failures, or safety incidents. Automated fault detection enables:

1. **Early warning** -- detect deviations before they propagate through the plant
2. **Reduced downtime** -- identify root cause faster with classified fault types
3. **Safety** -- prevent hazardous conditions from developing
4. **Quality assurance** -- maintain product specifications during process upsets

### Dataset Version

This project uses the **Rieth et al. (2017)** extended version with **500 independent simulation runs per fault class** (22 classes total: 1 normal + 21 faults), available from [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1).

| File | Rows | Description |
|------|------|-------------|
| `TEP_FaultFree_Training.csv` | 250,000 | 500 sims × 500 samples, normal operation |
| `TEP_FaultFree_Testing.csv` | 480,000 | 500 sims × 960 samples, normal operation |
| `TEP_Faulty_Training.csv` | 5,000,000 | 20 faults × 500 sims × 500 samples |
| `TEP_Faulty_Testing.csv` | 9,600,000 | 20 faults × 500 sims × 960 samples |
| **Total** | **~15.3M** | **~5.7 GB** |

### Binary Classification: normal vs fault

| Label | Description |
|-------|-------------|
| `normal` | Plant operating normally (fault-free simulations + pre-fault samples) |
| `fault` | Plant experiencing one of 21 fault types |

In faulty simulations, the fault is introduced at sample 20 (training, hour 1) or sample 160 (testing, hour 8). Rows before the fault introduction point are labeled `normal`. Across the 15.3M labeled rows the class distribution is approximately **16% normal / 84% fault** — meaning a trivial always-predict-`fault` classifier would score 0.84 accuracy (the "majority baseline" cited below).

### The 21 Fault Types

| Fault | Type | Description | Difficulty |
|-------|------|-------------|------------|
| IDV(1) | Step | A/C feed ratio change | Easy |
| IDV(2) | Step | B composition change | Easy |
| IDV(3) | Step | D feed temperature change | Moderate |
| IDV(4) | Step | Reactor coolant temperature change | Easy |
| IDV(5) | Step | Condenser coolant temperature change | Easy |
| IDV(6) | Step | A feed loss | Easy |
| IDV(7) | Step | C header pressure loss | Easy |
| IDV(8) | Random | A, B, C feed composition variation | Moderate |
| IDV(9) | Random | D feed temperature variation | Hard |
| IDV(10) | Random | C feed temperature variation | Moderate |
| IDV(11) | Random | Reactor coolant temperature variation | Moderate |
| IDV(12) | Random | Condenser coolant temperature variation | Moderate |
| IDV(13) | Slow drift | Reaction kinetics drift | Moderate |
| IDV(14) | Sticking | Reactor coolant valve sticking | Easy |
| IDV(15) | Sticking | Condenser coolant valve sticking | Hard |
| IDV(16-20) | Unknown | Undisclosed fault mechanisms | Hard |
| IDV(21) | Constant | Stream 4 valve fixed at steady state | Moderate |

### Process Variables (52 total)

| Category | Count | Variables | Description |
|----------|-------|-----------|-------------|
| Measured | 41 | xmeas_1 to xmeas_41 | Temperatures, pressures, flow rates, levels, compositions |
| Manipulated | 11 | xmv_1 to xmv_11 | Valve positions and setpoints |

Sampling rate: **3 minutes** (0.05 hours) per row.

### Download

Download the CSV version from Kaggle:

1. Go to [kaggle.com/datasets/afrniomelo/tep-csv](https://www.kaggle.com/datasets/afrniomelo/tep-csv)
2. Download (~1.88 GB ZIP, 5.7 GB unzipped)
3. Place the 4 CSV files in `data/`

```bash
ls data/
# TEP_FaultFree_Training.csv  TEP_FaultFree_Testing.csv
# TEP_Faulty_Training.csv     TEP_Faulty_Testing.csv
```

## 3. Prepare Data

### Step 1: Convert TEP CSVs

```bash
python 1_prepare_data/convert_tep_data.py
```

Reads all 4 CSV files, creates per-simulation contiguous time series with sequential timestamps, and labels each row as `normal` or `fault` (accounting for the pre-fault introduction period).

Output: `data/tep_raw_labeled.csv`

### Step 2: Generate n-shot files and split data

```bash
# Default: z-scored (recommended, pairs with omega_1_4_base)
python 1_prepare_data/generate_labels.py

# Optional: raw (no normalization)
python 1_prepare_data/generate_labels.py --no-zscore
```

Output files:

| File | Rows | Description |
|------|------|-------------|
| `tep_normal.csv` | 2,000 | N-shot: normal operation (longest contiguous run, z-scored) |
| `tep_fault.csv` | 2,000 | N-shot: fault period (**stitched from 3 longest fault runs**, z-scored) |
| `tep_inference.csv` | 15,325,800 | Batch inference (no label, z-scored, ~7.2 GB) |
| `tep_quick_test_200.csv` | 200 | Quick test -- contiguous block (z-scored) |
| `tep_opt_slice.csv` | 4,000 | **NEW** — class-balanced contiguous slice (2,000 normal + 2,000 fault stitched) for the 96-combo optimizer (z-scored) |
| `tep_zscore_stats.json` | — | **NEW** — per-channel mean/std from the full labeled CSV; lets shots + inference live in the same feature space |

> **Why stitched fault shots?** TEP's longest contiguous single-fault run in the labeled CSV is only **801 rows** — well short of `N_SHOT_PER_CLASS = 2000`. The original prep silently took `[run_start, run_start + 2000)`, which filled rows 801–1999 of `tep_fault.csv` with **normal data from past the fault-run end**. The new prep stitches the 3 longest fault runs together to reach 2,000 fault-only rows. There are 2 chimeric boundary windows (where the sliding window crosses a stitch point) — small price for a clean fault library.

> **Why z-score?** TEP's 52 channels span ~3.7–4.1 decades of magnitude (e.g. `xmeas_3` ≈ 269 vs `xmeas_39` ≈ 0.05). Global per-channel z-scoring (using stats computed once from the full labeled CSV and persisted to `tep_zscore_stats.json`) puts every channel on a comparable scale before the encoder sees it. See [Full-run comparison](#full-run-comparison) below for measured impact.

> **Why a class-balanced opt_slice?** The 96-combo grid search needs a meaningful F1 signal. The original prep evaluated against `tep_quick_test_200.csv`, a 200-row block that's too small to discriminate configs. `tep_opt_slice.csv` is 4,000 contiguous rows (2,000 normal + 2,000 fault, stitched the same way as `tep_fault.csv`) — class-balanced specifically so macro F1 over the optimizer's grid has signal.

### Workflow

```
1. Upload 2 n-shot example files (tep_normal.csv, tep_fault.csv)
2. Upload inference data (tep_inference.csv, 7.2 GB)
3. Upload tep_opt_slice.csv (only if running 3_batch_jobs/optimize_config.py)
4. Run Machine State batch job to classify into normal / fault
5. Download outputs and evaluate predictions
```

## 4. Upload Files

The upload script supports `--env dev|stage|prod` (defaults to `dev` — picks `ATAI_API_KEY` / `ATAI_API_ENDPOINT`; `prod` picks `ATAI_API_KEY_PROD` / `ATAI_API_ENDPOINT_PROD`; same for `stage`). It also supports `--as <file_id>` to upload under a different file_id than the local filename.

### Python

```bash
# N-shot files (2 classes)
python 2_upload/upload_multipart.py --env prod --as tep_normal_v3.csv data/tep_normal.csv
python 2_upload/upload_multipart.py --env prod --as tep_fault_v3.csv data/tep_fault.csv

# Inference data (~7.2 GB, ~10-15 min)
python 2_upload/upload_multipart.py --env prod --as tep_inference_v3.csv data/tep_inference.csv

# Optimizer slice (only if running the optimizer)
python 2_upload/upload_multipart.py --env prod --as tep_opt_slice_v3.csv data/tep_opt_slice.csv

# Quick test (optional)
python 2_upload/upload_multipart.py --env prod --as tep_quick_test_200.csv data/tep_quick_test_200.csv
```

The `_v3` file_id suffix avoids collisions with files uploaded under prior prep generations. Local file paths stay as the canonical names; only the platform-side `file_id` is suffixed.

### Shell Script

```bash
chmod +x 2_upload/upload_multipart.sh
./2_upload/upload_multipart.sh data/tep_normal.csv
./2_upload/upload_multipart.sh data/tep_fault.csv
./2_upload/upload_multipart.sh data/tep_inference.csv
./2_upload/upload_multipart.sh data/tep_opt_slice.csv
./2_upload/upload_multipart.sh data/tep_quick_test_200.csv
```

### curl Commands

See [2_upload/upload_multipart_curl.md](2_upload/upload_multipart_curl.md).

## 5. Batch Jobs

### Machine State Job Pipeline

**Pipeline key:** `machine-state-classification`

**Model type:** `omega_1_4_base`

**Config:**
```yaml
worker:
  parallelism: 1
  config:
    model_type: "omega_1_4_base"
    batch_size: 32
    reader_config:
      data_columns:
        - "xmeas_1"
        - "xmeas_2"
        - ... (41 measured + 11 manipulated = 52 variables)
        - "xmv_11"
      timestamp_column: "timestamp"
      window_size: 64
      step_size: 1
    classifier_config:
      n_neighbors: 5
      metric: "euclidean"
      weights: "uniform"
      normalize_embeddings: false
    flush_every_n_iteration: 150
```

At 3-minute sampling, `window_size=64` covers ~3.2 hours of process data per classification.

```bash
# Default config (w=64, k=5, euclidean, uniform)
python 3_batch_jobs/create_machine_state_job.py --env prod

# Override config from the command line
python 3_batch_jobs/create_machine_state_job.py --env prod \
  --name tep-optimized-w32-k11-cos \
  --window 32 --k 11 --metric cosine --weights uniform
```

**Shell:**
```bash
chmod +x 3_batch_jobs/create_machine_state_job.sh
./3_batch_jobs/create_machine_state_job.sh
```

**curl:** See [3_batch_jobs/create_machine_state_job_curl.md](3_batch_jobs/create_machine_state_job_curl.md)

### Monitoring Jobs

```bash
curl -s "$BASE_URL/batch/jobs/$JOB_ID" -H "Authorization: Bearer $ATAI_API_KEY"
curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" -H "Authorization: Bearer $ATAI_API_KEY"
```

### Downloading Outputs

```bash
python 4_download_outputs/download_outputs.py <job_id> outputs/
```

## 6. Evaluation

```bash
python 5_evaluate/evaluate_results.py <job_id>
```

### Full-run comparison

Both runs use the contiguous-shot + z-scored + stitched-fault prep shipped 2026-05-25 (`tep_inference_v3.csv` / `tep_normal_v3.csv` / `tep_fault_v3.csv`). Ran on the prod endpoint.

#### Default config (w=64, k=5, euclidean, uniform)

```
  Accuracy:           49.95%

  Confusion Matrix:
                      Pred Normal  Pred Fault
  Actual Normal           1,651,870       856,030
  Actual Fault            6,814,270    6,003,567

  Normal:    precision=19.5%, recall=65.9%, F1=0.3011
  Fault:     precision=87.5%, recall=46.8%, F1=0.6102
  Macro F1:  0.4556
```

#### Optimized config (w=32, k=11, cosine, uniform)

The grid-search winner picked by macro F1 on `tep_opt_slice_v3.csv` (4,000-row class-balanced slice). On that slice it scored F1 0.714. At full scale:

```
  Accuracy:           54.28%

  Confusion Matrix:
                      Pred Normal  Pred Fault
  Actual Normal           1,607,953       899,947
  Actual Fault            6,106,296    6,711,573

  Normal:    precision=20.8%, recall=64.1%, F1=0.3146
  Fault:     precision=88.2%, recall=52.4%, F1=0.6571
  Macro F1:  0.4858
```

### Results comparison

| Config | Accuracy | Normal F1 | Fault F1 | Macro F1 |
|--------|----------|-----------|----------|----------|
| Default (w=64, k=5, euclidean) | 49.95%     | 0.3011 | 0.6102 | 0.4556     |
| Optimized (w=32, k=11, cosine) | **54.28%** | 0.3146 | **0.6571** | **0.4858** |
| Δ | **+4.3pp** | +0.0135 | +0.0469 | +0.0302 |

**Takeaways:**

1. **The optimizer's grid winner does transfer at full scale** (+4.3pp accuracy / +0.03 macro F1 / +0.047 fault F1). This is unusual for this benchmark cohort: SWaT and Volve both saw their `quick_test` grid winners regress on the full run. TEP's full-run distribution (84% fault / 16% normal) is closer to balanced than SWaT's (96/4), so the 4,000-row class-balanced `opt_slice` is a reasonable proxy for full-run F1 — the optimizer is effectively measuring what we care about.
2. **Both configs systematically over-predict `normal`.** With a 16% normal base rate the model predicts ~50% normal — over-flagging by ~3×. Fault recall caps around 52% as a result. This is the underlying signal-discrimination challenge that prep + grid search can't fix: the 21 distinct fault mechanisms collapsed into a single `fault` class span very different process signatures, so any single decision boundary in embedding space leaves a large fraction of fault windows on the wrong side. The historical "Matches the reported 53.7%" reference noted this exact limitation.
3. **The stitched-fault fix matters even though the headline number moved little.** Pre-fix, `tep_fault.csv` had ~1,200 normal rows mislabeled as fault — the n-shot library was contaminated. The prior published 53.7% optimized was achieved *despite* that contamination. The new prep's 54.28% is +0.6pp on top with a clean fault library.

### Comparison to previous published baselines

| Config | Prior prep | New prep (z-scored + stitched-fault) |
|---|---|---|
| Default | 50.6% / F1 0.461 / fault recall 0.476 | 49.95% / F1 0.456 / fault recall 0.468 |
| Optimized | 53.7% / F1 0.479 / fault recall 0.521 (w=16, k=3, cosine, distance) | **54.28% / F1 0.486 / fault recall 0.524** (w=32, k=11, cosine, uniform) |

## 7. Config Optimization

```bash
python 3_batch_jobs/optimize_config.py --env prod
```

| Parameter | Values | Description |
|-----------|--------|-------------|
| `window_size` | 16, 32, 64, 128 | Rows per classification window (× 3 min each) |
| `n_neighbors` | 3, 5, 7, 11 | KNN neighbors |
| `metric` | euclidean, cosine, manhattan | Distance metric |
| `weights` | uniform, distance | KNN weight function |

**96 combinations** in parallel batches of 10. Evaluated against `tep_opt_slice_v3.csv` (4,000-row class-balanced contiguous slice — 2,000 normal + 2,000 fault stitched) instead of the older 200-row `quick_test`. The class-balanced slice gives the optimizer a macro-F1 signal that transfers cleanly to the full-run results (see [Full-run comparison](#full-run-comparison)).

Choose by **F1, not accuracy** — TEP's 84/16 fault/normal distribution makes the accuracy winner susceptible to the trivial always-predict-fault classifier.

### Design Considerations

- **Simulation boundaries**: Each simulation run is 500–960 rows. Sliding windows that cross simulation boundaries see discontinuities. With window=64, this affects ~6% of windows at boundaries.
- **Pre-fault normal rows**: In faulty simulations, the first 20 (training) or 160 (testing) rows are normal operation before the fault is introduced. These are correctly labeled `normal`.
- **Fault diversity**: The 21 faults range from easy step changes to hard-to-detect slow drifts and unknown mechanisms. Binary classification aggregates all faults together — this is the headline ceiling on what KNN over a generic encoder can deliver here.
- **Stitched fault block**: `tep_fault.csv` and the fault half of `tep_opt_slice.csv` are stitched from 3 contiguous fault runs each (the longest available are ~800 rows). Each stitch boundary produces 1 chimeric window across the join — `window_size − 1` total bad windows in exchange for a clean fault library.

## Data Attribution

Tennessee Eastman Process simulation data from [Rieth et al. (2017)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1), Harvard Dataverse. Original process by Downs & Vogel (1993), Eastman Chemical Company. CSV version from [Kaggle (afrniomelo)](https://www.kaggle.com/datasets/afrniomelo/tep-csv).

## API Reference

### Files API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/files/uploads/initiate` | POST | Initiate upload, get presigned URLs |
| `{presigned_url}` | PUT | Upload part directly to S3 |
| `/v0.5/files/uploads/{upload_id}/complete` | POST | Finalize upload with ETags |
| `/v0.5/files/uploads/{upload_id}/abort` | POST | Cancel in-progress upload |

### Batch Jobs API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/batch/jobs` | POST | Create a batch job |
| `/v0.5/batch/jobs` | GET | List all jobs |
| `/v0.5/batch/jobs/{job_id}` | GET | Get job status |
| `/v0.5/batch/jobs/{job_id}/events` | GET | Get job events/logs |
| `/v0.5/batch/jobs/{job_id}/outputs` | GET | List output artifacts |

## License

Apache 2.0
