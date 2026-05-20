# Archetype AI Batch Processing Examples (Tennessee Eastman Process)

End-to-end examples for batch upload, batch inference, and evaluation on the Archetype AI platform using the [Tennessee Eastman Process (TEP)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1) — 15.3 million rows of simulated chemical plant sensor data with 21 fault scenarios across 52 process variables at 3-minute intervals.

Uses the `omega_1_4_base` model with the `/v0.5/batch/jobs` endpoint.

**What's included:**

| Step | Script | Description |
|------|--------|-------------|
| Prepare data | `1_prepare_data/` | Convert TEP CSVs, generate n-shot/inference splits |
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

In faulty simulations, the fault is introduced at sample 20 (training, hour 1) or sample 160 (testing, hour 8). Rows before the fault introduction point are labeled `normal`.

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
python 1_prepare_data/generate_labels.py
```

Output files:

| File | Rows | Description |
|------|------|-------------|
| `tep_normal.csv` | 2,000 | N-shot: normal operation (contiguous block) |
| `tep_fault.csv` | 2,000 | N-shot: fault period (contiguous block) |
| `tep_inference.csv` | Remaining | Batch inference (no label) |
| `tep_quick_test_200.csv` | 200 | Quick test -- contiguous block |

> **Important: Contiguous quick test sampling.** The quick test uses a contiguous block of 200 consecutive rows from a single simulation, NOT randomly sampled rows. Random sampling destroys temporal ordering.

### Workflow

```
1. Upload 2 n-shot example files (tep_normal.csv, tep_fault.csv)
2. Upload inference data (tep_inference.csv)
3. Run Machine State batch job to classify into normal / fault
4. Download outputs and evaluate predictions
```

## 4. Upload Files

### Python

```bash
python 2_upload/upload_multipart.py data/tep_normal.csv
python 2_upload/upload_multipart.py data/tep_fault.csv
python 2_upload/upload_multipart.py data/tep_inference.csv
python 2_upload/upload_multipart.py data/tep_quick_test_200.csv
```

### Shell Script

```bash
chmod +x 2_upload/upload_multipart.sh
./2_upload/upload_multipart.sh data/tep_normal.csv
./2_upload/upload_multipart.sh data/tep_fault.csv
./2_upload/upload_multipart.sh data/tep_inference.csv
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

**Python:**
```bash
python 3_batch_jobs/create_machine_state_job.py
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

### Results (baseline runs)

Two runs on the full 15.3M-row inference split:

| Config | window | metric | k | weights | Accuracy | Macro F1 | Fault Recall |
|---|---|---|---|---|---|---|---|
| v3        | 64 | euclidean | 5 | uniform  | 0.506 | 0.461 | 0.476 |
| optimized | 16 | cosine    | 3 | distance | 0.537 | 0.479 | 0.521 |

Both under-perform the always-predict-fault baseline (0.84 accuracy on this class distribution). The model systematically over-predicts `normal`, capping fault recall around ~50%. Threshold tuning, more n-shot examples, or larger/more-varied shot sets are likely next steps.

## 7. Config Optimization

```bash
python 3_batch_jobs/optimize_config.py
```

| Parameter | Values | Description |
|-----------|--------|-------------|
| `window_size` | 16, 32, 64, 128 | Rows per classification window (× 3 min each) |
| `n_neighbors` | 3, 5, 7, 11 | KNN neighbors |
| `metric` | euclidean, cosine, manhattan | Distance metric |
| `weights` | uniform, distance | KNN weight function |

**96 combinations** in parallel batches of 10.

### Design Considerations

- **Simulation boundaries**: Each simulation run is 500–960 rows. Sliding windows that cross simulation boundaries may see discontinuities. With window=64, this affects ~6% of windows at boundaries.
- **Pre-fault normal rows**: In faulty simulations, the first 20 (training) or 160 (testing) rows are normal operation before the fault is introduced. These are correctly labeled `normal`.
- **Fault diversity**: The 21 faults range from easy step changes to hard-to-detect slow drifts and unknown mechanisms. Binary classification aggregates all faults together.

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
