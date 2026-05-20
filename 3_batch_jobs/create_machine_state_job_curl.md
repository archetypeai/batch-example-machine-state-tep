# Machine State Batch Job with curl (step-by-step)

## Prerequisites

```bash
export ATAI_API_KEY="your-api-key"
export ATAI_API_ENDPOINT="https://api.dev.u1.archetypeai.app"
export BASE_URL="$ATAI_API_ENDPOINT/v0.5"
```

## Create Job

**NOTE:** The `data_columns` below list all 52 TEP process variables.
Check your actual columns with: `head -1 data/tep_inference.csv`

```bash
curl -s -X POST "$BASE_URL/batch/jobs" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "tep-classification-curl",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-classification",
    "inputs": {
      "worker.inference": [{"file_id": "tep_inference.csv"}],
      "worker.n_shots": [
        {"file_id": "tep_normal.csv", "metadata": {"class": "normal"}},
        {"file_id": "tep_fault.csv", "metadata": {"class": "fault"}}
      ]
    },
    "parameters": {
      "worker": {
        "parallelism": 1,
        "config": {
          "batch_size": 32,
          "classifier_config": {
            "metric": "euclidean",
            "n_neighbors": 5,
            "normalize_embeddings": false,
            "weights": "uniform"
          },
          "flush_every_n_iteration": 150,
          "model_type": "omega_1_4_base",
          "reader_config": {
            "data_columns": ["xmeas_1","xmeas_2","xmeas_3","xmeas_4","xmeas_5","xmeas_6","xmeas_7","xmeas_8","xmeas_9","xmeas_10","xmeas_11","xmeas_12","xmeas_13","xmeas_14","xmeas_15","xmeas_16","xmeas_17","xmeas_18","xmeas_19","xmeas_20","xmeas_21","xmeas_22","xmeas_23","xmeas_24","xmeas_25","xmeas_26","xmeas_27","xmeas_28","xmeas_29","xmeas_30","xmeas_31","xmeas_32","xmeas_33","xmeas_34","xmeas_35","xmeas_36","xmeas_37","xmeas_38","xmeas_39","xmeas_40","xmeas_41","xmv_1","xmv_2","xmv_3","xmv_4","xmv_5","xmv_6","xmv_7","xmv_8","xmv_9","xmv_10","xmv_11"],
            "step_size": 1,
            "timestamp_column": "timestamp",
            "window_size": 64
          }
        }
      }
    }
  }' | python3 -m json.tool
```

## Monitor

```bash
JOB_ID="job_..."
curl -s "$BASE_URL/batch/jobs/$JOB_ID" -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```
