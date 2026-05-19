#!/usr/bin/env bash
#
# Create and monitor a Machine State batch job for TEP classification.
#
# Usage:
#   ./create_machine_state_job.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

export $(grep -v '^#' "$PROJECT_DIR/.env" | xargs)
BASE_URL="${ATAI_API_ENDPOINT}/v0.5"

DATA_COLUMNS=$(python3 -c "
import csv, json
with open('$PROJECT_DIR/data/tep_inference.csv') as f:
    header = next(csv.reader(f))
cols = [c for c in header if c != 'timestamp']
print(json.dumps(cols))
")

echo "============================================================"
echo " Archetype AI Batch Job - TEP Classification (Shell)"
echo "============================================================"
echo

echo "[1/3] Creating batch job..."

JOB_RESPONSE=$(/usr/bin/curl -s -X POST "$BASE_URL/batch/jobs" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{
    \"name\": \"tep-classification-sh\",
    \"pipeline_type\": \"batch\",
    \"pipeline_key\": \"machine-state-classification\",
    \"inputs\": {
      \"worker.inference\": [{\"file_id\": \"tep_inference.csv\"}],
      \"worker.n_shots\": [
        {\"file_id\": \"tep_normal.csv\", \"metadata\": {\"class\": \"normal\"}},
        {\"file_id\": \"tep_fault.csv\", \"metadata\": {\"class\": \"fault\"}}
      ]
    },
    \"parameters\": {
      \"worker\": {
        \"parallelism\": 1,
        \"config\": {
          \"batch_size\": 32,
          \"classifier_config\": {
            \"metric\": \"euclidean\",
            \"n_neighbors\": 5,
            \"normalize_embeddings\": false,
            \"weights\": \"uniform\"
          },
          \"flush_every_n_iteration\": 150,
          \"model_type\": \"omega_1_4_base\",
          \"reader_config\": {
            \"data_columns\": $DATA_COLUMNS,
            \"step_size\": 1,
            \"timestamp_column\": \"timestamp\",
            \"window_size\": 64
          }
        }
      }
    }
  }")

JOB_ID=$(echo "$JOB_RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")
JOB_STATUS=$(echo "$JOB_RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])")

echo "      job_id: $JOB_ID"
echo "      status: $JOB_STATUS"
echo

echo "[2/3] Monitoring job status..."
PREV_STATUS=""
while true; do
    STATUS=$(/usr/bin/curl -s "$BASE_URL/batch/jobs/$JOB_ID" \
      -H "Authorization: Bearer $ATAI_API_KEY" | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])")
    if [ "$STATUS" != "$PREV_STATUS" ]; then
        echo "      [$(date +%H:%M:%S)] $STATUS"
        PREV_STATUS="$STATUS"
    fi
    case "$STATUS" in COMPLETED|FAILED|CANCELLED) break ;; esac
    sleep 5
done
echo

echo "[3/3] Job events:"
/usr/bin/curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -c "
import sys, json
data = json.load(sys.stdin)
for event in reversed(data.get('events', [])):
    level = event['level']
    msg = event['message']
    ts = event['created_at'][11:19]
    marker = '!!' if level == 'ERROR' else '  '
    print(f'  {marker} [{ts}] {level:<5} {msg}')
"

echo
echo "============================================================"
echo " Job: $JOB_ID  Status: $STATUS"
echo "============================================================"
