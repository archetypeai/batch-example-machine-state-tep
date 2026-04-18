# Download Batch Job Outputs with curl (step-by-step)

## Prerequisites

```bash
export ATAI_API_KEY="your-api-key"
export ATAI_API_ENDPOINT="https://api.dev.u1.archetypeai.app"
export BASE_URL="$ATAI_API_ENDPOINT/v0.5"
export JOB_ID="job_abc123"
```

## List Outputs

```bash
curl -s "$BASE_URL/batch/jobs/$JOB_ID/outputs?limit=50&offset=0" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```

## Download All Files

```bash
mkdir -p outputs/$JOB_ID

TOTAL=$(curl -s "$BASE_URL/batch/jobs/$JOB_ID/outputs?limit=1" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['total'])")

OFFSET=0
LIMIT=50

while [ "$OFFSET" -lt "$TOTAL" ]; do
  PAGE=$(curl -s "$BASE_URL/batch/jobs/$JOB_ID/outputs?limit=$LIMIT&offset=$OFFSET" \
    -H "Authorization: Bearer $ATAI_API_KEY")

  echo "$PAGE" | python3 -c "
import sys, json
for out in json.load(sys.stdin)['outputs']:
    print(out['data']['ref'] + '\t' + out['data']['filename'])
" | while IFS=$'\t' read -r url fname; do
    curl -s -o "outputs/$JOB_ID/$fname" "$url"
  done

  OFFSET=$((OFFSET + LIMIT))
  echo "Downloaded $OFFSET/$TOTAL..."
done
```

## Output Format

| Column | Description |
|--------|-------------|
| `Prediction` | Predicted class (`normal` or `fault`) |
| `TimePoint` | Sequential timestamp from input data |

Presigned URLs expire in **1 hour**.
