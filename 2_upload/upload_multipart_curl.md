# Multipart Upload with curl (step-by-step)

Manual curl commands for the 3-step presigned URL upload flow.

## Prerequisites

```bash
export ATAI_API_KEY="your-api-key"
export ATAI_API_ENDPOINT="https://api.dev.u1.archetypeai.app"
export BASE_URL="$ATAI_API_ENDPOINT/v0.5"
```

## Step 1: Initiate Upload

```bash
curl -s -X POST "$BASE_URL/files/uploads/initiate" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "tep_inference.csv",
    "file_type": "text/csv",
    "num_bytes": 4000000000
  }' | python3 -m json.tool
```

## Step 2: Upload Each Part

```bash
PART1_URL=$(python3 -c "import json; print(json.load(open('/tmp/upload_init.json'))['parts'][0]['url'])")

curl -X PUT "$PART1_URL" \
  -H "Content-Length: 268435456" \
  --data-binary @/tmp/part1.bin \
  -D /tmp/part1_headers.txt \
  -o /dev/null -s -w "HTTP %{http_code}\n"

grep -i etag /tmp/part1_headers.txt
```

## Step 3: Complete Upload

```bash
UPLOAD_ID=$(python3 -c "import json; print(json.load(open('/tmp/upload_init.json'))['upload_id'])")

curl -s -X POST "$BASE_URL/files/uploads/$UPLOAD_ID/complete" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"parts": [{"part_number": 1, "part_token": "etag-from-part-1"}]}' \
  | python3 -m json.tool
```

## Abort (if needed)

```bash
curl -s -X POST "$BASE_URL/files/uploads/$UPLOAD_ID/abort" \
  -H "Authorization: Bearer $ATAI_API_KEY"
```
