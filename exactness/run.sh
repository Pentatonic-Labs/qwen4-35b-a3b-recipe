#!/usr/bin/env bash
# The exactness gates, on three servers started one after another with serve.sh:
#   1. drafted (the shipped configuration)     2. --no-drafts     3. drafted, --vision off
# and compared: drafted == undrafted (greedy and seeded, text and images), concurrent == alone,
# and text replies identical with vision on and off.      Usage: exactness/run.sh [OUTDIR]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
OUT=${1:-$ROOT/results/exactness}
WORK=${WORK:-$ROOT/work}
export PORT=${PORT:-8080}
export BASE_URL=http://127.0.0.1:$PORT/v1
INPUTS=$WORK/TensorFold/docs/receipts/qwen4-35b-vision/inputs.json
mkdir -p "$OUT"
[ -d "$OUT/images" ] || python3 "$HERE/fetch_images.py" "$INPUTS" "$OUT/images"

SERVER=
stop() { [ -z "$SERVER" ] || { kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=; }; }
trap stop EXIT
start() { # LOG, env settings...
  local log=$1; shift
  if curl -fsS -m 2 "$BASE_URL/models" >/dev/null 2>&1; then echo "port $PORT is already in use" >&2; exit 1; fi
  env "$@" "$ROOT/serve.sh" >"$OUT/$log.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 600); do
    curl -fsS -m 2 "$BASE_URL/models" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 1
  done
  echo "server did not start; see $OUT/$log.log" >&2; exit 1
}

fail=0
start drafted DRAFTS=1
python3 "$HERE/check.py" record "$OUT/drafted.json" --images "$OUT/images" --inputs "$INPUTS" || fail=1
stop
start undrafted DRAFTS=0
python3 "$HERE/check.py" record "$OUT/undrafted.json" --images "$OUT/images" --inputs "$INPUTS" || fail=1
stop
start textonly VISION=0
python3 "$HERE/check.py" record "$OUT/textonly.json" || fail=1
stop
python3 "$HERE/check.py" compare "$OUT/drafted.json" "$OUT/undrafted.json" || fail=1
python3 "$HERE/check.py" compare "$OUT/textonly.json" "$OUT/drafted.json" --only text: || fail=1
[ "$fail" = 0 ] && echo "ALL GATES PASS" || { echo "GATES FAILED"; exit 1; }
