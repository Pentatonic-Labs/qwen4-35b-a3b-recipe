#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one DGX Spark (GB10) with upstream TensorFold, in the measured configuration.
#
#   ./serve.sh              start the server on 127.0.0.1:8080 (foreground)
#   ./serve.sh prepare      build the checkpoint view (setup.sh does this)
#   ./serve.sh print        print the command, run nothing
#
# Every setting below can be overridden from the environment.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/work}
BIN=${BIN:-$WORK/TensorFold/zig-out/native/bin/tensorfold-native}
WEIGHTS_DIR=${WEIGHTS_DIR:-$WORK/weights}
CKPT=${CKPT:-$WORK/checkpoint}
HOST=${HOST:-127.0.0.1}           # keep it on loopback; put an authenticating proxy in front for anything else
PORT=${PORT:-8080}
NAME=${NAME:-qwen4-35b-a3b}       # the model name clients send
CONTEXT=${CONTEXT:-131072}        # tokens one conversation can hold
PARALLEL=${PARALLEL:-8}           # conversations decoded at once
PROMPT_CACHE_GIB=${PROMPT_CACHE_GIB:-8}
EFFORT=${EFFORT:-low}             # reasoning effort when a request names none
VISION=${VISION:-1}               # 0: text only
DRAFTS=${DRAFTS:-1}               # 0: no speculative drafting (used by the exactness checks)
CPUSET=${CPUSET-5-9,15-19}        # the GB10's Cortex-X925 cores; CPUSET= runs unpinned
export TF_FLASHNEXT_PREFILL_MTP_LEAN=${TF_FLASHNEXT_PREFILL_MTP_LEAN:-1}

# The engine reads its tokenizer files from the model folder's top level; the weights keep them in tokenizer-compat/.
prepare() {
  [ -d "$WEIGHTS_DIR/tokenizer-compat" ] || { echo "$WEIGHTS_DIR is not the weights folder (tokenizer-compat/ is missing)" >&2; exit 1; }
  mkdir -p "$CKPT"
  local src
  src=$(cd "$WEIGHTS_DIR" && pwd)
  for f in "$src"/*; do
    [ "$(basename "$f")" = tokenizer-compat ] || ln -sfn "$f" "$CKPT/$(basename "$f")"
  done
  for b in tokenizer.json vocab.json merges.txt tokenizer_config.json chat_template.jinja; do
    ln -sfn "$src/tokenizer-compat/$b" "$CKPT/$b"
  done
}

cmd=()
[ -n "$CPUSET" ] && cmd+=(taskset -c "$CPUSET")
cmd+=("$BIN" serve "$CKPT" --host "$HOST" --port "$PORT" --name "$NAME"
      --context "$CONTEXT" --parallel "$PARALLEL" --prompt-cache-gib "$PROMPT_CACHE_GIB" --reasoning-effort "$EFFORT")
[ "$VISION" = 0 ] || cmd+=(--vision --vision-max-images 64)
[ "$DRAFTS" = 0 ] && cmd+=(--no-drafts)

case "${1:-serve}" in
  prepare) prepare ;;
  print)   echo "TF_FLASHNEXT_PREFILL_MTP_LEAN=$TF_FLASHNEXT_PREFILL_MTP_LEAN ${cmd[*]}" ;;
  serve)   [ -f "$CKPT/tokenizer.json" ] || prepare
           [ -x "$BIN" ] || { echo "no server binary at $BIN; run ./setup.sh first" >&2; exit 1; }
           exec "${cmd[@]}" ;;
  *) echo "usage: $0 [serve|prepare|print]" >&2; exit 2 ;;
esac
