#!/usr/bin/env bash
# One command from a fresh DGX Spark to a ready-to-serve checkpoint.
#
#   ./setup.sh                 build TensorFold (pinned upstream commit), download the weights, prepare
#
# Needs: git, curl, cmake, a C/C++ compiler, Zig 0.17.0, CUDA 13.0 (nvcc) and the Hugging Face CLI (`hf`).
# Override: WORK (default ./work), ZIG, NVCC, WEIGHTS_DIR (use weights already on disk).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=versions.env
. "$HERE/versions.env"
WORK=${WORK:-$HERE/work}
ZIG=${ZIG:-zig}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
WEIGHTS_DIR=${WEIGHTS_DIR:-$WORK/weights}

need() { command -v "$1" >/dev/null || { echo "setup.sh: $1 is missing" >&2; exit 1; }; }
need git; need curl; need cmake; need cc; need c++; need "$ZIG"; need "$NVCC"
[ "$("$ZIG" version)" = "$ZIG_VERSION" ] || { echo "setup.sh: Zig $ZIG_VERSION is required, found $("$ZIG" version)" >&2; exit 1; }
[ -f "$WEIGHTS_DIR/model.safetensors.index.json" ] || need hf

mkdir -p "$WORK"
TF=$WORK/TensorFold
[ -d "$TF/.git" ] || git clone "$TENSORFOLD_REPO" "$TF"
git -C "$TF" fetch -q origin "$TENSORFOLD_COMMIT"
git -C "$TF" checkout -q "$TENSORFOLD_COMMIT"

# the server (with the Flash Next CUDA path serving Qwen4-35B-A3B), then structured output, then image decoders
(cd "$TF" && "$ZIG" build native install -Dflashnext-qwen4-moe=true -Dstrip=true -Dnvcc="$NVCC")
[ -d "$WORK/xgrammar/.git" ] || git clone -q --branch "$XGRAMMAR_TAG" --depth 1 --recurse-submodules --shallow-submodules \
  https://github.com/mlc-ai/xgrammar "$WORK/xgrammar"
(cd "$TF" && "$ZIG" build grammar -Dflashnext-qwen4-moe=true -Dxgrammar="$WORK/xgrammar")
"$HERE/build_image_libs.sh" "$TF/zig-out"

if [ ! -f "$WEIGHTS_DIR/model.safetensors.index.json" ]; then
  hf download "$WEIGHTS_REPO" --revision "$WEIGHTS_REVISION" --local-dir "$WEIGHTS_DIR"
fi
if [ -f "$WEIGHTS_DIR/SHA256SUMS" ]; then (cd "$WEIGHTS_DIR" && sha256sum --quiet -c SHA256SUMS); fi

WORK="$WORK" WEIGHTS_DIR="$WEIGHTS_DIR" "$HERE/serve.sh" prepare
echo
echo "Ready. Start the server with:  ./serve.sh"
