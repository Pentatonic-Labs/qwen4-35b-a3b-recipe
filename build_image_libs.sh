#!/usr/bin/env bash
# The two image decoders `--vision` loads at run time, built from pinned sources into PREFIX/native/lib
# (beside the server binary, the second place the server looks).
#
#   build_image_libs.sh PREFIX      needs curl, cmake, a C compiler
#
# TensorFold accepts exactly these releases (another one decodes different pixels, so it is refused by name):
# libjpeg-turbo 3.1.4.1 (JPEG, BSD-style and IJG licences) and libwebp 1.6.0 (WebP, BSD-3-Clause). PNG needs neither.
set -euo pipefail

PREFIX=${1:?usage: build_image_libs.sh PREFIX}
OUT=$PREFIX/native/lib
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

fetch() { # URL SHA256
  local f
  f=$(basename "$1")
  curl -fsSL -o "$f" "$1"
  echo "$2  $f" | sha256sum -c - >/dev/null
  tar xzf "$f"
}

fetch https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz \
  ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
fetch https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz \
  e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564

cmake -S libjpeg-turbo-3.1.4.1 -B jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_STATIC=OFF >/dev/null
cmake --build jpeg --target turbojpeg -j "$(nproc)" >/dev/null
cp -L jpeg/libturbojpeg.so.0 "$OUT/libturbojpeg.so.0"

cmake -S libwebp-1.6.0 -B webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON >/dev/null
cmake --build webp --target webpdecoder -j "$(nproc)" >/dev/null
cp -L webp/libwebpdecoder.so.3 "$OUT/libwebpdecoder.so.3"

sha256sum "$OUT/libturbojpeg.so.0" "$OUT/libwebpdecoder.so.3"
