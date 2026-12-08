#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export DISPLAY="${DISPLAY:-:1}"
export LIBGL_ALWAYS_SOFTWARE=1
export MEDIAPIPE_LIB="$ROOT/target/debug/libmediapipe.so"
export ORT_DYLIB_PATH="$ROOT/target/debug/libonnxruntime.so.1.23.2"
cargo run --locked --no-default-features --features gui --bin retouch
