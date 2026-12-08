#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="$ROOT/.devcontainer/runtime"
APP="$ROOT/target/debug"
MODELS="$APP/models"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$RUNTIME" "$MODELS"

# ONNX Runtime Linux x64, pinned to the same version as the Windows package.
ORT_VERSION="1.23.2"
ORT_NUPKG="$TMP/onnxruntime.nupkg"
curl -fsSL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg" -o "$ORT_NUPKG"
python3 - "$ORT_NUPKG" "$RUNTIME" <<'PY'
import sys, zipfile, pathlib
archive, destination = sys.argv[1:]
with zipfile.ZipFile(archive) as z:
    matches = [n for n in z.namelist() if n.startswith("runtimes/linux-x64/native/") and pathlib.PurePosixPath(n).name in ("libonnxruntime.so", "libonnxruntime.so.1.23.2")]
    if not matches:
        raise SystemExit("Linux ONNX Runtime shared library was not found in the NuGet package")
    preferred = next((n for n in matches if n.endswith("libonnxruntime.so.1.23.2")), matches[0])
    target = pathlib.Path(destination) / "libonnxruntime.so.1.23.2"
    target.write_bytes(z.read(preferred))
    target.chmod(0o755)
PY

# MediaPipe Tasks C API shared library from the official PyPI wheel.
python3 -m venv "$TMP/venv"
"$TMP/venv/bin/python" -m pip -q install --upgrade pip
"$TMP/venv/bin/python" -m pip download --only-binary=:all: --no-deps --dest "$TMP" "mediapipe==0.10.35"
"$TMP/venv/bin/python" - "$TMP" "$RUNTIME" <<'PY'
import sys, zipfile, pathlib
source, destination = map(pathlib.Path, sys.argv[1:])
wheels = list(source.glob("mediapipe-0.10.35-*.whl"))
if len(wheels) != 1:
    raise SystemExit(f"Expected one MediaPipe wheel, found {wheels}")
with zipfile.ZipFile(wheels[0]) as z:
    matches = [n for n in z.namelist() if n.endswith("libmediapipe.so")]
    if len(matches) != 1:
        raise SystemExit(f"Expected one libmediapipe.so, found {matches}")
    target = destination / "libmediapipe.so"
    target.write_bytes(z.read(matches[0]))
    target.chmod(0o755)
PY

# Download the two face models into the executable's model directory.
curl -fL --retry 3 "https://huggingface.co/WePrompt/buffalo_m/resolve/main/det_2.5g.onnx" -o "$MODELS/scrfd_2.5g.onnx"
echo "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9  $MODELS/scrfd_2.5g.onnx" | sha256sum -c -
curl -fL --retry 3 "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -o "$MODELS/face_landmarker.task"
echo "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  $MODELS/face_landmarker.task" | sha256sum -c -
cp "$ROOT/models/selfie_multiclass.onnx" "$MODELS/"

# Runtime libraries sit beside target/debug/retouch, as expected by the app.
cp "$RUNTIME/libonnxruntime.so.1.23.2" "$APP/"
cp "$RUNTIME/libmediapipe.so" "$APP/"

echo
echo "Codespaces runtime is ready."
echo "Start the GUI with: bash .devcontainer/run-retouch.sh"
