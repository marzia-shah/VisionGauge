#!/bin/bash
# Double-click once to set VisionGauge up on this Mac. Everything it installs
# stays inside this folder: .venv_mac, and .uv if the Mac has no suitable Python.
cd "$(dirname "$0")" || exit 1
mkdir -p logs && exec > >(tee "logs/setup_mac.txt") 2>&1
stop() { echo; echo "Setup stopped: $1"; exit 1; }
[ "$(uname -m)" = arm64 ] || stop "this needs a Mac with Apple silicon (M1 or later)."

python=""
for p in python3.12 python3.13 python3.14; do
  for d in "" /opt/homebrew/bin/ /usr/local/bin/ "/Library/Frameworks/Python.framework/Versions/${p#python}/bin/"; do
    if command -v "$d$p" >/dev/null && "$d$p" -c "import venv, ensurepip" 2>/dev/null; then python="$d$p"; break 2; fi
  done
done

if [ -n "$python" ]; then
  echo "Using $("$python" -V)"
  [ -x .venv_mac/bin/python ] || "$python" -m venv .venv_mac || stop "couldn't create .venv_mac"
  .venv_mac/bin/python -m pip install --prefer-binary -r requirements-mac.txt || stop "a download failed; check the internet and run this again."
  .venv_mac/bin/python -m pip install --no-deps -e . || stop "couldn't install VisionGauge itself"
else
  echo "No Python 3.12 to 3.14 here, so one is downloaded into this folder with uv (astral.sh)."
  export UV_PYTHON_INSTALL_DIR="$PWD/.uv/python" UV_CACHE_DIR="$PWD/.uv/cache"
  [ -x .uv/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$PWD/.uv/bin" sh || stop "couldn't download uv"
  [ -x .venv_mac/bin/python ] || .uv/bin/uv venv --python 3.12 .venv_mac || stop "couldn't create .venv_mac"
  .uv/bin/uv pip install -p .venv_mac/bin/python -r requirements-mac.txt || stop "a download failed; check the internet and run this again."
  .uv/bin/uv pip install -p .venv_mac/bin/python --no-deps -e . || stop "couldn't install VisionGauge itself"
fi

.venv_mac/bin/python - <<'EOF' || stop "the check at the end failed"
import cv2, torch
from visiongauge.segment import best_device
print(f"OpenCV {cv2.__version__}, PyTorch {torch.__version__}, running on {'the Mac GPU' if best_device() == 'mps' else best_device()}")
EOF
chmod +x ./*.command
echo; echo "Done. Double-click run_live.command to start the camera."
