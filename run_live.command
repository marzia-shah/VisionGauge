#!/bin/bash
# Double-click to start the live view with the iPhone as the camera.
cd "$(dirname "$0")" || exit 1
mkdir -p logs && exec > >(tee "logs/run_live.txt") 2>&1
[ -x .venv_mac/bin/python ] || ./setup_mac.command || exit 1
.venv_mac/bin/python -u -m visiongauge.live "$@"
