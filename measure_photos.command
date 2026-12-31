#!/bin/bash
# Put photos (JPEG or iPhone HEIC) in the photos folder, then double-click this to measure them.
cd "$(dirname "$0")" || exit 1
mkdir -p logs && exec > >(tee "logs/measure_photos.txt") 2>&1
[ -x .venv_mac/bin/python ] || ./setup_mac.command || exit 1
mkdir -p photos
if [ -z "$(ls photos)" ]; then echo "Put your photos in the folder that opens, then run this again."; open photos; exit; fi
out="results/photos_$(date +%Y%m%d_%H%M%S)"
.venv_mac/bin/python -m visiongauge photos --out "$out" && open "$out"
