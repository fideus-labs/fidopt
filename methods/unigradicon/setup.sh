#!/bin/bash
# Recreate from scratch the venv shared by unigradicon and multigradicon, and fetch both models' weights.
# Needs python3 (3.14 tested; ITK and SimpleITK ship abi3 wheels) and internet; torch is the CUDA 13.0 build (driver >= 580).
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$HERE"
rm -rf venv
python3 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install -r requirements.txt

# The CLI downloads network_weights/<model>1.0/Step_2_final.trch into its working directory on first use (run.sh cd's
# here): fetch them now, so that no benchmark run times a 280 MB download.
for m in unigradicon multigradicon; do
    w=network_weights/${m}1.0/Step_2_final.trch
    mkdir -p "$(dirname "$w")"
    [ -s "$w" ] || curl -fsSL -o "$w" "https://github.com/uncbiag/uniGradICON/releases/download/${m}_weights/Step_2_final.trch"
done
sha256sum -c <<'EOF'
1fcfa02214540915cad7b768570add2b4247c22c516d75a21e0e8258f50254a6  network_weights/unigradicon1.0/Step_2_final.trch
c37a7cf5c0576f24b03418f3f659eedde9aaf6b9c1e42469d3fe3eacbb901e01  network_weights/multigradicon1.0/Step_2_final.trch
EOF
chmod +x run.sh ../multigradicon/run.sh
