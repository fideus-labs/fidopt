#!/bin/bash
# Recreate the SynthMorph baseline from scratch (python3 with venv, curl, internet; 7 GB of disk). It is what the
# official image freesurfer/synthmorph holds (mri_synthmorph/Dockerfile.gpu at the commit below), without a container
# tool: mri_synthmorph and its package from FreeSurfer's repository, the deformable model's weights from FreeSurfer's
# git-annex store (checked against the hash in their key), and the Dockerfile's Python packages at its commits on
# Python 3.12 (TensorFlow 2.17 has no wheel for a newer Python), through uv.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FS=21b31bf1b58ac195567c7777b21228130e4326e1  # freesurfer/freesurfer dev, last change to mri_synthmorph (2026-02-23)
mkdir -p "$HERE/fs/synthmorph" "$HERE/fs/models"
for f in mri_synthmorph synthmorph/registration.py synthmorph/utils.py; do
    curl -fsSL -o "$HERE/fs/$f" "https://raw.githubusercontent.com/freesurfer/freesurfer/$FS/mri_synthmorph/$f"
done
chmod +x "$HERE/fs/mri_synthmorph"
KEY=SHA256E-s3508630424--95b367cd30788cc647e4704b650642fc1d70d7e419c20c04f1ba1b2902bc6536.3.h5
W="$HERE/fs/models/synthmorph.deform.3.h5"
[ -s "$W" ] || curl -fL --retry 5 -C - -o "$W" \
    "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/repo/annex.git/annex/objects/682/3ad/$KEY/$KEY"
echo "95b367cd30788cc647e4704b650642fc1d70d7e419c20c04f1ba1b2902bc6536  $W" | sha256sum -c
python3 -m venv --clear "$HERE/uv"
"$HERE/uv/bin/pip" install --quiet uv==0.12.10
"$HERE/uv/bin/uv" venv --clear --python 3.12 "$HERE/venv"
"$HERE/uv/bin/uv" pip install --quiet --no-cache --python "$HERE/venv/bin/python" -r "$HERE/requirements.txt"
echo "installed: SynthMorph registers brains only; check it on a real case: 'imbench check synthmorph --on Mindboggle101 <case>'"
