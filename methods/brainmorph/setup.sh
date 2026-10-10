#!/bin/bash
# Recreate the BrainMorph baseline from scratch (python3 with venv, git, internet; 5 GB of disk): the authors' repository
# at the commit the LUMIR organisers ran (its "H" model, which later commits stopped offering), its dependencies at the
# versions of that date on Python 3.11 through uv, and the 512-keypoint "H" weights, checked against their hash.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=106b029d6048d3d9d2f73cf7996a0b0813cbc4ae  # alanqrwang/brainmorph, 2024-05-23 ("gdown fix and switching to variants")
[ -d "$HERE/src/.git" ] || git clone --quiet https://github.com/alanqrwang/brainmorph "$HERE/src"
git -C "$HERE/src" checkout --quiet "$COMMIT"
python3 -m venv --clear "$HERE/uv" && "$HERE/uv/bin/pip" install --quiet uv==0.12.10
"$HERE/uv/bin/uv" venv --clear --python 3.11 "$HERE/venv"
"$HERE/uv/bin/uv" pip install --quiet --no-cache --python "$HERE/venv/bin/python" -r "$HERE/requirements.txt"
"$HERE/uv/bin/uv" pip install --quiet --no-cache --python "$HERE/venv/bin/python" --no-deps -e "$HERE/src"
mkdir -p "$HERE/weights"
W="$HERE/weights/foundation-numkey512-numlevels7.pth.tar"
[ -s "$W" ] || "$HERE/venv/bin/gdown" --quiet "https://drive.google.com/uc?id=1o_XG1FL4O3rsoCZvH2gzbzsCzd79uKnD" -O "$W"
echo "ae8947ea266ed1c2218c2b1449fbc4362f9b116c6afc5dfb24be0e17711da680  $W" | sha256sum -c
echo "installed: BrainMorph registers brains only; check it on a real case: 'imbench check brainmorph --on Mindboggle101 <case>'"
