#!/bin/bash
# Recreate the anatomix + ConvexAdam baseline from scratch (Ubuntu, python3.14, internet): the anatomix clone at the
# recorded commit, the venv from the pinned requirements, and the official weights at the pinned Hugging Face revision.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
COMMIT=4c86aeeca5e4bf712d9e5775a01fadb37b30c13a         # neel-dey/anatomix main, 2026-09-19
HF_REV=842cfe93e634ade096cc6a6bb14309a760c2a8cc         # neeldey/anatomix on the Hugging Face Hub, 2026-07-20
SHA256=1365d7b6e44d3d9b8b5e69f1b04dba1d6dd74920ae432aa4e53632f217aad1b9  # anatomix.pth (= src/model-weights/anatomix.pth)

[ -d "$D/src/.git" ] || git clone https://github.com/neel-dey/anatomix.git "$D/src"
git -C "$D/src" cat-file -e "$COMMIT" 2>/dev/null || git -C "$D/src" fetch origin
git -C "$D/src" checkout -q "$COMMIT"

[ -x "$D/venv/bin/python" ] || python3 -m venv "$D/venv"
"$D/venv/bin/python" -m pip install -r "$D/requirements.txt"

# The pipeline loads the weights with hf_hub_download(revision=None), i.e. refs/main; run.sh runs offline, so refs/main
# is pointed at the pinned revision here and a newer upload can never be picked up silently.
HF_HOME="$D/hf_home" "$D/venv/bin/python" - "$HF_REV" "$SHA256" <<'EOF'
import hashlib, os, sys
from huggingface_hub import hf_hub_download
rev, sha = sys.argv[1:]
path = hf_hub_download("neeldey/anatomix", "anatomix.pth", revision=rev)
assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha, f"unexpected weights {path}"
refs = os.path.join(os.environ["HF_HOME"], "hub", "models--neeldey--anatomix", "refs")
os.makedirs(refs, exist_ok=True)
open(os.path.join(refs, "main"), "w").write(rev)
print("weights ok:", path)
EOF

CUDA_VISIBLE_DEVICES="" "$D/venv/bin/python" "$D/adapter.py" --selftest
