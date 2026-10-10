#!/bin/bash
# anatomix + ConvexAdam (ICLR'25 pipeline of github.com/neel-dey/anatomix, see NOTES.md):
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz. GPU when CUDA_VISIBLE_DEVICES shows one, CPU otherwise. Weights come from the local
# Hugging Face cache that setup.sh fills (offline: the pinned revision, never a newer one).
D=$(dirname "$(readlink -f "$0")")
export HF_HOME="$D/hf_home" HF_HUB_OFFLINE=1 PYTHONPATH="$D/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$D/venv/bin/python" "$D/adapter.py" "$@"
