#!/bin/bash
# The run.sh of konfai_segmentation and konfai_synthesis: a KonfAI app that takes one image and writes one, run through
# konfai-apps, which fetches the app and installs its requirements on first use: the app the method is (FIDOPT_APP, as
# konfai-apps names one: <repository>[@<revision>]:<App>[#<preset>]), with its settings (FIDOPT_APP_SET). The GPU is the one CUDA_VISIBLE_DEVICES
# shows, or none.
#   image_app.sh segmentation IMAGE OUTDIR MODALITY [MASK]
#   image_app.sh synthesis IMAGE OUTDIR SOURCE_MODALITY TARGET_MODALITY [MASK]
# The mask goes to the app when the dataset gives one and the app's app.json declares a second input.
set -euo pipefail
TASK=$1
shift
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"  # konfai_app: one venv for the three tasks
# FIDOPT_APP_RUNNER and FIDOPT_APP_PYTHON: konfai-apps and the Python beside it, when not the venv here (an image's)
RUNNER=${FIDOPT_APP_RUNNER:-$HERE/venv/bin/konfai-apps}
PYTHON=${FIDOPT_APP_PYTHON:-$HERE/venv/bin/python}
command -v "$RUNNER" > /dev/null || { echo "no konfai-apps at $RUNNER: run fidopt setup" >&2; exit 2; }
[ -n "${FIDOPT_APP:-}" ] || { echo "the app to run is FIDOPT_APP, which fidopt run sets" >&2; exit 2; }
APP=$FIDOPT_APP  # FIDOPT_APPS names a local folder of apps, used for an app it holds
NAME=${APP#*:}; [ -n "${FIDOPT_APPS:-}" ] && [ -d "$FIDOPT_APPS/${NAME%%#*}" ] && APP="$FIDOPT_APPS/$NAME"  # an app's folder, its preset kept
readarray -t SET < <(printf '%s\n' "${FIDOPT_APP_SET:-}" | sed '/^$/d; s/^/--set=/')
OUT=$(realpath "$2")
MASK=""
case "$TASK" in segmentation) MASK="${4:-}" ;; synthesis) MASK="${5:-}" ;; esac
GPU=()
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU=(--gpu 0)
# the app's manifest, next to the app or from the Hugging Face cache: its inputs, and a segmentation's terminology
MANIFEST=$("$PYTHON" -c '
import sys
from pathlib import Path
app = sys.argv[1].split("#")[0]  # Name#preset: the manifest is the one of Name
if ":" in app:
    from huggingface_hub import hf_hub_download
    repo, entry = app.rsplit(":", 1)
    repo, _, revision = repo.partition("@")
    print(hf_hub_download(repo, f"{entry}/app.json", repo_type="model", revision=revision or None))
else:
    print(Path(app) / "app.json")' "$APP")
INPUTS=(-i "$(realpath "$1")")
if [ -n "$MASK" ] && [ "$("$PYTHON" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["inputs"]))' "$MANIFEST")" -ge 2 ]; then
    INPUTS+=(-i "$(realpath "$MASK")")
fi
# --force-update: the app as published, not the copy the cache kept (konfai-apps reads a cached file as it is).
# FIDOPT_APP_RUNNER may be another runner of konfai-apps' interface (konfai-edge-apps: KonfAI Edge), with FIDOPT_APP_RUNNER_ARGS
read -ra MORE <<< "${FIDOPT_APP_RUNNER_ARGS:-}"
# FIDOPT_APP_TTA: the test-time copies the authors run ("tta" in its app.json), which konfai-apps runs only when told
TTA=(); [ -n "${FIDOPT_APP_TTA:-}" ] && TTA=(--tta "$FIDOPT_APP_TTA")
"$RUNNER" infer "$APP" "${INPUTS[@]}" -o "$OUT/app" --tmp-dir "$OUT/tmp" --force-update "${GPU[@]}" "${SET[@]}" "${TTA[@]}" "${MORE[@]}"
# the app's output: one image. A label map comes with its terminology.
"$PYTHON" - "$TASK" "$MANIFEST" "$OUT" <<'PY'
import json, sys
from pathlib import Path
import SimpleITK as sitk

task, manifest, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
images = sorted(p for p in (out / "app").rglob("*.mha") if "Evaluations" not in p.parts and p.name != "InferenceStack.mha")
if len(images) != 1:
    sys.exit(f"the app wrote {len(images)} .mha files under {out / 'app'}, one image is expected")
image = sitk.ReadImage(str(images[0]))  # a label map as the app wrote it: fidopt refuses one that is not whole numbers
if task == "segmentation":
    sitk.WriteImage(image, str(out / "SEG.nii.gz"))
    terminology = {k: v["name"] for k, v in json.loads(manifest.read_text())["terminology"].items()}
    (out / "terminology.json").write_text(json.dumps(terminology))
else:
    sitk.WriteImage(sitk.Cast(image, sitk.sitkFloat32), str(out / "SYN.nii.gz"))
PY
rm -rf "$OUT/app" "$OUT/tmp"
