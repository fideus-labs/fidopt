#!/bin/bash
# The wrap-method templates, built into two apps of no method and run through the benchmark's glue: a segmentation
# (Otsu's body as label 1, with its terminology) and a synthesis (the image halved). What breaks here breaks every
# app an agent writes from the templates. Needs fidopt/runners/venv (fidopt setup) and one 3D image.
#   tests/skills/templates_test.sh IMAGE.nii.gz [WORK]
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
IMAGE="$(realpath "$1")"
WORK="${2:-${FIDOPT_WORK:-/tmp}/templates-test}"
T="$HERE/skills/wrap-method/templates"
rm -rf "$WORK" && mkdir -p "$WORK/apps/Otsu_Body" "$WORK/apps/Half_Image" "$WORK/seg" "$WORK/syn"

cp "$T/baselines.py" "$T/segmentation/Prediction.yml" "$WORK/apps/Otsu_Body/"
sed -i 's/<App>/Otsu_Body/; s/      setting: 1/      radius: 0/' "$WORK/apps/Otsu_Body/Prediction.yml"
cat > "$WORK/apps/Otsu_Body/model.py" <<'EOF'
"""Otsu's threshold as a segmentation app: the body as label 1."""
from typing import Annotated

import numpy as np
import SimpleITK as sitk
from konfai.network import network

from baselines import ImageBaselineNet


class Engine:
    def __init__(self, radius: int) -> None:
        self._radius = radius

    def __call__(self, image: sitk.Image, mask: sitk.Image | None, device: int) -> np.ndarray:
        body = sitk.OtsuThreshold(sitk.Cast(image, sitk.sitkFloat32), 0, 1)
        if self._radius:
            body = sitk.BinaryMorphologicalClosing(body, [self._radius] * 3)
        if mask is not None:
            body = body * sitk.Cast(mask > 0, sitk.sitkUInt8)
        return sitk.GetArrayFromImage(body)[None].astype(np.float32)


class SegmentationNet(ImageBaselineNet):
    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {"default:ReduceLROnPlateau": network.LRSchedulersLoader(0)},
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"default": network.TargetCriterionsLoader()},
        radius: Annotated[int, "closing radius in voxels, 0 for none"] = 0,
    ) -> None:
        super().__init__(Engine(radius), "Segmentation", 3, optimizer, schedulers, outputs_criterions)
EOF
cat > "$WORK/apps/Otsu_Body/app.json" <<'EOF'
{"display_name": "Otsu body", "short_description": "Otsu's threshold: the body as label 1.", "description": "A check of the segmentation template.",
 "license": "Apache-2.0", "task": "segmentation", "tta": 0, "mc_dropout": 0, "models": [],
 "inputs": {"Volume": {"display_name": "Image", "volume_type": "VOLUME", "required": true},
            "Mask": {"display_name": "Mask (the body is kept inside it)", "volume_type": "SEGMENTATION", "required": false, "default": "ones"}},
 "outputs": {"Segmentation": {"display_name": "Segmentation", "volume_type": "SEGMENTATION", "required": true}},
 "terminology": {"1": {"name": "body", "color": "#4B79EA"}}}
EOF

cp "$T/baselines.py" "$T/synthesis/Prediction.yml" "$WORK/apps/Half_Image/"
sed -i 's/<App>/Half_Image/; s/      setting: 1/      factor: 0.5/' "$WORK/apps/Half_Image/Prediction.yml"
cat > "$WORK/apps/Half_Image/model.py" <<'EOF'
"""The image times a factor, as a synthesis app."""
from typing import Annotated

import numpy as np
import SimpleITK as sitk
from konfai.network import network

from baselines import ImageBaselineNet


class Engine:
    def __init__(self, factor: float) -> None:
        self._factor = factor

    def __call__(self, image: sitk.Image, mask: sitk.Image | None, device: int) -> np.ndarray:
        return (sitk.GetArrayFromImage(image)[None] * self._factor).astype(np.float32)


class SynthesisNet(ImageBaselineNet):
    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {"default:ReduceLROnPlateau": network.LRSchedulersLoader(0)},
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"default": network.TargetCriterionsLoader()},
        factor: Annotated[float, "what the image is multiplied by"] = 0.5,
    ) -> None:
        super().__init__(Engine(factor), "Synthetic", 3, optimizer, schedulers, outputs_criterions)
EOF
cat > "$WORK/apps/Half_Image/app.json" <<'EOF'
{"display_name": "Half image", "short_description": "The image times 0.5.", "description": "A check of the synthesis template.",
 "license": "Apache-2.0", "task": "synthesis", "modalities": ["ct", "ct"], "tta": 0, "mc_dropout": 0, "models": [],
 "inputs": {"Volume": {"display_name": "Source image", "volume_type": "VOLUME", "required": true},
            "Mask": {"display_name": "Mask (ignored)", "volume_type": "SEGMENTATION", "required": false, "default": "ones"}},
 "outputs": {"Synthetic": {"display_name": "Synthetic image", "volume_type": "VOLUME", "required": true}}}
EOF
echo "SimpleITK" | tee "$WORK/apps/Otsu_Body/requirements.txt" > "$WORK/apps/Half_Image/requirements.txt"

export KONFAI_APPS_INSTALL_REQUIREMENTS=0 FIDOPT_APPS="$WORK/apps" CUDA_VISIBLE_DEVICES=
FIDOPT_APP=fideus-labs/fidopt-segmentation:Otsu_Body "$HERE/fidopt/runners/venv/bin/python" "$HERE/fidopt/runners/app.py" segmentation "$IMAGE" "$WORK/seg" ct > "$WORK/seg.log" 2>&1
FIDOPT_APP=fideus-labs/fidopt-synthesis:Half_Image "$HERE/fidopt/runners/venv/bin/python" "$HERE/fidopt/runners/app.py" synthesis "$IMAGE" "$WORK/syn" ct ct > "$WORK/syn.log" 2>&1
"$HERE/.pixi/envs/default/bin/python" - "$IMAGE" "$WORK" <<'EOF'
import json, sys
import numpy as np
import SimpleITK as sitk

image, work = sitk.ReadImage(sys.argv[1]), sys.argv[2]
a = sitk.GetArrayFromImage(image).astype(np.float64)
seg = sitk.ReadImage(f"{work}/seg/SEG.nii.gz")
labels = sitk.GetArrayFromImage(seg)
assert seg.GetSize() == image.GetSize() and set(np.unique(labels).tolist()) == {0, 1}, "the body as label 1, on the image's grid"
assert 0.05 < labels.mean() < 0.95, "a body, not nothing nor everything"
assert json.load(open(f"{work}/seg/terminology.json")) == {"1": "body"}, "the app's terminology"
syn = sitk.GetArrayFromImage(sitk.ReadImage(f"{work}/syn/SYN.nii.gz")).astype(np.float64)
gap = float(np.abs(syn - a / 2).max())
# KonfAI's predictor accumulates outputs in float16: a value keeps its half-precision digits
assert gap <= np.abs(a / 2).max() * 2 ** -10, f"the image halved, within half precision: {gap}"
print(f"templates: OK (body {labels.mean():.3f} of the image; synthesis within {gap:.4g} of the image halved)")
EOF
