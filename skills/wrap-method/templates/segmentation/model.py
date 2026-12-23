"""<Method> (<authors>), <what runs, at which pin, with which settings>: the authors' code, fetched on first use.
<One line on what it needs: a GPU, one modality, a mask.>

NOTE: do NOT add ``from __future__ import annotations``: KonfAI's config engine relies on runtime-evaluated
annotations (``get_origin``); PEP 563 stringized annotations break binding.
"""

import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
import SimpleITK as sitk
from konfai.network.external import ExternalNet
from konfai_apps.pinned import pinned_source  # or pinned_archive, fetch

REPOSITORY = "https://github.com/<authors>/<method>"
COMMIT = "<40-character commit>"  # <what that commit is: a tag, a date>


class Engine:
    """Calls the authors' code once per image. Settings come from ``SegmentationNet``."""

    def __init__(self, setting: int) -> None:
        self._setting = setting

    def __call__(self, image: sitk.Image, mask: sitk.Image | None, device: int) -> np.ndarray:
        source = pinned_source("<method>", REPOSITORY, COMMIT)
        with tempfile.TemporaryDirectory(prefix="<method>_") as scratch:
            work = Path(scratch)
            sitk.WriteImage(image, str(work / "image.nii.gz"))
            # ... run the authors' code (an import from `source`, or a subprocess), read the label map it writes ...
            labels = sitk.ReadImage(str(work / "labels.nii.gz"))
        # The contract: the label map on the image's grid, in the method's own ids, each named in app.json's
        # "terminology". A map the tool writes on another grid is resampled onto the image's with nearest neighbours.
        return sitk.GetArrayFromImage(labels)[None].astype(np.float32)  # [1, k, j, i]


class SegmentationNet(ExternalNet):
    """<Method>, <the authors' defaults>. <CPU or GPU>."""

    def __init__(
        self,
        setting: Annotated[int, "<the authors' name for it: what it does>"] = 1,
    ) -> None:
        super().__init__(Engine(setting), 2, (1,), "Segmentation", 3)  # the image, then its mask (None when not given); 3: the dimension, 2 for a 2D dataset
