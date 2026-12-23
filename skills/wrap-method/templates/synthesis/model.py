"""<Method> (<authors>), <what runs, at which pin, with which settings>: the authors' code, fetched on first use.
<One line on what it makes: a CT from an MR, a CT from a CBCT; and what it needs: a GPU, a mask.>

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
    """Calls the authors' code once per image. Settings come from ``SynthesisNet``."""

    def __init__(self, setting: int) -> None:
        self._setting = setting

    def __call__(self, image: sitk.Image, mask: sitk.Image | None, device: int) -> np.ndarray:
        source = pinned_source("<method>", REPOSITORY, COMMIT)
        with tempfile.TemporaryDirectory(prefix="<method>_") as scratch:
            work = Path(scratch)
            sitk.WriteImage(image, str(work / "image.nii.gz"))
            # ... run the authors' code (an import from `source`, or a subprocess), read the image it writes ...
            synthetic = sitk.ReadImage(str(work / "synthetic.nii.gz"), sitk.sitkFloat32)
        # The contract: the image of the target modality on the input's grid, in that modality's units (Hounsfield
        # units for a CT), finite everywhere. An image the tool writes on another grid is resampled onto the input's.
        return sitk.GetArrayFromImage(synthetic)[None].astype(np.float32)  # [1, k, j, i]


class SynthesisNet(ExternalNet):
    """<Method>, <the authors' defaults>: <source modality> to <target modality>. <CPU or GPU>."""

    def __init__(
        self,
        setting: Annotated[int, "<the authors' name for it: what it does>"] = 1,
    ) -> None:
        super().__init__(Engine(setting), 2, (1,), "Synthetic", 3)  # the image, then its mask (None when not given); 3: the dimension, 2 for a 2D dataset
