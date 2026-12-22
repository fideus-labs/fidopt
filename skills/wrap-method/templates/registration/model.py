"""<Method> (<authors>), <what runs, at which pin, with which settings>: the authors' code, fetched on first use.
<One line on what it needs: a GPU, one modality, masks.>

NOTE: do NOT add ``from __future__ import annotations``: KonfAI's config engine relies on runtime-evaluated
annotations (``get_origin``); PEP 563 stringized annotations break binding.
"""

import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
import SimpleITK as sitk
from konfai.network import network

from baselines import BaselineNet, pinned_source  # or pinned_archive, built_source, pinned_environment, fetch

REPOSITORY = "https://github.com/<authors>/<method>"
COMMIT = "<40-character commit>"  # <what that commit is: a tag, a date>


class Engine:
    """Calls the authors' code once per pair. Settings come from ``RegistrationNet``."""

    def __init__(self, setting: int) -> None:
        self._setting = setting

    def __call__(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
        fixed_mask: sitk.Image | None,
        moving_mask: sitk.Image | None,
        device: int,
    ) -> np.ndarray:
        source = pinned_source("<method>", REPOSITORY, COMMIT)
        with tempfile.TemporaryDirectory(prefix="<method>_") as scratch:
            work = Path(scratch)
            sitk.WriteImage(fixed, str(work / "fixed.nii.gz"))
            sitk.WriteImage(moving, str(work / "moving.nii.gz"))
            # ... run the authors' code (an import from `source`, or a subprocess), read what it writes ...
            field = sitk.ReadImage(str(work / "field.nii.gz"), sitk.sitkVectorFloat32)
        # The contract: mm along the world (ITK, LPS) axes, on the fixed grid, as [D, k, j, i].
        # A field in voxels along the index axes: field_from_voxels(displacement_ijk, fixed).
        # A NIfTI tool's RAS field: multiply the first two components by -1.
        # A transform file: sitk.TransformToDisplacementField(transform, sitk.sitkVectorFloat64, fixed.GetSize(),
        #     fixed.GetOrigin(), fixed.GetSpacing(), fixed.GetDirection()).
        return np.ascontiguousarray(np.moveaxis(sitk.GetArrayFromImage(field), -1, 0), dtype=np.float32)


class RegistrationNet(BaselineNet):
    """<Method>, <the authors' defaults>. <CPU or GPU>."""

    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {
            "default:ReduceLROnPlateau": network.LRSchedulersLoader(0)
        },
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"default": network.TargetCriterionsLoader()},
        setting: Annotated[int, "<the authors' name for it: what it does>"] = 1,
    ) -> None:
        super().__init__(Engine(setting), 3, optimizer, schedulers, outputs_criterions)  # 3: the dimension, 2 for a 2D dataset
