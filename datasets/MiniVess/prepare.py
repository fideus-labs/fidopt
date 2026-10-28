"""MiniVess: python prepare.py RAW OUT [mvNN ...].
RAW contains raw/mvNN.nii.gz, seg/mvNN_y.nii.gz and json/mvNN.json from the
EBRAINS bucket in dataset.json. Values and orientation are preserved; the sidecar
spacing is in micrometres. Any foreground value in the binary segmentation is label 1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def prepare(raw, out, names):
    for name in names:
        metadata = json.loads((raw / "json" / f"{name}.json").read_text())
        image = sitk.ReadImage(str(raw / "raw" / f"{name}.nii.gz"))
        labels = sitk.ReadImage(str(raw / "seg" / f"{name}_y.nii.gz"))
        size = tuple(metadata[k] for k in ("pixels x", "pixels y", "z slices"))
        spacing = tuple(metadata[k] for k in ("physical size x", "physical size y", "z step-size"))
        if image.GetSize() != size or labels.GetSize() != size:
            raise ValueError(f"Dimensions differ from the sidecar: {name}")
        for get in ("GetSpacing", "GetOrigin", "GetDirection"):
            if not np.allclose(getattr(image, get)(), getattr(labels, get)(), rtol=0, atol=1e-6):
                raise ValueError(f"Image and truth grid differ: {name}, {get}")
        # mv43 has z step-size=0 in the release sidecar; both NIfTI headers say 5 µm.
        if name == "mv43" and spacing[2] == 0:
            header = image.GetSpacing()
            if not np.all(np.isfinite(header)) or not np.all(np.asarray(header) > 0):
                raise ValueError(f"Invalid NIfTI spacing: {name}")
            spacing = (spacing[0], spacing[1], header[2])
        if not np.allclose(image.GetSpacing(), spacing, rtol=0, atol=1e-5):
            raise ValueError(f"Spacing differs from the sidecar: {name}")
        values = sitk.GetArrayFromImage(labels)
        if len(np.unique(values)) != 2 or np.min(values) != 0:
            raise ValueError(f"Expected binary vessel mask: {name}")
        image.SetSpacing(spacing)
        labels = sitk.GetImageFromArray((values > 0).astype(np.uint8))
        labels.CopyInformation(image)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(name, image.GetSize(), int(np.count_nonzero(values)), "vessel voxels", flush=True)


if __name__ == "__main__":
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
