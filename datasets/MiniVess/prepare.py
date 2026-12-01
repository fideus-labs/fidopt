"""MiniVess: one folder a volume, from the dataset's EBRAINS bucket (doi.org/10.25493/HPBE-YHK, BUCKET below).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a volume, mvNN; the pool is every volume of the bucket's listing, mv01 to mv70. A volume's raw/mvNN.nii.gz,
seg/mvNN_y.nii.gz and json/mvNN.json are downloaded into RAW under those names when missing, each checked against the
MD5 the listing gives. Values and orientation are preserved; the sidecar spacing is in micrometres. Any foreground
value in the binary segmentation is label 1. Needs requests.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, download_file

BUCKET = "https://data-proxy.ebrains.eu/api/v1/buckets/d-bf268b89-1420-476b-b428-b85a913eb523"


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
    reply = _session().get(BUCKET, params={"limit": 1000}, timeout=300)
    reply.raise_for_status()
    md5 = {item["name"]: item["hash"] for item in reply.json()["objects"]}
    if sys.argv[1] == "--pool":
        for key in md5:
            if match := re.fullmatch(r"seg/(mv\d+)_y\.nii\.gz", key):
                (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, info = Path(sys.argv[1]), json.loads(Path(__file__).with_name("dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    for name in names:
        for key in (f"raw/{name}.nii.gz", f"seg/{name}_y.nii.gz", f"json/{name}.json"):
            download_file(raw / key, f"{BUCKET}/{key}", md5[key])
    prepare(raw, Path(sys.argv[2]), names)
