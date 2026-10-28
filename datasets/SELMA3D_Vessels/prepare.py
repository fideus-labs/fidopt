"""SELMA3D 2024's annotated training patches (BioImage Archive S-BIAD1196): one folder a patch, for the four datasets
SELMA3D_Vessels, SELMA3D_Plaques, SELMA3D_CFos and SELMA3D_Nuclei.

    python prepare.py STRUCTURE SOURCE OUT [CASE ...]

STRUCTURE is vessels, plaques, cfos or nuclei. SOURCE is the deposit's folder SELMA3D_training_annotated, local or at
https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/196/S-BIAD1196/Files/SELMA3D_training_annotated; every file read is
checked against its sha256 in source_checksums.json. A case is patch_<k>, the deposit's patchvolume_<k>.
image.nii.gz is the patch's first channel (_0000), its values kept, written as 16-bit when they all are integers from 0
to 65535 (the acquisition's depth); a vessel patch's second channel (_0001) is not read. labels.nii.gz is the
patch's mask, every nonzero value 1. The headers give no voxel size: the spacing stays 1. Nothing is resampled.
Needs SimpleITK and numpy, and requests for the URL.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
FOLDERS = {"vessels": ("SELMA3D_Vessels", "VessAP_vessel"), "plaques": ("SELMA3D_Plaques", "AD_plaques"),
           "cfos": ("SELMA3D_CFos", "cFos-Active_Neurons"), "nuclei": ("SELMA3D_Nuclei", "shannel_cells")}
SHA256 = json.loads((HERE / "source_checksums.json").read_text())


def read(source: str, path: str) -> sitk.Image:
    if source.startswith(("http://", "https://")):
        remote = Remote(f"{source}/{path}")
        data = bytearray(remote.size)
        remote.readinto(data)  # the whole file in one request
    else:
        data = Path(source, path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[path]:
        raise ValueError(f"{path}: not the file pinned")
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as file:  # ITK reads a NIfTI from a file
        file.write(data)
        file.flush()
        return sitk.ReadImage(file.name)


if __name__ == "__main__":
    structure, source, out = sys.argv[1], sys.argv[2].rstrip("/"), Path(sys.argv[3])
    dataset, folder = FOLDERS[structure]
    info = json.loads((HERE.parent / dataset / "dataset.json").read_text())
    for name in sys.argv[4:] or info["cases"] + info["development"]:
        index = name.removeprefix("patch_")
        image = read(source, f"{folder}/raw/patchvolume_{index}_0000.nii.gz")
        mask = read(source, f"{folder}/gt/patchvolume_{index}.nii.gz")
        values = sitk.GetArrayFromImage(image)
        if values.min() >= 0 and values.max() <= 65535 and np.all(values == np.round(values)):
            image = sitk.Cast(image, sitk.sitkUInt16)
        if image.GetSize() != mask.GetSize():
            raise ValueError(f"{name}: image and mask disagree")
        labels = sitk.GetImageFromArray((sitk.GetArrayFromImage(mask) > 0).astype(np.uint8))
        labels.CopyInformation(image)
        case = out / name
        case.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(case / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(case / "labels.nii.gz"), True)
        print(name, image.GetSize(), image.GetPixelIDTypeAsString(), flush=True)
