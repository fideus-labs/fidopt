"""SELMA3D 2024's annotated training patches (BioImage Archive S-BIAD1196): one folder a patch. One script for the four
datasets, one a structure: SELMA3D_Vessels, SELMA3D_Plaques, SELMA3D_CFos and SELMA3D_Nuclei.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

standard(dataset) runs it on one of the four (SELMA3D_Vessels here): the pool is every patch of the dataset's folder of
the deposit as source_checksums.json lists it (VessAP_vessel's 24 here), and the cases by default are the dataset's
descriptor's. A case is patch_<k>, the deposit's patchvolume_<k>. Its files are fetched whole from the deposit's folder
SELMA3D_training_annotated (https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/196/S-BIAD1196/Files/SELMA3D_training_annotated),
kept in RAW under their path there and read from there next time, each checked against its sha256 in
source_checksums.json, which pins every file of the deposit.
image.nii.gz is the patch's first channel (_0000), its values kept, written as 16-bit when they all are integers from 0
to 65535 (the acquisition's depth); a vessel patch's second channel (_0001) is not read. labels.nii.gz is the
patch's mask, every nonzero value 1. The headers give no voxel size: the spacing stays 1. Nothing is resampled.
Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
URL = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/196/S-BIAD1196/Files/SELMA3D_training_annotated"
FOLDERS = {"SELMA3D_Vessels": "VessAP_vessel", "SELMA3D_Plaques": "AD_plaques", "SELMA3D_CFos": "cFos-Active_Neurons",
           "SELMA3D_Nuclei": "shannel_cells"}
SHA256 = json.loads((HERE / "source_checksums.json").read_text())


def read(raw: Path, path: str) -> sitk.Image:
    """raw/<path>, the deposit's file, fetched whole when it is not there and checked against its pinned sha256."""
    file = raw / path
    if not file.exists():
        remote = Remote(f"{URL}/{path}")
        data = bytearray(remote.size)
        remote.readinto(data)  # the whole file in one request
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    if hashlib.sha256(file.read_bytes()).hexdigest() != SHA256[path]:
        raise ValueError(f"{file}: not the file pinned")
    return sitk.ReadImage(str(file))


def standard(dataset: str) -> None:
    """The docstring's two lines on one of the four datasets, sys.argv after the script."""
    folder = FOLDERS[dataset]
    if sys.argv[1] == "--pool":
        for path in SHA256:
            if match := re.fullmatch(rf"{folder}/gt/patchvolume_(\d+)\.nii\.gz", path):
                (Path(sys.argv[2]) / f"patch_{match[1]}").mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((HERE.parent / dataset / "dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        index = name.removeprefix("patch_")
        image = read(raw, f"{folder}/raw/patchvolume_{index}_0000.nii.gz")
        mask = read(raw, f"{folder}/gt/patchvolume_{index}.nii.gz")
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


if __name__ == "__main__":
    standard("SELMA3D_Vessels")
