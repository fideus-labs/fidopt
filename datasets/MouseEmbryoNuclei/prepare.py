"""BBBC050: one folder a time point of a mouse embryo, from the Broad Bioimage Benchmark Collection
(bbbc.broadinstitute.org/BBBC050), its Images.zip (134,087,127 bytes) and GroundTruth.zip (2,103,460 bytes) of
https://data.broadinstitute.org/bbbc/BBBC050/, read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is test_Emb1_t001 or train_Emb01_t001: a volume of the provider's test or training split that has a QCANet
ground truth. The pool is every such volume, listed from the two zips' members. Only the members of the cases asked
for are downloaded, and zipfile checks each one's CRC; RAW holds them only while they are read. TIFF slices retain their
order and values; spacing comes from the provider page, in micrometres. Nonzero QCANet instance IDs become one semantic
nuclei label. No image is resampled. Needs requests.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://data.broadinstitute.org/bbbc/BBBC050/{}.zip"
SIZE = {"Images": 134087127, "GroundTruth": 2103460}


def archive(name):
    files = open_zip(URL.format(name))
    if files.fp.raw.size != SIZE[name]:
        raise SystemExit(f"{name}.zip is not the archive pinned")
    return files


def prepare(images, truth, raw, out, names):
    raw.mkdir(parents=True, exist_ok=True)
    for name in names:
        split, sample = name.split("_", 1)
        if split not in ("train", "test"):
            raise ValueError(f"Unknown provider split: {split}")
        with tempfile.TemporaryDirectory(dir=raw) as temporary:
            image_file, label_file = Path(temporary) / "image.tif", Path(temporary) / "labels.tif"
            image_file.write_bytes(images.read(f"Images/{split}/Images/{sample}.tif"))
            label_file.write_bytes(truth.read(f"GroundTruth/{split}/GroundTruth_QCANet/{sample}.tif"))
            image, labels = sitk.ReadImage(str(image_file)), sitk.ReadImage(str(label_file))
        if image.GetDimension() != 3 or image.GetSize() != labels.GetSize():
            raise ValueError(f"Image and truth disagree: {name}")
        values = sitk.GetArrayFromImage(labels)
        if not np.any(values > 0) or not np.isfinite(values).all():
            raise ValueError(f"Empty or non-finite nuclei truth: {name}")
        image.SetSpacing((0.8, 0.8, 2.0 if split == "test" else 1.75))
        labels = sitk.GetImageFromArray((values > 0).astype(np.uint8))
        labels.CopyInformation(image)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(name, image.GetSize(), int(np.count_nonzero(values)), "nucleus voxels", flush=True)


if __name__ == "__main__":
    images, truth = archive("Images"), archive("GroundTruth")
    if sys.argv[1] == "--pool":
        members = set(images.namelist())
        for item in truth.namelist():
            match = re.fullmatch(r"GroundTruth/(train|test)/GroundTruth_QCANet/([^/]+)\.tif", item)
            if match and f"Images/{match[1]}/Images/{match[2]}.tif" in members:
                (Path(sys.argv[2]) / f"{match[1]}_{match[2]}").mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    prepare(images, truth, Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
