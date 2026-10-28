"""BBBC050: python prepare.py RAW OUT [CASE ...].
RAW holds Images.zip and GroundTruth.zip from https://data.broadinstitute.org/bbbc/BBBC050/.
A case is test_Emb1_t001 or train_Emb1_t001. TIFF slices retain their order and values;
spacing comes from the provider page, in micrometres. Nonzero QCANet instance IDs
become one semantic nuclei label. No image is resampled.
"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def prepare(raw, out, names):
    with zipfile.ZipFile(raw / "Images.zip") as images, zipfile.ZipFile(raw / "GroundTruth.zip") as truth:
        for name in names:
            split, sample = name.split("_", 1)
            if split not in ("train", "test"):
                raise ValueError(f"Unknown provider split: {split}")
            with tempfile.TemporaryDirectory() as temporary:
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
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
