"""The Montgomery County chest X-ray set, 138 frontal radiographs with their lungs drawn by hand, and the hearts drawn on
the same radiographs by another group: one folder a radiograph.

    python prepare.py NLM PHYSIONET OUT [CASE ...]

NLM is the set's folder at the National Library of Medicine, local or at its URL
(https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet),
which carries no version: each file read is pinned in source.json by its S3 ETag (the MD5 of the file), asked with
If-Match from the URL and checked against the MD5 of a local file, so a file that changed refuses to read. PHYSIONET is version 1.0.0 of 'Heart and lung segmentations for MIMIC-CXR/MIMIC-CXR-JPG and
Montgomery County TB databases' on PhysioNet (doi.org/10.13026/0k35-mb65), local or at its URL
(https://physionet.org/files/heart-lung-segmentations-data/1.0.0), whose SHA256SUMS.txt each heart mask is
checked against. Only the cases asked for are read, by default the twenty-five of source.json (the thirteen test and twelve
development cases); another case needs its line in source.json first. A case is named by its radiograph,
MCUCXR_<number>_<0 normal, 1 tuberculosis>, the name of its files: CXR_png/<case>.png, the radiograph,
ManualMask/leftMask/<case>.png and ManualMask/rightMask/<case>.png, the two lungs, and, on PhysioNet,
mgmy_masks/<case>.png, the heart.

image.nii.gz is the radiograph as stored, a 2D grey image, with the pixel size the set's ReadMe gives (0.0875 mm).
labels.nii.gz holds lung_left (1), lung_right (2) and heart (3), left and right the patient's. The set names its lung
masks by the side of the image, not of the patient: the radiographs are seen from the front, the heart on the image's
right, so leftMask is the patient's right lung and rightMask the patient's left lung (checked on every case: the heart
lies nearer rightMask). Where the heart mask covers a lung pixel, the pixel stays lung: the lungs are the set's own
truth. Nothing else is changed.
Needs SimpleITK and numpy, and requests for the URLs.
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

SPACING = 0.0875  # mm, NLM-MontgomeryCXRSet-ReadMe.pdf
nlm, physionet, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"), Path(sys.argv[3])
pins = json.loads((Path(__file__).parent / "source.json").read_text())


def content(source: str, path: str, etag: str | None = None) -> bytes:
    """A file, local or at a URL; with etag, the version pinned (If-Match from the URL, its MD5 when local)."""
    if not source.startswith(("http://", "https://")):
        data = Path(source, path).read_bytes()
    else:
        file = Remote(f"{source}/{path}")
        if etag:
            file.session.headers["If-Match"] = f'"{etag}"'  # the file pinned, or no file (412)
        data = bytearray(file.size)
        file.readinto(data)
        data = bytes(data)
    assert not etag or hashlib.md5(data).hexdigest() == etag, f"{path}: not the file pinned in source.json"
    return data


def nlm_file(case: str, role: str) -> bytes:
    return content(nlm, pins[case][role]["path"], pins[case][role]["etag"])


def png(data: bytes) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".png") as file:  # ITK reads a PNG from a file
        file.write(data)
        file.flush()
        image = sitk.ReadImage(file.name)
    assert image.GetDimension() == 2
    return image


def mask(data: bytes, size: tuple) -> np.ndarray:
    image = png(data)
    assert image.GetSize() == size, f"a mask of {image.GetSize()} on a radiograph of {size}"
    array = sitk.GetArrayFromImage(image)
    return (array[..., 0] if array.ndim == 3 else array) > 0


sums = dict(line.split()[::-1] for line in content(physionet, "SHA256SUMS.txt").decode().splitlines() if line.strip())
for case in sys.argv[4:] or sorted(pins):
    radiograph = png(nlm_file(case, "radiograph"))
    assert radiograph.GetNumberOfComponentsPerPixel() == 1, case
    radiograph.SetSpacing((SPACING, SPACING))
    heart_png = content(physionet, f"mgmy_masks/{case}.png")
    assert hashlib.sha256(heart_png).hexdigest() == sums[f"mgmy_masks/{case}.png"], f"{case}: not PhysioNet's heart"
    size = radiograph.GetSize()
    right = mask(nlm_file(case, "leftMask"), size)  # the image's left: the patient's right
    left = mask(nlm_file(case, "rightMask"), size)
    heart = mask(heart_png, size)
    assert left.any() and right.any() and heart.any() and not (left & right).any(), case
    x = {name: np.nonzero(m)[1].mean() for name, m in (("left", left), ("right", right), ("heart", heart))}
    assert x["right"] < x["heart"] < x["left"] and x["left"] - x["heart"] < x["heart"] - x["right"], f"{case}: sides {x}"
    labels = np.zeros(left.shape, np.uint8)
    labels[heart], labels[left], labels[right] = 3, 1, 2
    image = sitk.GetImageFromArray(labels)
    image.CopyInformation(radiograph)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(radiograph, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(image, str(folder / "labels.nii.gz"), True)
    print(case, flush=True)
