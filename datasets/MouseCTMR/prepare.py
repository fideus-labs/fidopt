"""Preclinical CT and MRI liver dataset (Aachen), its study "CT-MRI whole body": one folder a mouse, the CT (fixed) and
the MRI (moving) of its session 4.5 hours after the injection, from the dataset's Coscine resource "Liver Imaging V8
S3" (doi.org/10.5281/zenodo.17130082 is the static site that lists it; open, no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a mouse; the pool is the mice the resource holds the four files of at 4.5 hours, M24 to M35, as the site's
file index (INDEX) lists them. The index is rebuilt every day with download links that last 24 hours. The four files of
a mouse (CT140_<M>_4-5h.nii, MRI140_<M>_4-5h.nii, Organs_CT_<M>_4-5h.segff, Organs_MRI_<M>_4-5h.segff) are read from
RAW when they are there, else from those links right after the index: the images by HTTP ranges (the MRI's mixed
channel, 185 of its 555 MB), the organ maps downloaded whole to RAW. The provider gives no checksum. Uses SimpleITK,
numpy and pygff (which reads Imalytics' .segff files).

The CT is the provider's 0.14 mm image (CT140), in Hounsfield units plus 1000 (air at 0, soft tissue at 1050 to
1100): 1000 is subtracted and the values rounded to integers. The MRI is the Dixon T2-weighted turbo RARE on the
provider's 0.14 mm grid (MRI140), three channels in one file, fat, water and mixed (the mean of the two, to the voxel):
the mixed one is kept, its values as they are. The organ maps are the provider's, made on each image in Imalytics
Preclinical; their classes, numbered differently from file to file and named in it, are renumbered by name, one
numbering for the dataset (LABELS). The spleen, which the paper says was only partly segmented on CT, goes to a map of
its own (1, the other label set "spleen"), empty where a map has none (M29's CT).

The CT and its organ map share one grid, in the CT's frame. The MRI comes in its own frame. The provider fused the two
through petrolatum markers in the animal holder, and each MRI organ map comes on its CT's grid, placed in the MRI's
frame by its header, which therefore holds the provider's rigid transform from the CT to the MRI. The MRI is put in the CT's frame through it, by its header only (nothing is
resampled), and its organ map lands on the CT's grid exactly. No mouse is dropped.
"""
import html
import json
import re
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

INDEX = "https://catgonzftw1.github.io/preclinical_imaging/Liver_Imaging_V8_S3/files.html"
FILES = ("CT140_{}_4-5h.nii", "MRI140_{}_4-5h.nii", "Organs_CT_{}_4-5h.segff", "Organs_MRI_{}_4-5h.segff")
LABELS = {"Liver": 1, "HeartLung": 2, "Kidney": 3, "Stomach": 4, "Intestine": 5, "Caecum": 6, "Colon": 7, "Bladder": 8,
          "Bone": 9, "Brain": 10, "Spine": 11, "Gall bladder": 12, "Thyroid": 13}  # 1 to 8 on both images, 9 on the CT only, 10 to 13 on the MRI only
APART = "Spleen"
FLIP = np.diag([-1.0, -1.0, 1.0])  # Imalytics and NIfTI give RAS coordinates, ITK LPS


def read(name: str, start: int = 0, size: int | None = None) -> bytes:
    if (raw / name).exists():
        with open(raw / name, "rb") as stream:
            stream.seek(start)
            return stream.read(-1 if size is None else size)
    end = "" if size is None else start + size - 1
    with urllib.request.urlopen(urllib.request.Request(links[name], headers={"Range": f"bytes={start}-{end}"}), timeout=600) as stream:
        return stream.read()


def placed(array: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """A (z, y, x) array as an image, placed by the provider's RAS affine (index -> point)."""
    image = sitk.GetImageFromArray(np.ascontiguousarray(array))
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    image.SetSpacing(spacing.tolist())
    image.SetDirection((FLIP @ affine[:3, :3] / spacing).ravel().tolist())
    image.SetOrigin((FLIP @ affine[:3, 3]).tolist())
    return image


def nifti(name: str, channel: int = 0) -> sitk.Image:
    """One channel of the provider's NIfTI-1 files: float32, placed by the sform as ITK reads it."""
    header = read(name, 0, 348)
    dim, datatype = struct.unpack("<8h", header[40:56]), struct.unpack("<h", header[70:72])[0]
    offset, slope, inter = struct.unpack("<3f", header[108:120])
    assert struct.unpack("<i", header[:4])[0] == 348 and datatype == 16 and slope in (0, 1) and inter == 0, name
    assert struct.unpack("<2h", header[252:256]) == (0, 1), name  # no qform, an sform
    shape = dim[3:0:-1]
    block = 4 * int(np.prod(shape))
    array = np.frombuffer(read(name, int(offset) + channel * block, block), "<f4").reshape(shape)
    return placed(array, np.array(struct.unpack("<12f", header[280:328]), float).reshape(3, 4))


def organs(name: str) -> tuple[sitk.Image, sitk.Image, str]:
    """The organ map renumbered by LABELS, the spleen apart, and the names found."""
    path = raw / name  # pygff maps a file
    if not path.exists():
        part = raw / f"{name}.part"
        part.write_bytes(read(name))
        part.replace(path)
    segmentation = pygff.load(str(path))
    array = np.array(np.asarray(segmentation)[0, 0])
    labels, spleen = np.zeros_like(array), np.zeros_like(array)
    found = []
    for organ, info in segmentation.info.get_class_dict().items():
        voxels = array == info["index"]
        if organ in LABELS:
            labels[voxels] = LABELS[organ]
        elif organ == APART:
            spleen[voxels] = 1
        else:
            assert organ == "unclassified" or not voxels.any(), (name, organ)  # M29's MRI map names an empty class "tmp"
            continue
        found.append(organ)
    affine = segmentation.info.affine
    return placed(labels, affine), placed(spleen, affine), ", ".join(found)


def matrix(image: sitk.Image) -> np.ndarray:
    """Index -> point (LPS), as a 4 x 4 matrix."""
    out = np.eye(4)
    out[:3, :3] = np.array(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    out[:3, 3] = image.GetOrigin()
    return out


page = urllib.request.urlopen(INDEX, timeout=120).read().decode()
links = {html.unescape(n).strip(): html.unescape(u) for n, u in re.findall(r'<tr>\s*<td>([^<]*)</td>.*?<a href="([^"]*)"', page, re.S)}
if sys.argv[1] == "--pool":
    for mouse in {name.split("_")[1] for name in links if name.startswith("CT140_")}:
        if all(file.format(mouse) in links for file in FILES):
            (Path(sys.argv[2]) / mouse).mkdir(parents=True, exist_ok=True)
    sys.exit()
import pygff  # the cases need it, the pool does not

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
raw.mkdir(parents=True, exist_ok=True)
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for mouse in sys.argv[3:] or info["cases"] + info["development"]:
    ct = nifti(f"CT140_{mouse}_4-5h.nii")
    mr = nifti(f"MRI140_{mouse}_4-5h.nii", 2)  # fat, water, mixed
    ct_labels, ct_spleen, ct_found = organs(f"Organs_CT_{mouse}_4-5h.segff")
    mr_labels, mr_spleen, mr_found = organs(f"Organs_MRI_{mouse}_4-5h.segff")
    assert ct_labels.GetSize() == mr_labels.GetSize() == ct.GetSize(), mouse
    assert np.allclose(matrix(ct_labels), matrix(ct), atol=1e-4), mouse
    fusion = matrix(mr_labels) @ np.linalg.inv(matrix(ct))  # a point of the CT -> the same point in the MRI's frame
    rotation = fusion[:3, :3]
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) and np.linalg.det(rotation) > 0, mouse  # rigid
    back = np.linalg.inv(fusion)
    mr.SetOrigin((back[:3, :3] @ mr.GetOrigin() + back[:3, 3]).tolist())
    mr.SetDirection((back[:3, :3] @ np.array(mr.GetDirection()).reshape(3, 3)).ravel().tolist())
    hu = np.rint(sitk.GetArrayViewFromImage(ct) - 1000.0)
    assert -32768 <= hu.min() and hu.max() <= 32767, mouse
    fixed = sitk.GetImageFromArray(hu.astype(np.int16))
    fixed.CopyInformation(ct)
    for image in (ct_labels, ct_spleen, mr_labels, mr_spleen):
        image.CopyInformation(ct)  # the CT's grid: the CT's own maps, and the MRI's through the provider's fusion
    folder = out / mouse
    folder.mkdir(parents=True, exist_ok=True)
    for image, name in ((fixed, "fixed_CT"), (mr, "moving_MR"), (ct_labels, "fixed_labels"), (mr_labels, "moving_labels"),
                        (ct_spleen, "fixed_spleen"), (mr_spleen, "moving_spleen")):
        sitk.WriteImage(image, str(folder / f"{name}.nii.gz"), True)
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    print(mouse, f"fusion {angle:.1f} degrees, {np.linalg.norm(fusion[:3, 3]):.1f} mm;", "CT:", ct_found, "| MRI:", mr_found, flush=True)
