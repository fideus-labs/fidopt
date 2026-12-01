"""VSDFullBodyBoneReconstruction (Zenodo record 8302449, version 1.0.0, CC BY-NC-SA 4.0; its CTs are the Virtual
Skeleton Database's, CC BY-NC-SA 3.0 CH): one folder a subject, a post-mortem CT from the pelvis to the feet and its
21 bones.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a subject's id in the record. The pool is its 15 complete subjects whose two blocks were cut from one CT, of
the 31 zips the record lists (LEFT_OUT below says why the others stay out).

Each subject's zip (0.5 to 2.2 GB) is read by HTTP range requests, each member checked against the CRC the zip holds:
the CT the blocks were cut from (<name>.nii, 32-bit floats, or <name>.nrrd, 16-bit; written to RAW once) and the author's two Reconstruction segmentations,
<name>-Pelvis-Thighs_Reconstruction.seg.nrrd and <name>-Shanks-Feet_Reconstruction.seg.nrrd, each on a block of the CT's
voxels cut out by 3D Slicer, for the z subjects turned upside down (the record's Transform-Upside-Down.h5: their CT's
header puts the feet at the top). A case reads:

- image.nii.gz: the CT's voxels inside the smallest box holding both blocks, as delivered, stored as 16-bit integers
  (the values are whole Hounsfield units, checked), under the segmentations' header: the CT's own frame turned upside
  down as the author turned it, so that the head is up; nothing is resampled;
- labels.nii.gz: the 21 bones of both blocks pasted at their place, each bone's Reconstruction segment (bone above 200 HU,
  split at the joints and its surface holes closed by hand) with the space its outer surface encloses filled, the
  marrow included, as the author's bone volumes count it. Femur_L is checked to lie on the patient's left.

Needs SimpleITK, numpy, scipy and requests.
"""
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

RECORD = "https://zenodo.org/records/8302449/files/"
API = "https://zenodo.org/api/records/8302449"
LEFT_OUT = {"Phantom001",  # no subject
            "010", "015", "016", "017",  # the pelvis and the legs are two CTs in two frames
            "019",  # the zip holds no whole CT
            "z013", "z036", "z049", "z050", "z055", "z057", "z061", "z063", "z064", "z066"}  # incomplete or inconsistent, by the author
BLOCKS = ("Pelvis-Thighs", "Shanks-Feet")
BONES = ["femur", "hip", "sacrum", "patella", "tibia", "fibula", "talus", "calcaneus", "tarsal_other", "metatarsal", "phalanges_feet"]
NAMES = [f"{b}_{s}" if b != "sacrum" else b for b in BONES for s in (("left", "right") if b != "sacrum" else ("",))]
LABELS = {n: i for i, n in enumerate(NAMES, 1)}
AUTHOR = {"Hip": "hip", "Femur": "femur", "Sacrum": "sacrum", "Patella": "patella", "Tibia": "tibia", "Fibula": "fibula", "Talus": "talus",
          "Calcaneus": "calcaneus", "Tarsals": "tarsal_other", "Metatarsals": "metatarsal", "Phalanges": "phalanges_feet"}


def corpus_name(author: str) -> str:
    """Femur_L -> femur_left, Sacrum -> sacrum."""
    bone, _, side = author.partition("_")
    return AUTHOR[bone] + {"L": "_left", "R": "_right", "": ""}[side]


def segments(header: str) -> dict[int, str]:
    """label value -> corpus name, from a .seg.nrrd header (Segment<k>_LabelValue, Segment<k>_Name)."""
    values = dict(re.findall(r"Segment(\d+)_LabelValue:=(\d+)", header))
    return {int(values[k]): corpus_name(n.strip()) for k, n in re.findall(r"Segment(\d+)_Name:=(.*)", header)}


def main() -> None:
    if sys.argv[1] == "--pool":
        with urllib.request.urlopen(API, timeout=120) as response:
            zips = [f["key"].removesuffix(".zip") for f in json.load(response)["files"]]
        for case in set(zips) - LEFT_OUT:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        archive = open_zip(RECORD + f"{case}.zip")
        members = archive.namelist()
        stem = next(m for m in members if m.endswith(f"-{BLOCKS[0]}_Reconstruction.seg.nrrd")).removesuffix(f"-{BLOCKS[0]}_Reconstruction.seg.nrrd")
        ct_member = next(m for m in members if m in (stem + ".nii", stem + ".nrrd"))  # the whole CT the blocks were cut from
        ct_path = raw / case / Path(ct_member).name
        if not ct_path.exists():
            ct_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(ct_member) as source, open(ct_path.with_suffix(".part"), "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
            ct_path.with_suffix(".part").replace(ct_path)
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(ct_path))
        reader.ReadImageInformation()
        spacing, size = np.array(reader.GetSpacing()), np.array(reader.GetSize())
        axes, origin = np.reshape(reader.GetDirection(), (3, 3)), np.array(reader.GetOrigin())
        blocks = []
        for block in BLOCKS:
            name = f"{stem}-{block}_Reconstruction.seg.nrrd"
            path = raw / case / Path(name).name
            path.write_bytes(archive.read(name))
            seg = sitk.ReadImage(str(path))
            flip = np.round(np.diag(axes.T @ np.reshape(seg.GetDirection(), (3, 3))))  # +1: the CT's frame; -1 on x and z: turned upside down
            assert np.allclose(np.abs(flip), 1) and np.allclose(axes.T @ np.reshape(seg.GetDirection(), (3, 3)), np.diag(flip), atol=1e-4), (case, block)
            turn = axes @ np.diag(flip) @ axes.T  # the author's turn about the CT's world origin, its own inverse
            start = axes.T @ (turn @ np.array(seg.GetOrigin()) - origin) / spacing  # the block's first voxel in the CT's index space
            assert np.allclose(start, np.round(start), atol=1e-3) and np.allclose(seg.GetSpacing(), spacing, atol=1e-4), (case, block, start)
            text = path.read_bytes().split(b"\n\n")[0].decode()
            blocks.append((np.round(start).astype(int), sitk.GetArrayFromImage(seg), segments(text), flip))
        assert all(np.array_equal(b[3], blocks[0][3]) for b in blocks), (case, "the blocks are turned differently")
        clipped, lost = [], 0  # a block may reach a few slices past the CT: the bone there (002's iliac crest, drawn on its
        for start, array, names, flip in blocks:  # thorax CT) has no image under it and is cut off, counted
            a, b = np.maximum(start, 0), np.minimum(start + np.array(array.shape[::-1]), size)
            inside = array[a[2] - start[2]:b[2] - start[2], a[1] - start[1]:b[1] - start[1], a[0] - start[0]:b[0] - start[0]]
            lost += int(np.isin(array, list(names)).sum() - np.isin(inside, list(names)).sum())
            clipped.append((a, inside, names, flip))
        blocks = clipped
        low = np.min([b[0] for b in blocks], 0)
        high = np.max([b[0] + np.array(b[1].shape[::-1]) for b in blocks], 0)
        reader.SetExtractIndex(low.tolist())
        reader.SetExtractSize((high - low).tolist())
        ct = reader.Execute()
        values = sitk.GetArrayFromImage(ct)
        assert np.array_equal(values, np.round(values)) and values.min() >= -32768 and values.max() <= 32767, (case, "not whole HU")
        labels = np.zeros(values.shape, np.uint8)
        for start, array, names, _ in blocks:
            z, y, x = (start - low)[::-1]
            region = labels[z:z + array.shape[0], y:y + array.shape[1], x:x + array.shape[2]]
            for value, name in names.items():
                bone = array == value
                assert not (bone & (region > 0) & (region != LABELS[name])).any(), (case, name, "two bones meet")
                region[bone] = LABELS[name]
        boxes = ndimage.find_objects(labels, max_label=len(LABELS))
        for name, value in LABELS.items():  # each bone's enclosed space filled, inside its own box
            assert boxes[value - 1], (case, name, "missing")
            part = labels[boxes[value - 1]]
            part[ndimage.binary_fill_holes(part == value) & (part == 0)] = value
        flip = blocks[0][3]
        image = sitk.GetImageFromArray(values.astype(np.int16))
        image.SetSpacing(spacing.tolist())
        turn = axes @ np.diag(flip) @ axes.T
        image.SetDirection((axes @ np.diag(flip)).ravel().tolist())
        image.SetOrigin((turn @ (origin + axes @ (low * spacing))).tolist())
        mask = sitk.GetImageFromArray(labels)
        mask.CopyInformation(image)
        centre = lambda name: np.mean([image.TransformIndexToPhysicalPoint([int(v) for v in p[::-1]]) for p in np.argwhere(labels == LABELS[name])[::5000]], 0)
        assert centre("femur_left")[0] > centre("femur_right")[0], (case, "left and right swapped")
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "labels.nii.gz"), True)
        voxel = np.prod(spacing) / 1000
        print(case, image.GetSize(), np.round(spacing, 3).tolist(), f"{lost} bone voxels past the CT cut off,", {n: round(float((labels == v).sum() * voxel)) for n, v in LABELS.items() if n.startswith(("femur", "hip", "sacrum", "tibia"))}, flush=True)


if __name__ == "__main__":
    main()
