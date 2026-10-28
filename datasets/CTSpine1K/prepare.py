"""CTSpine1K (github.com/MIRACLE-Center/CTSpine1K, CC BY-NC-SA 4.0): one folder a CT, the CT and its vertebrae.

    python prepare.py --pool OUT test|train   one empty folder a case of the provider's test or training split
    python prepare.py OUT [CASE ...]          the cases named, by default the descriptor's test and development cases

The files are read from the Hugging Face copy the provider's README points to (alexanderdann/CTSpine1K, pinned to a
commit): raw_data/volumes/<source>/<case>.nii.gz and raw_data/labels/<source>/<case>_seg.nii.gz, 1,005 CTs from four
public collections (COLONOG 784, MSD-T10 150, COVID-19 40, HNSCC-3DCT-RT 31), and metadata/data_split.txt, the
provider's split (trainset 610, test_public 197, test_private 198). A case is named as the split names it.

- image.nii.gz: the copy's file as delivered.
- labels.nii.gz: the copy's mask (1 to 25, C1 to L6) on the CT's header: the two grids are checked to be the same
  within a hundredth of a millimetre, then the mask takes the CT's header exactly. A piece of a label (its voxels
  connected through faces, edges or corners) under 50 voxels that touches neither the first nor the last slice is
  set to 0: editing leftovers, such as liver_113's two voxels of C6 on C7's border or the 1 to 40 voxels a vertebra
  leaves around its main piece. On 20 cases the pieces fall in two groups, 1 to 40 voxels and 109 voxels or more; a
  vertebra the field cuts keeps its sliver at the edge whatever its size (1 to 466 voxels).

Left out of both pools, so that no scan is in two datasets of the corpus: the CT COLONOGRAPHY patients that
CTColonography and HQColon build (read from their descriptors), the decathlon's liver scans that MSD_Liver builds and
the twins of CTORG's (MSD_Liver's notes), the 28 CT-ORG scans of CTORG_Reg by their decathlon names (CTORG_REG),
and liver_28 to liver_47, the scans of 3D-IRCADb-01, whose headers lost the
scanner's geometry (MSD_Liver leaves them out too).

Needs SimpleITK, numpy, scipy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

COPY = "https://huggingface.co/datasets/alexanderdann/CTSpine1K/resolve/9b454add169b94f2c322ad6f08b66823975e8dbd/"
HERE = Path(__file__).resolve().parent
CTORG = {f"liver_{n}" for n in (0, 2, 6, 7, 8, 10, 12, 13, 15, 21, 24, 25, 48, 63, 69, 75, 97, 99, 114, 122)}
IRCAD = {f"liver_{n}" for n in range(28, 48)}
# CTORG_Reg's scans (CT-ORG's numbers) as the decathlon's: its 18 fixed scans by size and voxel size against the copy's
# headers (CT-ORG's 17 is liver_20; 19, 20, 127 and 135 have the grid of none of the copy's 150 liver scans), its
# moving scans, stored on their fixed scan's grid, by resampling the candidate through the pair's alignment onto it
# (a correlation of 0.9995 to 1 and 0.0 to 0.8 HU apart: CT-ORG's 51, 54, 56, 95, 111, 113 and 120 are liver_N of
# the same number, its 134 is liver_19); CT-ORG's 78 and 131, not tried, are liver scans the copy does not hold by
# number (no liver_78 nor liver_131 in it).
CTORG_REG = {f"liver_{n}" for n in (1, 3, 5, 9, 14, 19, 20, 49, 51, 54, 56, 65, 67, 78, 89, 91, 95, 96, 101, 111, 113,
                                    120, 128, 131)}
SMALL = 50  # voxels: a smaller piece of a label off the first and last slices is an editing leftover


def held() -> set:
    named = set()
    for other in ("CTColonography", "HQColon", "MSD_Liver"):
        info = json.loads((HERE.parent / other / "dataset.json").read_text())
        named |= set(info["cases"] + info["development"])
    return named | CTORG | CTORG_REG | IRCAD


def source(case: str) -> str:
    return ("MSD-T10" if case.startswith("liver_") else "COVID-19" if case.startswith("volume-covid19") else
            "HNSCC-3DCT-RT" if case.startswith("HN_") else "COLONOG")


session = _session()
if sys.argv[1] == "--pool":
    split, part = {}, None
    for word in session.get(COPY + "metadata/data_split.txt", timeout=300).text.split():
        if word.endswith(":"):
            part = word[:-1]
        else:
            split[word.removesuffix(".nii.gz")] = part
    assert len(split) == 1005, "the split changed"
    wanted = {"test": ("test_public", "test_private"), "train": ("trainset",)}[sys.argv[3]]
    for case in sorted(set(c for c, p in split.items() if p in wanted) - held()):
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((HERE / "dataset.json").read_text())
for case in sys.argv[2:] or info["cases"] + info["development"]:
    assert case not in held(), f"{case} is in another dataset of the corpus"
    folder = Path(sys.argv[1]) / case
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in (("image", f"volumes/{source(case)}/{case}.nii.gz"), ("raw_labels", f"labels/{source(case)}/{case}_seg.nii.gz")):
        reply = session.get(COPY + "raw_data/" + path, timeout=600)
        reply.raise_for_status()
        (folder / f"{name}.nii.gz").write_bytes(reply.content)
    ct, mask = sitk.ReadImage(str(folder / "image.nii.gz")), sitk.ReadImage(str(folder / "raw_labels.nii.gz"))
    assert ct.GetSize() == mask.GetSize() and np.allclose(ct.GetOrigin(), mask.GetOrigin(), atol=1e-2) and \
        np.allclose(ct.GetSpacing(), mask.GetSpacing(), atol=1e-2) and np.allclose(ct.GetDirection(), mask.GetDirection(), atol=1e-3), case
    values, dropped = sitk.GetArrayFromImage(mask).astype(np.uint8), []
    for value in np.unique(values)[1:]:
        pieces, n = ndimage.label(values == value, np.ones((3, 3, 3)))
        for piece, where in enumerate(ndimage.find_objects(pieces), 1):
            inside = pieces[where] == piece
            if inside.sum() < SMALL and where[0].start > 0 and where[0].stop < values.shape[0]:
                values[where][inside] = 0
                dropped.append(f"{value}:{inside.sum()}")
    labels = sitk.GetImageFromArray(values)
    labels.CopyInformation(ct)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    (folder / "raw_labels.nii.gz").unlink()
    values = np.unique(sitk.GetArrayViewFromImage(labels))
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), sitk.GetPixelIDValueAsString(ct.GetPixelID()), values.tolist(),
          "dropped", " ".join(dropped) or "none", flush=True)
