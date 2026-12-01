"""OpenKBP: one folder a pair of patients, from the OpenKBP challenge's repository (github.com/ababier/open-kbp, MIT).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The data is the repository's provided-data/ at commit ce625e6 (read from raw.githubusercontent.com, so the commit
pins every file): one folder a patient, train-pats/ (pt_1 to pt_200), validation-pats/ (pt_201 to pt_240) and
test-pats/ (pt_241 to pt_340), each a set of sparse CSV files on one 128 x 128 x 128 grid (data-description.pdf):
ct.csv, voxel_dimensions.csv and one mask a contoured organ at risk. A file lists the raveled index (numpy's C order)
and value of each nonzero voxel; a mask lists indices only. The files are read in memory, nothing to RAW.

A case pairs two patients of one split, each in one pair only: the patients are put in the order of
sha256("2026:OpenKBP:<patient>") and paired two by two, the first fixed. The test pairs are the whole test split, less
the patients HELD_OUT names; the development pairs are drawn among the training pairs (fidopt draw --development).
The validation split is not used. The pool is every pair, test and training.

In each case folder:

- fixed.nii.gz, moving.nii.gz: the CT in Hounsfield units, int16: the stored value clipped to 0..4095 as
  data-description.pdf advises, minus 1024 (air reads 0 in the files). The grid's axes are, in the files' order,
  anterior to posterior, right to left and head to feet (checked on the parotids, the spinal cord and the aortic
  arch); the image is written head up, its direction the identity (LPS), its spacing voxel_dimensions.csv's, the
  128^3 grid's centre at the origin, since the files keep no position. Only the slices from the lowest to the highest
  whose body covers at least BODY of the largest body slice are kept, and on each a piece of body under PIECE voxels
  apart from the slice's largest is set to air.
- fixed_labels.nii.gz, moving_labels.nii.gz: the organs the clinic contoured, as ORGANS numbers them, on the image's
  slices; an organ that was not contoured, or whose mask WRONG names, is absent. Where two masks meet, the later in
  ORGANS wins.

Needs SimpleITK, numpy and requests.
"""
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session  # noqa: E402

DATA = "https://raw.githubusercontent.com/ababier/open-kbp/ce625e62f3b04203f22bd9d1634f3e8fb0245e46/provided-data"
ORGANS = {"Brainstem": 1, "SpinalCord": 2, "RightParotid": 3, "LeftParotid": 4, "Esophagus": 5, "Larynx": 6, "Mandible": 7}
# patient: why it is not in a pair. OpenKBP's in-plane voxel is about four of the original pixels and its slice the
# original slice, so the patients whose voxel matches a PDDCA scan of the corpus are left out, as nothing else names a
# patient. The voxel sizes are not exact (OpenKBP stores one CT at 3.906 and 3.92 mm), so the rule is not enough alone:
# correlating the CTs in 3D matched 15 of these 34 to a PDDCA scan (0.77 to 0.84, pt_311 to 0522c0009 among them), the
# other 19 scoring 0.52 or less, and found pt_36 below.
HELD_OUT = {f"pt_{n}": "the pixel spacing and slice thickness of a PDDCA patient of the corpus" for n in (
    250, 258, 267, 273, 293, 311, 314, 315, 333, 337,  # test
    9, 10, 26, 29, 32, 40, 43, 53, 94, 104, 105, 113, 116, 129, 131, 135, 140, 146, 152, 153, 179, 181, 184, 190)}  # training
# two test pairs that cannot be scored, held out whole so that every other pair stays as it was
HELD_OUT |= {p: "no organ in common with its pair (pt_329 holds only a cord)" for p in ("pt_284", "pt_329")}
HELD_OUT |= {p: "pt_318's CT holds only the region about its targets: the start lands 204 mm off and puts its parotids, its only organs, "
                "outside the image" for p in ("pt_318", "pt_296")}
# a training patient the spacing rule let through: the same 3D correlation matches pt_36 to PDDCA's 0522c0248 (0.81), a CT
# OpenKBP also stores as pt_293, where every patient of the cases scores 0.56 or less; its pair goes with it, so that every
# other pair stays as it was
HELD_OUT |= {"pt_36": "PDDCA's 0522c0248 (3D correlation 0.81)", "pt_93": "the pair of pt_36, PDDCA's 0522c0248"}
# a slice is kept when its body, the CT above -500 HU, covers at least this share of the patient's largest body slice; the
# image and its labels are cut above the highest and below the lowest kept slice. Past them the provider's CT is blank but
# for a few voxels about the contoured organs (the cord, the brainstem), which would draw the truth's outline.
BODY = 0.1
# on a kept slice, a piece of body (CT above -500 HU, 8-connected in the slice) that is not the slice's largest and holds
# fewer voxels than this is set to air (-1024 HU): where the provider kept the CT on one side of the neck only, the cord or
# the brainstem stands apart as a blob shaped like its contour (90 voxels at most). The other pieces it takes are specks
# and couch remnants outside the body and, inside it, small islands in lung or sinus air (22,035 voxels over 93 patients).
PIECE = 100
# patient: the organs whose provider mask is wrong, left out as if not contoured. These two cords fan out from the cord
# to the back of the neck on most of their slices: 1,359 and 422 mL, where the cases' other cords measure 9 to 65.
WRONG = {"pt_283": {"SpinalCord"}, "pt_260": {"SpinalCord"}}
SPLITS = {"test": ("test-pats", range(241, 341)), "training": ("train-pats", range(1, 201))}
session = _session()


def pairs() -> dict[str, tuple[str, str, str, str]]:
    """Every case: name -> (pool, folder, the fixed patient, the moving patient)."""
    out = {}
    for pool, (folder, numbers) in SPLITS.items():
        patients = sorted((f"pt_{n}" for n in numbers if f"pt_{n}" not in HELD_OUT),
                          key=lambda p: hashlib.sha256(f"2026:OpenKBP:{p}".encode()).hexdigest())
        out.update({f"{a}_{b}": (pool, folder, a, b) for a, b in zip(patients[::2], patients[1::2])})
    return out


def csv(folder: str, patient: str, name: str) -> np.ndarray | None:
    """A file's rows (index, value), or None where the repository has no such file (an organ not contoured)."""
    reply = session.get(f"{DATA}/{folder}/{patient}/{name}.csv", timeout=300)
    if reply.status_code == 404:
        return None
    reply.raise_for_status()
    lines = reply.text.splitlines()
    assert lines[0] == ",data", (patient, name, lines[0])
    return np.array([[float(v or 0) for v in line.split(",")] for line in lines[1:]]).reshape(-1, 2)


def volume(rows: np.ndarray, value=None) -> np.ndarray:
    """The 128^3 array, head up and in z, y, x order: from the files' (anterior-posterior, right-left, head-feet)."""
    array = np.zeros(128 ** 3, np.float32)
    array[rows[:, 0].astype(int)] = rows[:, 1] if value is None else value
    return np.ascontiguousarray(array.reshape(128, 128, 128).transpose(2, 0, 1)[::-1])


def image(array: np.ndarray, spacing: np.ndarray, pixel, first: int) -> sitk.Image:
    """The slices from ``first`` up of the 128^3 grid, which keeps its centre at 0."""
    out = sitk.GetImageFromArray(array.astype(pixel))
    out.SetSpacing([float(spacing[0]), float(spacing[1]), float(spacing[2])])
    out.SetOrigin([-63.5 * float(spacing[0]), -63.5 * float(spacing[1]), (first - 63.5) * float(spacing[2])])
    return out


def patient(folder: str, name: str) -> tuple[sitk.Image, sitk.Image]:
    spacing = np.loadtxt(io.StringIO(session.get(f"{DATA}/{folder}/{name}/voxel_dimensions.csv", timeout=300).text))
    assert spacing.shape == (3,) and spacing[0] == spacing[1], (name, spacing)
    ct = np.clip(volume(csv(folder, name, "ct")), 0, 4095) - 1024
    labels = np.zeros(ct.shape, np.uint8)
    for organ, label in ORGANS.items():
        rows = None if organ in WRONG.get(name, ()) else csv(folder, name, organ)
        if rows is not None:
            labels[volume(rows, 1) > 0] = label
    area = (ct > -500).sum(axis=(1, 2))
    kept = np.flatnonzero(area >= BODY * area.max())
    first, last = kept[0], kept[-1] + 1  # from the image alone, never the labels
    ct, labels = ct[first:last], labels[first:last]
    for z in range(ct.shape[0]):  # the pieces apart from the slice's largest that would draw an organ's outline
        pieces = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray((ct[z] > -500).astype(np.uint8)), True))
        sizes = np.bincount(pieces.ravel())
        sizes[0] = 0
        small = (sizes < PIECE) & (np.arange(len(sizes)) != sizes.argmax())
        small[0] = False
        ct[z][small[pieces]] = -1024
    body = ct > -500
    assert 900 < np.median(ct[body]) + 1024 < 1100, (name, "not Hounsfield units plus 1024")
    return image(ct, spacing, np.int16, first), image(labels, spacing, np.uint8, first)


if __name__ == "__main__":
    cases = pairs()
    if sys.argv[1] == "--pool":
        for case in cases:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        sys.exit()
    out, names = Path(sys.argv[2]), sys.argv[3:]
    if not names:
        import json
        info = json.loads((Path(__file__).parent / "dataset.json").read_text())
        names = info["cases"] + info["development"]
    for case in names:
        _, folder, fixed, moving = cases[case]
        (out / case).mkdir(parents=True, exist_ok=True)
        for side, name in (("fixed", fixed), ("moving", moving)):
            ct, labels = patient(folder, name)
            sitk.WriteImage(ct, str(out / case / f"{side}.nii.gz"), True)
            sitk.WriteImage(labels, str(out / case / f"{side}_labels.nii.gz"), True)
        print(case, flush=True)
