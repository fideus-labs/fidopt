"""PSMA-PET-CT-Lesions, follow-up: one folder a patient, his first two studies, from TCIA (doi.org/10.7937/r7ep-3x37).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the organs on both CTs, and the lesions linked

RAW receives the series from the NBIA API, which needs no account (the collection's version 2, CC BY 4.0), one folder a
series, as ../AutoPSMA/prepare.py fetches and reads them: the two CTs and the lesions. The first study is the fixed
side, the second the moving one. The pool is the 77 patients the descriptor's strata list by the first study's scanner,
those outside AutoPSMA whose first two studies both hold at least ten lesions, less three whose lesions the rule below
could not link: counting and linking the lesions reads the SEGs, so the list is the descriptor's rather than redrawn
from the API. In each patient folder of OUT:

- fixed_CT.nii.gz, moving_CT.nii.gz: each study's CT in Hounsfield units, the GE scanner's -3024 around the
  reconstructed circle set to air (-1024), as in AutoPSMA.
- fixed_lesions_PET.nii.gz, moving_lesions_PET.nii.gz: each study's SEG, 1 inside, on its PET's grid.

The second step runs TotalSegmentator (task total) on each CT through ../segment.py, its KonfAI app
(fixed_labels.nii.gz, moving_labels.nii.gz; the test cases' recorded ones in overlapping parts along the body, as
../LongitudinalCT/prepare.py says), then links the lesions, which the SEGs do not identify. A lesion is a 26-connected
component of a SEG. Its structure is the TotalSegmentator label holding the largest share of its PET voxels, if that
share is a quarter or more (a vertebra, a rib, a hip bone, the sternum...), none otherwise; its position is its offset
from the centre of that structure on the same study's CT. Two lesions, one a study, are linked when they share a
structure whose volume differs by no more than 10% between the two CTs (more means one field of view or defaced box cuts
it, or the network read it otherwise: its centre is no common reference), their offsets are mutual nearest neighbours
within 10 mm, and no other lesion of that structure, on either study, comes within twice their distance. A bone does not
deform: a lesion that stays in place keeps its offset in it. The link compares no image and uses no registration.
Lesions in no structure (lymph nodes), lesions a neighbour of the same bone makes ambiguous, and lesions that appeared,
disappeared, merged or split stay unlinked. Written for the linked lesions, in the same order on both sides:

- fixed_landmarks.csv, moving_landmarks.csv: the centre of each linked lesion, the mean of its PET voxels' centres,
  in mm (LPS); not written when nothing links.
- fixed_lesion.nii.gz, moving_lesion.nii.gz: the linked lesions on their own CT's grid (nearest neighbour through
  the scanner's frame), lesion k holding label k on both sides; the unlinked ones are left out.

Needs pydicom, SimpleITK and numpy, and konfai-apps for the second step.
"""
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series  # noqa: E402

HERE = Path(__file__).resolve().parent


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(raw: Path, out: Path, patients: list[str]) -> None:
    auto = sibling("AutoPSMA")
    with urllib.request.urlopen(f"{auto.API}getSeries?Collection=PSMA-PET-CT-Lesions&format=json", timeout=600) as response:
        listing = json.load(response)
    studies = {}
    for item in listing:
        studies.setdefault(item["PatientID"], {}).setdefault(item["StudyDate"][:10], {})[item["Modality"]] = item["SeriesInstanceUID"]
    for patient in patients:
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        dates = sorted(studies[patient])[:2]
        for side, date in zip(("fixed", "moving"), dates):
            uids = studies[patient][date]
            ct = auto.read(tcia_series(raw, uids["CT"]), uids["CT"])
            sitk.WriteImage(sitk.Mask(ct, ct != auto.PADDING, -1024), str(folder / f"{side}_CT.nii.gz"), True)
            pet = auto.read(tcia_series(raw, uids["PT"]), uids["PT"])
            mask = auto.lesions(tcia_series(raw, uids["SEG"]), pet, uids["PT"])
            sitk.WriteImage(mask, str(folder / f"{side}_lesions_PET.nii.gz"), True)
        print(patient, *dates, flush=True)


SHARE, WHOLE, NEAR, ALONE = 0.25, 0.1, 10.0, 2.0  # the linking rule's four numbers, in the docstring's order


def lesions(folder: Path, side: str):
    """A study's lesions on its PET grid: the components, the structure of each (0 for none), its centre in mm, and
    the centre and volume of every TotalSegmentator structure on the CT."""
    mask = sitk.ReadImage(str(folder / f"{side}_lesions_PET.nii.gz"))
    components = sitk.ConnectedComponent(mask, True)  # 26-connected
    labels = sitk.ReadImage(str(folder / f"{side}_labels.nii.gz"))
    under = sitk.GetArrayFromImage(sitk.Resample(labels, mask, sitk.Transform(), sitk.sitkNearestNeighbor, 0)).astype(np.int64)
    array = sitk.GetArrayFromImage(components)
    n = int(array.max())
    votes = np.bincount(array.ravel() * 256 + under.ravel(), minlength=(n + 1) * 256).reshape(n + 1, 256)[1:]  # 117 labels
    structure = votes[:, 1:].argmax(1) + 1
    structure[votes[np.arange(n), structure] < SHARE * votes.sum(1)] = 0
    shapes, organs = sitk.LabelShapeStatisticsImageFilter(), sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(components), organs.Execute(labels)
    centres = np.array([shapes.GetCentroid(k) for k in range(1, n + 1)]).reshape(-1, 3)
    return components, array, structure, centres, {k: (np.array(organs.GetCentroid(k)), organs.GetPhysicalSize(k)) for k in organs.GetLabels()}


def link(out: Path, patient: str) -> None:
    folder = out / patient
    found = {side: lesions(folder, side) for side in ("fixed", "moving")}
    (*_, sf, xf, of), (*_, sm, xm, om) = found.values()
    pairs = []
    for s in sorted(set(sf[sf > 0]) & set(sm[sm > 0]) & of.keys() & om.keys()):
        if abs(of[s][1] - om[s][1]) > WHOLE * max(of[s][1], om[s][1]):
            continue  # cut by a field of view or a defaced box, or segmented otherwise: its centre is no reference
        i, j = np.flatnonzero(sf == s), np.flatnonzero(sm == s)
        d = np.linalg.norm((xf[i] - of[s][0])[:, None] - (xm[j] - om[s][0])[None], axis=2)
        for a, b in enumerate(d.argmin(1)):
            rivals = np.concatenate([np.delete(d[a], b), np.delete(d[:, b], a)])
            if d[:, b].argmin() == a and d[a, b] <= NEAR and not (rivals < ALONE * d[a, b]).any():
                pairs.append((i[a], j[b]))
    for side, index in zip(found, np.array(pairs, int).reshape(-1, 2).T):
        components, array, _, centres, _ = found[side]
        if len(index):  # no link, no landmark file: the case keeps its labels
            np.savetxt(folder / f"{side}_landmarks.csv", centres[index], fmt="%.17g", delimiter=",")
        relabel = np.zeros(array.max() + 1, np.uint8)
        relabel[index + 1] = np.arange(1, len(index) + 1)
        image = sitk.GetImageFromArray(relabel[array])
        image.CopyInformation(components)
        ct = sitk.ReadImage(str(folder / f"{side}_CT.nii.gz"))
        sitk.WriteImage(sitk.Resample(image, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8), str(folder / f"{side}_lesion.nii.gz"), True)
    print(patient, len(xf), "and", len(xm), "lesions,", len(pairs), "linked", flush=True)


if __name__ == "__main__":
    info = json.loads((HERE / "dataset.json").read_text())
    if sys.argv[1] == "--labels":
        from segment import labels
        out, patients = labels(HERE, "total", {"fixed": "fixed_CT.nii.gz", "moving": "moving_CT.nii.gz"})
        for patient in patients:
            link(out, patient)
    elif sys.argv[1] == "--pool":
        for patient in set().union(*info["draw"]["strata"].values()):
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
