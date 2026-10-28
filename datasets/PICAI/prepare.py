"""PI-CAI Public Training and Development Dataset (Zenodo record 6624726, version 2.0, CC BY-NC 4.0), with the
lesion delineations of DIAGNijmegen/picai_labels (CC BY-NC 4.0): one folder a case, for its clinically significant
prostate cancer lesions drawn by people.

    git clone https://github.com/DIAGNijmegen/picai_labels && git -C picai_labels checkout ce4a4723d7c46d882a6cbaacb40ed6c4be86282f
    python prepare.py LABELS --list                      the pool, below
    python prepare.py LABELS OUT CASE ... [--images DIR]

LABELS is that clone. The images are read from the record's five archives (picai_public_images_fold0.zip to
fold4.zip, 5.2 to 5.6 GB each) by HTTP ranges, only the members asked for, without an account; --images names a folder
holding local copies of them instead. A case is a study as PI-CAI names it, <patient_id>_<study_id> (10354_1000360).
Needs requests (for the archives), numpy and SimpleITK.

The pool: the studies whose label map holds a lesion drawn by a person, that is the 220 positive maps of
csPCa_lesion_delineations/human_expert/resampled/ (the delineations of PI-CAI's trained investigators and resident
under expert radiologists, resampled by the provider onto the axial T2) and the 205 of human_expert/Pooch25/ (drawn by
hand for Pooch et al. 2025 on the studies that had only an AI label). The AI-derived maps (csPCa_lesion_delineations/
AI/Bosma22a, anatomical_delineations/) are never read: the repository's folders tell the human labels from the AI
ones. Studies without a lesion (1,075, their map empty) are not cases. Left out: every study of the 327 patients the
repository's additional_resources/ProstateX-mapping.json names (328 studies, 111 of them in the pool), the PROSTATEx
patients the corpus's PROSTATEx_Seg draws from; no patient left has two studies in the pool (the earliest would be
kept). Left out too, BROKEN: a study whose lesion map is not on its T2's grid (found among the cases drawn).

OUT/<case>/image.nii holds the axial T2 (t2w), the ADC map (adc) and the high b-value diffusion image (hbv) as one
image of three components a voxel, in that order, as 32-bit floats on the T2's grid: the ADC and the high b-value
image, which come on their own (diffusion) grid, are resampled onto the T2 in the scanner's coordinates, with no
transform, by B-spline interpolation, 0 outside, as PI-CAI's own preprocessing (picai_prep, Sample.resample_to_first_scan,
commit 9544f73) does. OUT/<case>/labels.nii.gz is the lesion map, 1 in every lesion whatever its ISUP grade (the expert
maps give 2 to 5, Pooch25's 1), under the T2's header after the script checks it lies on that grid. image.nii is
written uncompressed: fidopt build compresses it the same way every time.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

RECORD = "https://zenodo.org/api/records/6624726/files"
ARCHIVES = [f"picai_public_images_fold{k}.zip" for k in range(5)]
SEQUENCES = ("t2w", "adc", "hbv")  # the channels t2, adc, dwi, in this order
BROKEN = {"10845_1000861": "its lesion map is not on its T2's grid", "11154_1001177": "its lesion map is not on its T2's grid"}  # found among the cases drawn (2026-10-19)


def lesion_maps(labels: Path) -> dict[str, Path]:
    """The pool: each study's human lesion map, if it holds a lesion and its patient is not a PROSTATEx patient."""
    prostatex = {study.split("_")[0] for study in json.loads((labels / "additional_resources/ProstateX-mapping.json").read_text()).values()}
    found = {}
    for folder in ("csPCa_lesion_delineations/human_expert/resampled", "csPCa_lesion_delineations/human_expert/Pooch25"):
        for path in sorted((labels / folder).glob("*.nii.gz")):
            case = path.name[:-len(".nii.gz")]
            if case.split("_")[0] not in prostatex and sitk.GetArrayFromImage(sitk.ReadImage(str(path))).any():
                assert case not in found, f"{case}: two human maps"
                found[case] = path
    first = {}
    for case in sorted(found, key=lambda c: int(c.split("_")[1])):
        first.setdefault(case.split("_")[0], case)
    return {case: found[case] for case in first.values() if case not in BROKEN}


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-3) and np.allclose(
        a.GetOrigin(), b.GetOrigin(), atol=1e-2) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


def main() -> None:
    parser = argparse.ArgumentParser(description="One folder a case of PI-CAI's human-labelled lesions (see the docstring).")
    parser.add_argument("labels", type=Path)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--list", action="store_true", help="print the pool")
    parser.add_argument("--images", type=Path, help="a folder holding the record's five archives (default: Zenodo)")
    a = parser.parse_args()
    maps = lesion_maps(a.labels)
    if a.list:
        print(*maps, sep="\n")
        return
    if not a.out or not a.cases or set(a.cases) - set(maps):
        raise SystemExit(f"OUT and cases of the pool are needed (--list gives them): {sorted(set(a.cases) - set(maps))}")
    archives = [open_zip(a.images / name if a.images else f"{RECORD}/{name}/content") for name in ARCHIVES]
    where = {name: z for z in archives for name in z.namelist()}
    with tempfile.TemporaryDirectory() as work:
        for case in a.cases:
            files = []
            for sequence in SEQUENCES:
                member = f"{case.split('_')[0]}/{case}_{sequence}.mha"
                files.append(where[member].extract(member, work))
            t2, *diffusion = [sitk.Cast(sitk.ReadImage(f), sitk.sitkFloat32) for f in files]
            channels = [t2] + [sitk.Resample(d, t2, sitk.Transform(), sitk.sitkBSpline, 0.0, sitk.sitkFloat32) for d in diffusion]
            image = sitk.Compose(channels)
            image.CopyInformation(t2)
            labels = sitk.ReadImage(str(maps[case]))
            assert same_grid(labels, t2), f"{case}: the lesion map is not on the T2's grid"
            labels = sitk.Cast(sitk.GetImageFromArray((sitk.GetArrayViewFromImage(labels) > 0).astype(np.uint8)), sitk.sitkUInt8)
            labels.CopyInformation(t2)
            (a.out / case).mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(image, str(a.out / case / "image.nii"))
            sitk.WriteImage(labels, str(a.out / case / "labels.nii.gz"), True)
            print(case, maps[case].parent.name, flush=True)


if __name__ == "__main__":
    main()
