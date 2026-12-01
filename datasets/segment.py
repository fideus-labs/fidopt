"""Labels made by TotalSegmentator's KonfAI app on both images of each case, for a dataset whose own truth is missing,
on one image only or copied from one image to the other. They are the task's multilabel map on each image's own grid;
a descriptor that uses them grades them "automatic".

The app is VBoussot/TotalSegmentator-KonfAI on Hugging Face at the revision pinned below (APP, REVISION), its task total
on a CT or a CBCT, total_mr on an MR, run by konfai-apps: the one beside this Python, else the one on the PATH, on the
GPUs CUDA_VISIBLE_DEVICES leaves visible, else on the CPU. It fetches its weights on first use, no account. The test
cases' recorded labels were made earlier by TotalSegmentator 2.18.0 itself (its Python API, tasks total and total_mr),
those of the SynthRAD sets synthrad.py labels by this app already, and stay as recorded; development and training
cases get the app's. A dataset's

    python prepare.py --labels OUT [CASE ...]

runs labels() on the cases named, already prepared in OUT (by default the descriptor's test and development cases),
then its own post-processing, as its docstring says: fixed_labels.nii.gz and moving_labels.nii.gz are written next to
the images, a map already there kept.

A pair of an MR and a CT takes one task a side, written fixed,moving (total_mr,total): both maps are then reduced to
the structures the two tasks name, in total_mr's ids, as MultimodalHC_MRCT reduces its provider's maps (the CT's lung
lobes make the two lungs, its S1 joins its sacrum; the MR's vertebral bodies and discs, which the CT's task names
otherwise, are left out). The two tasks' class maps are TotalSegmentator 2.18.0's (class_map in its map_to_binary.py),
copied into totalsegmentator_classes.json.

LUNA25 (tasks total and lung_vessels) and ToothCBCT (task teeth) run the app at CHAINED_REVISION: its lung_vessels and
teeth crop the image to the box of another task's map, which KonfAI does from its release after 1.8.8.

The brain MRs of AFIDs, MSLesSeg and UCSDBrainMets are labelled by the app SynthSeg of fideus-labs/fidopt-segmentation
(SYNTHSEG, SYNTHSEG_REVISION): FreeSurfer 7.4.1's mri_synthseg --robust --parc, whose --crop is given as konfai-apps
--set (settings): crop, a parameter of the app, before the rescale, and pad, a key of its model, which --set reaches
too, after. That app is published with the next release: its revision is pinned then, and segment() refuses to run it
until it is. MSLesSeg and UCSDBrainMets crop the MR to its brain first and clear their lesions (synthseg_labels).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

APP = "VBoussot/TotalSegmentator-KonfAI"
REVISION = "07185697d953d13a46a57bd9d14d5b9b7b0b6809"
CHAINED_REVISION = "a1db182dc305ef0e5a47b86a93ee035a17b1799b"
SYNTHSEG = "fideus-labs/fidopt-segmentation"
SYNTHSEG_REVISION = None  # not on the Hub yet: pinned once the app is published, with the next release
CLASSES = json.loads(Path(__file__).with_name("totalsegmentator_classes.json").read_text())  # task: {id: name}
# the CT structures (task total) that make one MR structure (task total_mr); any other MR structure is the CT's of its name
PARTS = {"lung_left": ["lung_upper_lobe_left", "lung_lower_lobe_left"],
         "lung_right": ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
         "sacrum": ["sacrum", "vertebrae_S1"], "vertebrae": [], "intervertebral_discs": []}


def lookups(tasks: dict) -> dict:
    """Each side's id map onto total_mr's ids for the structures both tasks name, or none when both sides share a task."""
    if len(set(tasks.values())) == 1:
        return {}
    ids = {task: {name: int(i) for i, name in CLASSES[task].items()} for task in ("total", "total_mr")}
    out = {side: np.zeros(256, np.uint16) for side in tasks}
    for name, i in ids["total_mr"].items():
        parts = PARTS.get(name, [name])
        if parts and all(p in ids["total"] for p in parts):
            for side, task in tasks.items():
                out[side][[ids["total"][p] for p in parts] if task == "total" else [i]] = i
    return out


def konfai_apps() -> list[str]:
    """konfai-apps beside this Python, run by it (its first line may name the Python of an environment since moved),
    else the one on the PATH."""
    beside = Path(sys.executable).with_name("konfai-apps")
    if beside.exists():
        return [sys.executable, str(beside)]
    if found := shutil.which("konfai-apps"):
        return [found]
    raise SystemExit("konfai-apps is neither beside this Python nor on the PATH: pip install konfai-apps")


def gpus() -> list[str]:
    """The GPUs konfai-apps runs on: those CUDA_VISIBLE_DEVICES names, else the first one torch sees, else none (the
    CPU)."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return [d.strip() for d in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if d.strip()]
    import torch
    return ["0"] if torch.cuda.is_available() else []


def segment(image: Path, task: str, app: str = APP, revision: str | None = REVISION, pixel: int = sitk.sitkUInt16,
            settings: tuple[str, ...] = ()) -> sitk.Image:
    """The app's output for an image file, at the revision given whatever the Hub holds since, on the image's grid, in
    the pixel type given (a label map in 16 bits by default); ``settings`` are the app's parameters, NAME=VALUE as
    konfai-apps --set takes them. An app with no revision pinned yet (None) is refused."""
    if revision is None:
        raise SystemExit(f"{app}:{task} is not on the Hub yet: it is published with the next release")
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([*konfai_apps(), "infer", f"{app}@{revision}:{task}", "-i", str(image), "-o", f"{work}/app",
                        "--tmp-dir", f"{work}/tmp", "-q", *(["--gpu", *devices] if (devices := gpus()) else []),
                        *(arg for setting in settings for arg in ("--set", setting))], check=True)
        found = sorted(Path(work, "app").rglob("*.mha"))
        if len(found) != 1:
            raise SystemExit(f"{image}: the app wrote {len(found)} images")
        labels = sitk.Cast(sitk.ReadImage(str(found[0])), pixel)
    reference = sitk.ReadImage(str(image))
    if labels.GetSize() == reference.GetSize():  # the same grid, its header written with fewer digits
        labels.CopyInformation(reference)
    else:
        labels = sitk.Resample(labels, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    return labels


def main(task: str, prepared: Path, files: dict, cases: list[str], app: str = APP, revision: str = REVISION,
         settings: tuple[str, ...] = ()) -> None:
    """``<side>_labels.nii.gz`` next to the image ``files[side]`` of each case folder of ``prepared``; ``task`` is one
    task, or one a side (fixed,moving)."""
    tasks = dict(zip(files, task.split(",") * 2 if "," not in task else task.split(",")))
    lookup = lookups(tasks)
    for case in cases:
        for side, name in files.items():
            out = prepared / case / f"{side}_labels.nii.gz"
            if out.exists():
                continue
            labels = segment(prepared / case / name, tasks[side], app, revision, settings=settings)
            if lookup:
                reduced = sitk.GetImageFromArray(lookup[side][sitk.GetArrayViewFromImage(labels)])
                reduced.CopyInformation(labels)
                labels = reduced
            sitk.WriteImage(labels, str(out), True)
            print(case, side, len(np.unique(sitk.GetArrayViewFromImage(labels))) - 1, "labels", flush=True)


def labels(dataset: Path, task: str, files: dict, app: str = APP, revision: str = REVISION,
           settings: tuple[str, ...] = ()) -> tuple[Path, list[str]]:
    """``prepare.py --labels OUT [CASE ...]`` of the dataset in that folder: main() on the cases named, by default its
    descriptor's test and development cases. Returns OUT and the cases, for the dataset's own post-processing."""
    info = json.loads((dataset / "dataset.json").read_text())
    out, cases = Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"]
    main(task, out, files, cases, app, revision, settings)
    return out, cases


def synthseg_labels(dataset: Path, image: str, lesions: str, brain: str | None = None, margin: float = 0.0,
                    settings: tuple[str, ...] = ()) -> None:
    """``prepare.py --labels OUT [CASE ...]`` of the brain MR dataset in that folder: SynthSeg (SYNTHSEG) on
    <side>_<image> cut to its brain (nonzero in <side>_<brain>, else in the image) and ``margin`` mm, back on the image's
    grid by nearest neighbour, 0 where <side>_<lesions> marks anything: <side>_labels.nii.gz, one already there kept."""
    info = json.loads((dataset / "dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        folder = Path(sys.argv[2]) / name
        for side in ("fixed", "moving"):
            if (target := folder / f"{side}_labels.nii.gz").exists():
                continue
            scan = sitk.ReadImage(str(folder / f"{side}_{image}"))
            shape = sitk.LabelShapeStatisticsImageFilter()
            shape.Execute(sitk.ReadImage(str(folder / f"{side}_{brain}")) if brain else sitk.Cast(scan > 0, sitk.sitkUInt8))
            box = shape.GetBoundingBox(1)  # its first voxel, then its sizes
            around = [int(np.ceil(margin / s)) for s in scan.GetSpacing()]
            start = [max(0, b - m) for b, m in zip(box[:3], around)]
            end = [min(n, b + w + m) for b, w, m, n in zip(box[:3], box[3:], around, scan.GetSize())]
            with tempfile.TemporaryDirectory() as work:
                crop = sitk.RegionOfInterest(scan, [e - s for e, s in zip(end, start)], start)
                sitk.WriteImage(crop, f"{work}/brain.nii.gz")
                labels = segment(Path(work, "brain.nii.gz"), "SynthSeg", SYNTHSEG, SYNTHSEG_REVISION, settings=settings)
            labels = sitk.Resample(labels, scan, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
            marked = sitk.ReadImage(str(folder / f"{side}_{lesions}"))
            marked.CopyInformation(scan)
            labels = sitk.Mask(labels, marked == 0)
            sitk.WriteImage(labels, str(target), True)
            print(name, side, len(set(sitk.GetArrayViewFromImage(labels).ravel().tolist())) - 1, "labels", flush=True)
