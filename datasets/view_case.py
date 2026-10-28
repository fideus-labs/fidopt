"""Open a built case of the corpus in 3D Slicer: every image, mask and label map of the case written as NIfTI, the label
maps loaded as segmentations, the landmarks as point lists (fixed in red, moving in blue).

    python datasets/view_case.py DATASET [CASE] [--dev]          the first test case when no case is named
    python datasets/view_case.py DATASET --list [--dev]          the dataset's case names

FIDOPT_DATA (FIDOPT_DEV with --dev) holds the built corpus. A large image is written at its finest level of at most
64 million voxels. The NIfTI copies go to $FIDOPT_INSPECT (default /var/tmp/fidopt-inspect/<dataset>/<case>/) and
Slicer is started with SLICER (default `slicer` on the PATH); with --no-slicer the folder is only written.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fidopt import corpus, large, store  # noqa: E402

VOXELS = 64e6
SLICER_SCRIPT = r'''
import sys, csv, slicer
from pathlib import Path
folder = Path(sys.argv[-1])
for path in sorted(folder.glob("*.nii.gz")):
    name = path.name[:-7]
    if "labels" in name or name in ("ignore",):
        node = slicer.util.loadSegmentation(str(path))
    else:
        node = slicer.util.loadVolume(str(path), {"labelmap": name.endswith("mask")})
    node.SetName(name)
for path in sorted(folder.glob("*_landmarks.csv")):
    points = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", path.stem)
    points.GetDisplayNode().SetSelectedColor((0.9, 0.1, 0.1) if path.stem.startswith("fixed") else (0.1, 0.3, 0.9))
    points.GetDisplayNode().SetPointLabelsVisibility(False)
    with open(path) as f:
        for row in csv.reader(f):
            if len(row) == 3:  # LPS millimetres as the corpus stores them, RAS in Slicer
                points.AddControlPoint(-float(row[0]), -float(row[1]), float(row[2]))
volumes = [n for n in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode") if not n.IsA("vtkMRMLLabelMapVolumeNode")]
if volumes:
    slicer.util.setSliceViewerLayers(background=volumes[0], foreground=volumes[1] if len(volumes) > 1 else None, foregroundOpacity=0.5)
'''


def write(path: Path, out: Path) -> None:
    """One file of the case as NIfTI (a store at a level that fits), or copied as it is (landmarks)."""
    name = path.name.replace(store.SUFFIX, ".nii.gz")
    if str(path).endswith(store.SUFFIX):
        image = large.read(path, large.level(path, VOXELS))
        sitk.WriteImage(image, str(out / name), True)
    else:
        shutil.copy(path, out / name)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dev, listing, no_slicer = "--dev" in sys.argv, "--list" in sys.argv, "--no-slicer" in sys.argv
    if dev:
        os.environ["FIDOPT_DATA"] = os.environ.get("FIDOPT_DEV", os.environ.get("FIDOPT_DATA", ""))
    dataset = args[0]
    info = corpus.descriptor(dataset)
    names = info.get("development", []) if dev else info["cases"]
    if listing:
        print("\n".join(names))
        return
    case = corpus.cases(dataset, [args[1]] if len(args) > 1 else names[:1])[0]
    root = Path(os.environ.get("FIDOPT_INSPECT", "/var/tmp/fidopt-inspect"))
    first = Path(str(case.fixed if info.get("task", "registration") == "registration" else case.image))
    out = root / dataset / first.parent.name
    out.mkdir(parents=True, exist_ok=True)
    source = first.parent
    for path in sorted(source.iterdir()) + sorted((source / "truth").iterdir() if (source / "truth").is_dir() else []):
        if path.name.endswith((store.SUFFIX, ".nii.gz", ".mha", ".csv")):
            write(path, out)
    print(out)
    if not no_slicer:
        script = out / "load_in_slicer.py"
        script.write_text(SLICER_SCRIPT)
        subprocess.Popen([os.environ.get("SLICER", "slicer"), "--python-script", str(script), str(out)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)  # Slicer outlives this command


if __name__ == "__main__":
    main()
