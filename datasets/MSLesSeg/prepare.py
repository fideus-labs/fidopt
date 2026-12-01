"""MSLesSeg: one folder a patient, from figshare (doi.org/10.6084/m9.figshare.27919209, version 1, no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the brain structures, by ../segment.py

Three archives of the record are read by HTTP ranges, their sizes pinned (ARCHIVES): MSLesSeg Dataset.zip (the
provider's processed visits and their lesion masks), MSLesSeg_RAW.zip (the visits as acquired) and mat_files.zip (the
FLIRT matrix from each raw series to MNI152). Only the FLAIR of the first two visits is read, each file extracted once
into RAW where the archives would unpack side by side (zipfile checks its CRC). A patient's pair is its first visit
(fixed) and its second (moving); the pool is the 25 training patients with two annotated visits or more, the test
patients having one visit. Needs SimpleITK, nibabel, numpy and requests.

The raw FLAIR of each visit, which the provider releases skull-stripped, is copied as it is, on its own grid. The
provider registered every series to MNI152 (FLIRT, 12 degrees of freedom), skull-stripped it (BET) and drew the
lesions on that registered FLAIR; the matrices are given to remap the segmentations onto the original images. The
lesion mask (<side>_lesions, the other label set "lesion") and the provider's brain (<side>_brain, the nonzero voxels
of its registered FLAIR, by which --labels crops the image) are brought onto the raw FLAIR's grid through that matrix,
by nearest neighbour.

The brain structures that complete the labels (fixed_labels, moving_labels) are SynthSeg's segmentation of each FLAIR:
FreeSurfer 7.4.1's mri_synthseg --robust --parc --crop 160 192 160, as the KonfAI app SynthSeg of
fideus-labs/fidopt-segmentation runs it (../segment.py, crop and pad [160,192,160]), its subcortical structures and the
Desikan-Killiany cortical regions at 1 mm, put back on the FLAIR's grid by nearest neighbour. The FLAIR is first cropped
to the provider's brain and 10 mm around it, and SynthSeg reads at most 160 x 192 x 160 mm at the crop's centre, which
holds the brain on every visit built. Where the lesion mask of that visit marks a lesion, the labels are set to 0: the
lesions change between the two visits, and they are scored on their own.

The raw archive also holds three visits the dataset leaves out, with no mask and no row in its clinical table: the first
of P7 and of P17 and the third of P19, so that its visit names run one ahead of the dataset's from there (the dataset's
T1 and T2 of P7 are the raw T2 and T3). A raw FLAIR is taken only where, brought into MNI152 through its matrix, it
matches the dataset's registered FLAIR (a correlation over the brain above 0.95; 0.99 to 1.00 on the visits built, 0.91
at most for a wrong visit).
"""
import json
import re
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

#: figshare file: size, of MSLesSeg Dataset.zip, MSLesSeg_RAW.zip and mat_files.zip
ARCHIVES = {52771814: 1473284755, 53623946: 1295472528, 54605591: 148946}
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
RAW_VISIT = {("P7", "T1"): "T2", ("P7", "T2"): "T3"}


def fsl(image) -> np.ndarray:
    """FSL's coordinates of a voxel: the index times the spacing, x reversed when the storage is neurological."""
    scale = np.diag([*image.header.get_zooms()[:3], 1.0])
    if np.linalg.det(image.affine[:3, :3]) > 0:
        scale = scale @ np.array([[-1, 0, 0, image.shape[0] - 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    return scale


def raw_to_mni(raw: Path, mni: Path, matrix: Path) -> sitk.Transform:
    """The FLIRT matrix as the map from a point of the raw image to its point in MNI152, both in the LPS world."""
    a, b = nib.load(raw), nib.load(mni)
    corner = np.array([*a.shape[:3], 1]) - [1, 1, 1, 0]
    assert np.allclose((LPS @ a.affine @ corner)[:3], sitk.ReadImage(str(raw)).TransformIndexToPhysicalPoint(corner[:3].tolist()), atol=1e-3)
    world = LPS @ b.affine @ np.linalg.inv(fsl(b)) @ np.loadtxt(matrix) @ fsl(a) @ np.linalg.inv(a.affine) @ LPS
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(world[:3, :3].ravel().tolist())
    transform.SetTranslation(world[:3, 3].tolist())
    return transform


if sys.argv[1] == "--labels":
    from segment import synthseg_labels
    synthseg_labels(Path(__file__).parent, "FLAIR.nii.gz", "lesions.nii.gz", brain="brain.nii.gz", margin=10,
                    settings=("crop=[160,192,160]", "pad=[160,192,160]"))
    sys.exit()
members = {}  # member: its archive
for file, size in ARCHIVES.items():
    archive = open_zip(f"https://ndownloader.figshare.com/files/{file}", expires=5)  # figshare's signed links last 10 s
    if archive.fp.raw.size != size:
        raise SystemExit(f"figshare file {file} is not the archive pinned")
    members.update(dict.fromkeys(archive.namelist(), archive))
pool = sorted({m.split("/")[2] for m in members if re.fullmatch(r"MSLesSeg Dataset/train/P\d+/T2/", m)})
if sys.argv[1] == "--pool":
    for patient in pool:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

source, out = Path(sys.argv[1]), Path(sys.argv[2])
train = source / "MSLesSeg Dataset" / "train"


def extract(path: Path) -> Path:
    """RAW/<member>, read from its archive once (zipfile checks its CRC)."""
    if not path.exists():
        member, part = path.relative_to(source).as_posix(), path.with_name(path.name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        with members[member].open(member) as data, open(part, "wb") as target:
            shutil.copyfileobj(data, target, 1 << 24)
        part.replace(path)
    return path


info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    if patient not in pool:
        raise SystemExit(f"{patient}: not a training patient with two visits (--pool)")
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, visit in (("fixed", "T1"), ("moving", "T2")):
        acquired = RAW_VISIT.get((patient, visit), visit)
        raw = extract(source / patient / acquired / f"{patient}_{acquired}_FLAIR.nii.gz")
        registered = extract(train / patient / visit / f"{patient}_{visit}_FLAIR.nii.gz")
        matrix = extract(source / "mat_files" / patient / acquired / "flair_matrix.mat")
        grid, transform = sitk.ReadImage(str(raw)), raw_to_mni(raw, registered, matrix)
        reference = sitk.ReadImage(str(registered), sitk.sitkFloat32)
        moved, brain = (sitk.GetArrayFromImage(i) for i in (sitk.Resample(sitk.Cast(grid, sitk.sitkFloat32), reference, transform.GetInverse()), reference))
        assert np.corrcoef(moved[brain > 0], brain[brain > 0])[0, 1] > 0.95, f"{patient} {visit}: {raw.name} is not the visit of the dataset"
        shutil.copyfile(raw, folder / f"{side}_FLAIR.nii.gz")
        lesions = extract(train / patient / visit / f"{patient}_{visit}_MASK.nii.gz")
        for name, mni in (("lesions", lesions), ("brain", registered)):
            mask = sitk.Cast(sitk.ReadImage(str(mni)) > 0, sitk.sitkUInt8)
            sitk.WriteImage(sitk.Resample(mask, grid, transform, sitk.sitkNearestNeighbor, 0), str(folder / f"{side}_{name}.nii.gz"), True)
    print(patient, flush=True)
