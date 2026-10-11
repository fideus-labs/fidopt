"""MSLesSeg: one folder a patient, from figshare (doi.org/10.6084/m9.figshare.27919209).

    python prepare.py SOURCE OUT [P1 ...]

SOURCE holds three archives of the record extracted side by side: MSLesSeg Dataset.zip (the provider's processed
visits and their lesion masks), MSLesSeg_RAW.zip (the visits as acquired) and mat_files.zip (the FLIRT matrix from each
raw series to MNI152). Only the FLAIR of the first two visits is read. A patient's pair is its first visit (fixed) and
its second (moving): the 25 training patients with two annotated visits or more, or the ones named; the test patients
have one visit. Needs SimpleITK, nibabel and numpy.

The raw FLAIR of each visit, which the provider releases skull-stripped, is copied as it is, on its own grid. The
provider registered every series to MNI152 (FLIRT, 12 degrees of freedom), skull-stripped it (BET) and drew the
lesions on that registered FLAIR; the matrices are given to remap the segmentations onto the original images. The
lesion mask (<side>_lesions, the other label set "lesion") and the provider's brain (<side>_brain, the nonzero voxels
of its registered FLAIR, by which labels.py crops the image) are brought onto the raw FLAIR's grid through that matrix,
by nearest neighbour. The brain structures that complete the labels are made afterwards by labels.py.

The raw archive also holds three visits the dataset leaves out, with no mask and no row in its clinical table: the first
of P7 and of P17 and the third of P19, so that its visit names run one ahead of the dataset's from there (the dataset's
T1 and T2 of P7 are the raw T2 and T3). A raw FLAIR is taken only where, brought into MNI152 through its matrix, it
matches the dataset's registered FLAIR (a correlation over the brain above 0.95; 0.99 to 1.00 on the visits built, 0.91
at most for a wrong visit).
"""
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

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


source, out = Path(sys.argv[1]), Path(sys.argv[2])
train = source / "MSLesSeg Dataset" / "train"
for patient in sys.argv[3:] or sorted(p.name for p in train.iterdir() if (p / "T2").is_dir()):
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, visit in (("fixed", "T1"), ("moving", "T2")):
        acquired = RAW_VISIT.get((patient, visit), visit)
        raw, registered = source / patient / acquired / f"{patient}_{acquired}_FLAIR.nii.gz", train / patient / visit / f"{patient}_{visit}_FLAIR.nii.gz"
        grid, transform = sitk.ReadImage(str(raw)), raw_to_mni(raw, registered, source / "mat_files" / patient / acquired / "flair_matrix.mat")
        reference = sitk.ReadImage(str(registered), sitk.sitkFloat32)
        moved, brain = (sitk.GetArrayFromImage(i) for i in (sitk.Resample(sitk.Cast(grid, sitk.sitkFloat32), reference, transform.GetInverse()), reference))
        assert np.corrcoef(moved[brain > 0], brain[brain > 0])[0, 1] > 0.95, f"{patient} {visit}: {raw.name} is not the visit of the dataset"
        shutil.copyfile(raw, folder / f"{side}_FLAIR.nii.gz")
        for name, mni in (("lesions", train / patient / visit / f"{patient}_{visit}_MASK.nii.gz"), ("brain", registered)):
            mask = sitk.Cast(sitk.ReadImage(str(mni)) > 0, sitk.sitkUInt8)
            sitk.WriteImage(sitk.Resample(mask, grid, transform, sitk.sitkNearestNeighbor, 0), str(folder / f"{side}_{name}.nii.gz"), True)
    print(patient, flush=True)
