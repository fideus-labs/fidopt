"""ISPY1-Tumor-SEG-Radiomics: one folder a patient, the first post-contrast phase of its pre-treatment breast DCE MR and
the manual outline of its primary tumour, from TCIA (doi.org/10.7937/TCIA.XC7A-QT20).

    python prepare.py RAW OUT [ISPY1_<id> ...]

RAW holds the analysis result's NIfTI-Files folder as its package delivers it: "Download" on the analysis result's
page is an IBM Aspera faspex public link, no account, which Aspera Connect or IBM's free ascp receives, whole (6.1 GB)
or one file at a time (version 1 of 2022-06-01, CC BY 3.0); the package's ISPY1-Tumor-SEG-Radiomics.sums holds the MD5
of every file. Of a patient's files only two are read:

- masks_stv_manual/ISPY1_<id>.nii.gz, the structural tumour volume outlined by hand: the whole primary tumour, its
  enhancing and non-enhancing parts, on the first post-contrast phase resampled to 1 mm;
- images_bias-corrected_resampled_zscored_nifti/ISPY1_<id>/ISPY1_<id>_DCE_0001_N3_zscored.nii.gz, that phase on that
  grid: the DICOM series converted to NIfTI, bias-corrected (N3), resampled to 1 mm and z-scored over the patient's
  three phases by the provider (CaPTk).

The pre-contrast and second post-contrast phases, the native-grid images (images_bias-corrected_nifti), the functional
tumour volumes (masks_ftv) and the network's outlines (masks_stv_resunet) are not read.

For every patient, or the ones named, OUT/<patient> receives:

- post1.nii.gz: the image, copied as it is;
- labels.nii.gz: the outline, 1 the tumour, 0 elsewhere, as 8-bit integers (the package stores 0 and 1 as 32-bit
  floats), with the image's header: the two must have one size and lie on one grid, which the script checks.

The patients are the 163 of the analysis result, or the ones named. Needs SimpleITK and numpy.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def main(raw: Path, out: Path, names: list[str]) -> None:
    for patient in names or sorted(p.name[:-len(".nii.gz")] for p in (raw / "masks_stv_manual").glob("ISPY1_*.nii.gz")):
        image_path = raw / "images_bias-corrected_resampled_zscored_nifti" / patient / f"{patient}_DCE_0001_N3_zscored.nii.gz"
        image, mask = sitk.ReadImage(str(image_path)), sitk.ReadImage(str(raw / "masks_stv_manual" / f"{patient}.nii.gz"))
        spacing = np.array(image.GetSpacing())
        assert mask.GetSize() == image.GetSize() and np.allclose(mask.GetSpacing(), spacing, rtol=1e-4) \
            and np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-4) \
            and np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=0.01 * spacing.min()), f"{patient}: the outline is not on the image's grid"
        values = sitk.GetArrayFromImage(mask)
        assert set(np.unique(values)) == {0, 1}, f"{patient}: values {np.unique(values)}"
        labels = sitk.GetImageFromArray(values.astype(np.uint8))
        labels.CopyInformation(image)
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image_path, folder / "post1.nii.gz")
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        parts = sitk.ConnectedComponentImageFilter()
        parts.Execute(labels)
        print(patient, image.GetSize(), "tumour", f"{values.sum() * spacing.prod() / 1000:.1f} ml", parts.GetObjectCount(), "parts", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
