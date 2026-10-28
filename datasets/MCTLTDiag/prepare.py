"""MCT-LTDiag (Harvard Dataverse, doi.org/10.7910/DVN/S3RW15, version 3.1, CC0 1.0): one folder a patient, the portal
venous CT and every liver tumour segmented on it.

    python prepare.py --pool OUT          one empty folder a patient, for fidopt draw
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

Each of the 517 patients has one tar, <ID>.tar (0.3 to 0.5 GB), downloaded anonymously into RAW and checked against the
MD5 the version lists. It holds the DICOM files, NIFTI/{nc,art,pvp,delay}.nii.gz (the four phases, NC, AP and DP
registered by the provider onto the PVP's grid), mask_pvp.nii.gz (the tumours) and liver_mask_pvp.nii.gz (a network's
liver). A case reads:

- image.nii.gz: NIFTI/pvp.nii.gz as delivered, in Hounsfield units;
- labels.nii.gz: mask_pvp.nii.gz, 1 on every tumour, checked to lie on the PVP's grid.

MCTLTDiag_Syn's prepare.py reuses version(), tar() and member(). Needs SimpleITK, numpy and requests.
"""
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

DOI = "doi:10.7910/DVN/S3RW15"
API = "https://dataverse.harvard.edu/api/"


def version() -> dict:
    """The files of version 3.1: name -> (Dataverse file id, MD5)."""
    # the API answers 403 to requests' own User-Agent
    reply = requests.get(f"{API}datasets/:persistentId/versions/3.1?persistentId={DOI}", headers={"User-Agent": "fidopt"}, timeout=300)
    reply.raise_for_status()
    files = {f["label"]: (f["dataFile"]["id"], f["dataFile"]["md5"]) for f in reply.json()["data"]["files"]}
    assert sum(name.endswith(".tar") for name in files) == 517, "the version changed"
    return files


def tar(files: dict, raw: Path, case: str) -> tarfile.TarFile:
    identifier, md5 = files[f"{case}.tar"]
    return tarfile.open(download_file(raw / f"{case}.tar", f"{API}access/datafile/{identifier}", md5))


def member(archive: tarfile.TarFile, name: str, folder: Path) -> sitk.Image:
    """A NIfTI of the tar, written to folder and read back."""
    path = folder / Path(name).name
    path.write_bytes(archive.extractfile(f"./{name}").read())
    return sitk.ReadImage(str(path))


def main() -> None:
    files = version()
    if sys.argv[1] == "--pool":
        for name in files:
            if name.endswith(".tar"):
                (Path(sys.argv[2]) / name[:-4]).mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        with tar(files, raw, case) as archive:
            image = member(archive, "NIFTI/pvp.nii.gz", folder)
            labels = member(archive, "mask_pvp.nii.gz", folder)
        assert labels.GetSize() == image.GetSize() and np.allclose(labels.GetOrigin(), image.GetOrigin(), atol=0.01) \
            and np.allclose(labels.GetSpacing(), image.GetSpacing(), atol=1e-4), f"{case}: the mask lies off the PVP's grid"
        array = sitk.GetArrayFromImage(labels)
        assert set(np.unique(array)) <= {0, 1}, (case, np.unique(array))
        labels = sitk.GetImageFromArray(array.astype(np.uint8))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        for name in ("pvp.nii.gz", "mask_pvp.nii.gz"):
            (folder / name).unlink()
        print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"{array.sum() * np.prod(image.GetSpacing()) / 1000:.1f} mL", flush=True)


if __name__ == "__main__":
    main()
