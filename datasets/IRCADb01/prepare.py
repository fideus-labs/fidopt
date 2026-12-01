"""3D-IRCADb-01 (IRCAD, www.ircad.fr/research/data-sets/liver-segmentation-3d-ircadb-01/, CC BY-NC-ND 4.0): one folder
a patient, the CT and its liver and liver tumour masks as one label map.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

IRCAD's public share (cloud.ircad.fr, share JN3z7EynBiwYyjy, the page's "Download" links) holds a folder a patient,
3Dircadb1.<n> for n = 1 to 20, each with PATIENT_DICOM.zip (the CT, one DICOM file a slice), MASKS_DICOM.zip (one
folder of DICOM slices a structure, 0 or 255 on the CT's grid), LABELLED_DICOM.zip, MESHES_VTK.zip and the licence.
A case is patient n, named patient_<nn>; the pool is the 20 patients. Only its two zips are read, through the share's
WebDAV address, each checked against the ETag pinned below, and unpacked into RAW for the time the case takes.

- image.nii.gz: the CT series as read (slices in the order of ImagePositionPatient), 16-bit Hounsfield units as
  stored. The DICOM headers are anonymised: the patient's sex and dates in them are not IRCAD's table's.
- labels.nii.gz: 2 where a liver tumour mask (livertumor, livertumor01 and so on, livertumors) is not 0, 1 elsewhere
  in the liver mask: the liver without its tumours, as in MSD_Liver. The liver's cysts stay in label 1. The vessels,
  the other organs, the bone, the skin and patient 7's adrenal tumour are not read.

Needs SimpleITK, numpy and requests.
"""
import io
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

SHARE = "https://cloud.ircad.fr/public.php/dav/files/JN3z7EynBiwYyjy/3Dircadb1.{}/{}"
ETAGS = {  # patient: (PATIENT_DICOM.zip, MASKS_DICOM.zip), the share's ETags
    1: ("28f6021d9d1b2191a6ac60c85171de20", "891b4a6311f670224ba0258cb9531999"),
    2: ("cf0bc2e3a5786ae24c215ef0e9e3d87e", "04d10ce2f64219d75ab6bbca204ee901"),
    3: ("ba6d152dd936b64ee682590a46da3dda", "8e663a96b13cdfa641e5367eabe00248"),
    4: ("0935b5c5141c834285a922fdf9845ac4", "bfb79e16d31633045b1cb2be990abe29"),
    5: ("ff0c586cd624e9a76d2e8c4b69b31cec", "b41900495d152d90719779b6fe498bfd"),
    6: ("0744e43b43c220785906ce2186a03716", "1431de611d098534002ac980b67b0cef"),
    7: ("ba42fab9e4c21a66542038b9bbe558f9", "d52f412f2e745f410c32ca78dbea8922"),
    8: ("53176e3c0d65cb1079d9d03b61dfd58a", "1968c664760d97d12674d7beedddfb76"),
    9: ("9fd8e2cb85c427101c670764df019c4f", "fc71886bad4676510292a8fa15927336"),
    10: ("b852191c6a6419c4580ae5a81ff82bf1", "7749ce2a56e95656c0b9522be327c6d8"),
    11: ("8a671b8b89a2b0e7bec746f0f5300204", "36e2221dc61db5da3bbfbb70e9270af7"),
    12: ("05d7e5e274808453723ee714d81f4d11", "399f56a8fb5dad1dfab3101e9a84b218"),
    13: ("c0a4f6960ff54cfb8b41fbd430458aeb", "77a14d81ac7fe421208c507bb7fe61fe"),
    14: ("3bf07e0e65c19d12cb7ee53ea11bee4f", "3ce455c109e5ba9f27e02f7615f21ccd"),
    15: ("361c7b1b13dc4b940622bd80caca48e1", "6f4e3207440a7ef4734fd26eeeb9aa8c"),
    16: ("abf5ffd8bf8bb75cbcd21f8047a1a014", "7b1020698e1ea2d2a7205635a9d8bb0d"),
    17: ("b236e322ddeca579bc089fbde21512f8", "4b6d48a04eb5e4764613e4b76ecfce66"),
    18: ("3485abef4ecb7cbf82bfb28365c7ef55", "516a9bf5124ab08669ecb96e4836d084"),
    19: ("fbdae23683edb93c0ce30d55835e2749", "0c4300ae5dec73cbd0754d592bf109a8"),
    20: ("f03990f2359c3d9a12bf90960adb2a59", "18192315cac4465ad06a1e9185ba0a4d"),
}


def archive(patient: int, name: str, etag: str) -> zipfile.ZipFile:
    reply = _session().get(SHARE.format(patient, name), timeout=600)
    reply.raise_for_status()
    assert reply.headers["ETag"].strip('"') == etag, f"{patient}/{name} changed"
    return zipfile.ZipFile(io.BytesIO(reply.content))


def series(folder: Path) -> sitk.Image:
    return sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder)))


if sys.argv[1] == "--pool":
    for patient in ETAGS:
        (Path(sys.argv[2]) / f"patient_{patient:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
raw.mkdir(parents=True, exist_ok=True)
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    patient, folder = int(case.split("_")[1]), out / case
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        for name, etag in zip(("PATIENT_DICOM.zip", "MASKS_DICOM.zip"), ETAGS[patient]):
            archive(patient, name, etag).extractall(tmp)
        ct = series(Path(tmp) / "PATIENT_DICOM")
        sitk.WriteImage(ct, str(folder / "image.nii.gz"), True)
        liver, tumour = np.zeros(ct.GetSize()[::-1], bool), np.zeros(ct.GetSize()[::-1], bool)
        for mask in sorted((Path(tmp) / "MASKS_DICOM").iterdir()):
            if mask.name == "liver" or re.fullmatch(r"livertumors?\d*", mask.name):
                image = series(mask)
                assert image.GetSize() == ct.GetSize() and np.allclose(image.GetOrigin(), ct.GetOrigin()), (case, mask.name)
                (liver if mask.name == "liver" else tumour)[...] |= sitk.GetArrayViewFromImage(image) > 0
    labels = sitk.GetImageFromArray(np.where(tumour, 2, np.where(liver, 1, 0)).astype(np.uint8))
    labels.CopyInformation(ct)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    ml = [np.count_nonzero(sitk.GetArrayViewFromImage(labels) == k) * np.prod(ct.GetSpacing()) / 1000 for k in (1, 2)]
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), f"liver {ml[0]:.0f} mL, tumours {ml[1]:.1f} mL,",
          f"tumour outside the liver mask {np.count_nonzero(tumour & ~liver)} voxels", flush=True)
