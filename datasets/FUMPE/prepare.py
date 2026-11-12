"""FUMPE (figshare collection 4107803, CC BY 4.0): one folder a patient, the CT pulmonary angiogram and its pulmonary
emboli.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The collection holds 35 patients, each an article with one RAR (v4) archive of the DICOM series, PAT<nnn>/D<nnnn>.dcm,
and one article "Ground Truth" whose RAR holds a MATLAB file a patient, label-edited/PAT<nnn>.mat, a variable Mask of
rows x columns x slices, 1 on the emboli. Each archive is downloaded whole, without an account, to RAW (PAT<nnn>.rar,
Ground Truth.rar) and checked against the MD5 figshare publishes. A case is named after its patient (PAT001); the pool
is the 35.

- image.nii.gz: the series read by SimpleITK, in Hounsfield units.
- labels.nii.gz: Mask's slices, which follow the files (instance numbers), put in the order of the slices' positions
  as the image's are, on the image's grid.

Needs SimpleITK, numpy, scipy, requests and libarchive-c (with the system's libarchive) to read RAR.
"""
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.io
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

FILES = "https://ndownloader.figshare.com/files/{}"
TRUTH = (11450048, "88f5abe2513145a76d513e8fc1c923aa")  # Ground Truth.rar
SERIES = {  # patient: figshare file id and MD5 of PAT<nnn>.rar
    1: (11449568, "45ee03d1d3dbf61c720a322b6eae8fa4"), 2: (11449649, "f2b1a11e0d1a71d50090d3d44be7bcc8"),
    3: (11449655, "d36261be24c08001dc1d4e7fb322ade2"), 4: (11449661, "547de7c2f0356b7dbfbde40016212212"),
    5: (11449676, "ff7cd3d4d65c1b551ea3e5c03d9b0fc4"), 6: (11449730, "9e37879bf797b6bab96283fcbb69694b"),
    7: (11449733, "2b0e41e32c88aabf6e3b7350e9bdeff6"), 8: (11449751, "7440a48807754105941b8a03041b1fca"),
    9: (11449769, "2a883e021b7a6fec614fdb2bc71598e5"), 10: (11449784, "a3e9832b53ba16e8e50a2c4110796749"),
    11: (11449790, "d698735ddd77abaf93d475fde7aeeddb"), 12: (11449805, "58cb6b1b9bef1b3ee4d523f75c97fd57"),
    13: (11449814, "a731236f4497aed207364de3ee8248d8"), 14: (11449817, "adf9e469720ff53fd0df9fbdf3b6d00c"),
    15: (11449835, "e9a6a7ba6649ebf54b9d1dc6dc47f93c"), 16: (11449838, "4fc7ac692d50ad8cce9b5737bc04dd9a"),
    17: (11449847, "8814fda340f6b4b2c297218277ca4736"), 18: (11449856, "36ae68bd6139d24ef21316aab2b048db"),
    19: (11449868, "14ab07297fe6c5e96c7ffd7bbb8a4fc0"), 20: (11449874, "be919644a26faf6128974ac5b91c2626"),
    21: (11449907, "b460e84eb2fafa1e106d781c5a06968c"), 22: (11449913, "7ad84a0bf04af2a03aed0d9df537be96"),
    23: (11449922, "add1ba273b7e28475d8aa2b878846b3e"), 24: (11449925, "866bdd90d30a08319f56ac9819e4ee9e"),
    25: (11449928, "12f4ef0563cb6c4c8dfa5d49fa1a2e32"), 26: (11449943, "dbd9dfc4257c088e073d22b860c4536a"),
    27: (11449949, "efeb5a3218abb49fb5e8ecfbd2c0b0cd"), 28: (11449970, "c3aed1683fb970480047811c5bfc209e"),
    29: (11449973, "327ba822bee46c7fec12c2b039c8dbb1"), 30: (11449976, "7a580041f4b49af4600918152d1aaec7"),
    31: (11449979, "51b5693af1b44881eb4a1762acb1b856"), 32: (11449988, "e34a2d45352eef448a3520564e3e1b3b"),
    33: (11450000, "fc0ba50e88a0ce8540accc0e10d020b9"), 34: (11450006, "a2a02fd0607a06ad61b490e8eec05a97"),
    35: (11450012, "2ca2ceb8aff6ae50bad062873267b9aa"),
}


def fetch(name: str, file_id: int, md5: str) -> dict:
    """{member: bytes} of the RAR archive figshare holds under that id, RAW/<name> checked against its MD5."""
    import libarchive  # the cases only: the pool needs no archive

    with libarchive.file_reader(str(download_file(raw / name, FILES.format(file_id), md5))) as archive:
        return {entry.pathname: b"".join(entry.get_blocks()) for entry in archive if entry.isfile}


if sys.argv[1] == "--pool":
    for patient in SERIES:
        (Path(sys.argv[2]) / f"PAT{patient:03d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
truth = fetch("Ground Truth.rar", *TRUTH)
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        files = []
        for name, content in sorted(fetch(f"{case}.rar", *SERIES[int(case[3:])]).items()):
            files.append(Path(tmp) / Path(name).name)
            files[-1].write_bytes(content)
        slices = [sitk.ReadImage(str(f)) for f in files]
        instances = [int(i.GetMetaData("0020|0013")) for i in slices]
        z = np.array([i.GetOrigin()[2] for i in slices])
        order = np.argsort(z)  # head down on some patients (PAT031): read foot to head, the mask's slices with them
        assert instances == sorted(instances) and np.all(np.diff(z[order]) > 0), f"{case}: files and instances in different orders"
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames([str(files[i]) for i in order])
        image = reader.Execute()
    mask = np.transpose(scipy.io.loadmat(io.BytesIO(truth[f"label-edited/{case}.mat"]))["Mask"], (2, 0, 1))[order]
    assert mask.shape == image.GetSize()[::-1] and set(np.unique(mask).tolist()) <= {0, 1}, f"{case}: the mask is not on the series' grid"
    labels = sitk.GetImageFromArray(mask.astype(np.uint8))
    labels.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), sitk.GetPixelIDValueAsString(image.GetPixelID()),
          f"{mask.sum() * np.prod(image.GetSpacing()) / 1000:.2f} mL", flush=True)
