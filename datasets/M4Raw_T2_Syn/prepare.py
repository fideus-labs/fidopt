"""M4Raw, 0.3 T brain MR of healthy adults with repeated acquisitions (Zenodo record 8056074, version 1.6): one folder a
subject, its axial T2-weighted turbo spin echo, one repetition (the source) and the mean of the others (the target).

    python prepare.py --pin                         writes source.json from the record's zips (their listings only)
    python prepare.py --pool OUT [--training]       one empty folder a test subject (or a training or validation one)
    python prepare.py SOURCE OUT [CASE ...]         the cases named, by default the descriptor's test and development cases

SOURCE is the folder that holds the record's zips, local or at its URL (https://zenodo.org/records/8056074/files):
M4Raw_multicoil_test.zip for a test subject, M4RawV1.5_multicoil_train.zip or M4RawV1.5_multicoil_val.zip for a
development one. Only the subject's T2 files are read (by range requests from the URL). A Zenodo record's files do not
change; source.json pins each zip's MD5 as the record gives it and each file's CRC-32 and size as the zip lists them,
and zipfile checks the CRC-32 of every file it reads.

A case is a subject, named by its session (the ISMRMRD studyUID, 2022101101); each session's patient_id differs from
every other's across the record. Its T2 files are <session>_T201.h5 to _T206.h5 in the test zip, _T201 to _T203 in the
others, each one repetition of the same 18 slices. Of each file prepare.py reads reconstruction_rss, the provider's
root sum of squares of its four coils' images (18 x 256 x 256, float32). For each case:

- image.nii.gz: the repetition the provider's denoising demo takes as input (the n // 2-th of n, counting from 0: T204
  in the test zip, T202 in the others), as stored.
- target.nii.gz: the mean of the other repetitions, five or two; the source is not in it, so the noise of the two is
  independent.
- mask.nii.gz: the head, from the target: above the triangle threshold, just over the noise floor (Otsu's falls in the
  white matter), its largest connected part, closed by 3 pixels and filled slice by slice (in 3D the dark skull and
  sinuses open onto the background).

The grid is the header's: 240 mm over 256 pixels in plane (0.9375 mm), slices 6 mm apart (5 mm thick); the files give
no orientation, so the direction is the identity. Needs SimpleITK, numpy, h5py, and requests for the URL.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

RECORD = "https://zenodo.org/records/8056074/files"
ZIPS = {"test": "M4Raw_multicoil_test.zip", "val": "M4RawV1.5_multicoil_val.zip", "train": "M4RawV1.5_multicoil_train.zip"}
HERE = Path(__file__).parent
SOURCE = HERE / "source.json"
NAME = re.compile(r"multicoil_\w+/(\d{10})_T2(\d\d)\.h5")


def pin() -> None:
    record = fetch._session().get("https://zenodo.org/api/records/8056074", timeout=300).json()
    md5 = {f["key"]: f["checksum"] for f in record["files"]}
    pinned = {"record": record["metadata"]["version"], "zips": {z: md5[z] for z in ZIPS.values()}, "subjects": {}}
    for split, archive in ZIPS.items():
        for info in fetch.open_zip(f"{RECORD}/{archive}").infolist():
            match = NAME.fullmatch(info.filename)
            if match:
                subject = pinned["subjects"].setdefault(match[1], {"split": split, "files": {}})
                subject["files"][info.filename] = [info.CRC, info.file_size]
    counts = {}
    for subject in pinned["subjects"].values():
        counts.setdefault(subject["split"], set()).add(len(subject["files"]))
    assert counts == {"test": {6}, "val": {3}, "train": {3}}, counts
    SOURCE.write_text(json.dumps(pinned, indent=1) + "\n")
    print({split: sum(s["split"] == split for s in pinned["subjects"].values()) for split in ZIPS})


def grid(header: bytes) -> tuple[float, float, float]:
    text = header.decode()
    fov = float(re.search(r"<ns0:reconSpace>.*?<ns0:fieldOfView_mm>\s*<ns0:x>([\d.]+)", text, re.S)[1])
    size = int(re.search(r"<ns0:reconSpace>\s*<ns0:matrixSize>\s*<ns0:x>(\d+)", text)[1])
    between = float(re.search(r"<ns0:spacingBetweenSlices>([\d.]+)", text)[1])
    return fov / size, fov / size, between


def head(target: sitk.Image) -> sitk.Image:
    largest = sitk.RelabelComponent(sitk.ConnectedComponent(sitk.TriangleThreshold(target, 0, 1))) == 1
    closed = sitk.BinaryMorphologicalClosing(largest, [3, 3, 0])
    filled = sitk.JoinSeries([sitk.BinaryFillhole(closed[:, :, k]) for k in range(closed.GetSize()[2])])
    filled.CopyInformation(target)
    return sitk.Cast(filled, sitk.sitkUInt8)


def main() -> None:
    if sys.argv[1] == "--pin":
        return pin()
    pins = json.loads(SOURCE.read_text())
    if sys.argv[1] == "--pool":
        splits = ("train", "val") if "--training" in sys.argv else ("test",)
        for name, subject in pins["subjects"].items():
            if subject["split"] in splits:
                (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    archives = {}
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        subject = pins["subjects"][case]
        if subject["split"] not in archives:
            archives[subject["split"]] = fetch.open_zip(f"{source}/{ZIPS[subject['split']]}")
        files = archives[subject["split"]]
        repetitions, spacing = [], None
        for name in sorted(subject["files"]):
            crc, size = subject["files"][name]
            listed = files.getinfo(name)
            assert (listed.CRC, listed.file_size) == (crc, size), f"{name}: not the file pinned in source.json"
            with h5py.File(io.BytesIO(files.read(name)), "r") as h5:  # zipfile checks the CRC-32 on reading
                repetitions.append(h5["reconstruction_rss"][()].astype(np.float32))
                assert h5.attrs["acquisition"] == "AXT2", name
                spacing = spacing or grid(h5["ismrmrd_header"][()])
                assert spacing == grid(h5["ismrmrd_header"][()]), name
        stack = np.stack(repetitions)
        assert stack.shape[1:] == (18, 256, 256), (case, stack.shape)
        source_ = len(repetitions) // 2
        target = np.delete(stack, source_, 0).mean(0)
        images = {}
        for name, values in (("image", stack[source_]), ("target", target)):
            images[name] = sitk.GetImageFromArray(values)
            images[name].SetSpacing(spacing)
        mask = head(images["target"])
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for name, image in (*images.items(), ("mask", mask)):
            sitk.WriteImage(image, str(folder / f"{name}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(mask) > 0
        print(case, subject["split"], f"repetition {source_ + 1} of {len(repetitions)},", f"head {inside.mean():.0%} of the grid,",
              f"target median {np.median(target[inside]):.1f}, source minus target sd {np.std((stack[source_] - target)[inside]):.2f}", flush=True)


if __name__ == "__main__":
    main()
