"""Pseudo-CBCT of the LCTSC patients (zenodo.org/records/5035494, CC BY 4.0; the CTs and contours are LCTSC's,
doi.org/10.7937/K9/TCIA.2017.3R3FVZ08, CC BY 3.0): one folder a patient, for PsCBCTThorax (registration),
PsCBCTThorax_Seg and PsCBCTThorax_Syn.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The deposit holds, for each LCTSC patient, the planning CT cropped around the mediastinum on a 0.98 mm grid, the CBCT
simulated from it on that grid (OS-SART reconstruction, pCT_OSSART_0.5_0.5), four contours as binary masks, and 22
geometric augmentations of them, which are not read. A case is a patient, named without the collection's prefix
(Train-S1-003). Its six files are read from the deposit's two zips by HTTP range requests (source_checksums.json: the
zip, the member and the sha256 of each) and kept in RAW, as is the patient's CT series from TCIA's NBIA API, which
needs no account. PsCBCTThorax takes all 24 official LCTSC Test patients and ten patients reserved in its Train-side
development (selection.json), so that no patient changes side between the two datasets; PsCBCTThorax_Seg and
PsCBCTThorax_Syn take the 16 LCTSC Train patients no other dataset holds, so that neither hands out the registration
set's images or LCTSC's test CTs (the deposit's members and the TCIA series of all 40 are pinned). standard(dataset)
runs the script on one of the three, as PsCBCTThorax_Seg/prepare.py and PsCBCTThorax_Syn/prepare.py do, with the
dataset's descriptor's cases by default. PsCBCTThorax's pool is the deposit's 60 patients, LCTSC's 24 Test and 36
Train ones, listed from the two zips' members; the other two's is the 16 of them in no pair of LCTSC's descriptor,
whose pairs hold every patient of PsCBCTThorax. The files of a patient
source_checksums.json does not pin (ten Train ones) are found in those lists, in the patient's own folder (an
augmentation's folder holds files of the same names), and checked against the CRC-32 their zip records.

- ct.nii.gz: the deposit's CT put back in Hounsfield units, 16-bit integers. The deposit scaled each CT to 0-1 on its
  own minimum and maximum; the patient's CT from TCIA, resampled linearly on the deposit's grid (the deposit kept the
  patient's coordinates), gives the line HU = slope x value + intercept by least squares over all voxels. The line is
  taken only if 99% of the voxels lie within 5 HU of it and the mean distance is under 3 HU; its numbers are printed.
  What lies far from it is the last one or two slices of a crop, which the deposit interpolated otherwise: they keep
  the deposit's values, the ones its CBCT was simulated from.
- pcbct.nii.gz: the simulated CBCT as delivered: floats on the scale of the normalised CT it was simulated from,
  no unit.
- fov.nii.gz: 1 where the simulated CBCT holds something. On the longest crops it is exactly 0 in a cone at the top and
  at the bottom: the connected regions of zeros of 1000 voxels or more (a few single voxels are 0 elsewhere).
- cord, esophagus, heart, lungs.nii.gz: the deposit's masks, 0 outside the field of view. labels.nii.gz: 1 cord,
  2 esophagus, 3 heart, 4 lungs, 0 where two masks overlap; ignore.nii.gz: 1 there and outside the field of view.
- mask.nii.gz: the body in the field of view: the CT above -970 HU (lungs included; not the air around the patient,
  nor that of the trachea and large bronchi).
- landmarks.csv: 100 points (mm) drawn in mask.nii.gz at least the registration warp's amplitude plus two voxels from
  its edge, so that neither a point nor its pair after the warp falls in the empty cone or outside the image.

Needs SimpleITK, numpy and requests.
"""
import functools
import hashlib
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip, tcia_series

HERE = Path(__file__).parent
SOURCES = {row["file"]: row for row in json.loads((HERE / "source_checksums.json").read_text())}
ARCHIVES = sorted({row["archive"] for row in SOURCES.values()})
LCTSC = json.loads((HERE.parent / "LCTSC" / "source.json").read_text())
STRUCTURES = {"cord": "Cord", "esophagus": "Eso", "heart": "Heart", "lungs": "Lungs"}  # in the label map's order
BODY_HU, CONE_VOXELS, POINTS = -970, 1000, 100
archive = functools.cache(open_zip)


def listed(name: str) -> dict:
    """Where the zips' member lists put a file source_checksums.json does not pin: <zip folder>/LCTSC-<case>/<name>."""
    for url in ARCHIVES:
        for info in archive(url).infolist():
            if info.filename.split("/")[1:] == [name.split("_")[0], name]:
                return {"archive": url, "member": info.filename, "crc": info.CRC}
    raise FileNotFoundError(f"{name}: in neither of the deposit's zips")


def fetch(raw: Path, name: str) -> sitk.Image:
    """The deposit's file of that name, read from its zip unless RAW holds it, and checked against its sha256, or
    against the CRC-32 its zip records when source_checksums.json does not pin it."""
    path, row = raw / name, SOURCES.get(name) or listed(name)
    if not path.exists():
        path.write_bytes(archive(row["archive"]).read(row["member"]))
    with open(path, "rb") as file:
        if "sha256" in row:
            assert hashlib.file_digest(file, "sha256").hexdigest() == row["sha256"], f"{name}: not the deposit's file"
        else:
            assert zlib.crc32(file.read()) == row["crc"], f"{name}: not the deposit's file"
    return sitk.ReadImage(str(path))


def verified_ct(raw: Path, case: str) -> Path:
    """The original planning CT, checked against LCTSC's selected series and file pins."""
    entry = LCTSC[f"LCTSC-{case}"]["CT"]
    directory = tcia_series(raw, entry["uid"])
    actual = {str(path.relative_to(directory)): path for path in directory.rglob("*") if path.is_file()}
    expected = {row["file"]: row for row in entry["files"]}
    if actual.keys() != expected.keys():
        raise ValueError(f"{case}: unexpected CT source files")
    for name, row in expected.items():
        with actual[name].open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual[name].stat().st_size != row["bytes"] or digest != row["sha256"]:
            raise ValueError(f"{case}: CT source changed: {name}")
    return directory


def like(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return image


def hounsfield(provider: sitk.Image, original: sitk.Image) -> tuple[sitk.Image, dict]:
    """The deposit's CT in Hounsfield units, and the line that puts it there with what it leaves."""
    value = sitk.GetArrayFromImage(provider).astype(np.float64)
    hu = sitk.GetArrayFromImage(sitk.Resample(sitk.Cast(original, sitk.sitkFloat32), provider, sitk.Transform(), sitk.sitkLinear, np.nan))
    seen = np.isfinite(hu)  # a few voxels of a crop lie outside the original
    slope, intercept = np.polyfit(value[seen], hu[seen], 1)
    residual = np.abs(hu[seen] - (slope * value[seen] + intercept))
    fit = {"slope": round(float(slope), 2), "intercept": round(float(intercept), 2), "outside_original": round(float(1 - seen.mean()), 6),
           "residual_mean": round(float(residual.mean()), 3), "residual_p99": round(float(np.percentile(residual, 99)), 3),
           "residual_max": round(float(residual.max()), 1), "over_20_hu": round(float((residual > 20).mean()), 6)}
    assert seen.mean() > 0.99 and fit["residual_mean"] < 3 and fit["residual_p99"] < 5, f"no reliable Hounsfield line: {fit}"
    return like(np.rint(slope * value + intercept).astype(np.int16), provider), fit


def standard(dataset: str) -> None:
    """The docstring's two lines on PsCBCTThorax, PsCBCTThorax_Seg or PsCBCTThorax_Syn, sys.argv after the script."""
    if sys.argv[1] == "--pool":
        pairs = json.loads((HERE.parent / "LCTSC" / "dataset.json").read_text())
        held = set() if dataset == "PsCBCTThorax" else {p for pair in pairs["cases"] + pairs["development"] for p in pair.split("_")}
        for url in ARCHIVES:
            for member in archive(url).namelist():
                if (match := re.fullmatch(r"\w+_psCBCT_AAPM/LCTSC-([\w-]+)/LCTSC-\1_CT_plan_50\.nrrd", member)) and match[1] not in held:
                    (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    raw.mkdir(parents=True, exist_ok=True)
    info = json.loads((HERE / "dataset.json").read_text())  # the warp the landmarks keep clear of, whichever dataset
    cases = json.loads((HERE.parent / dataset / "dataset.json").read_text())
    for case in sys.argv[3:] or cases["cases"] + cases["development"]:
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        provider, cbct = fetch(raw, f"LCTSC-{case}_CT_plan_50.nrrd"), fetch(raw, f"LCTSC-{case}_pCT_OSSART_0.5_0.5.nrrd")
        masks = [fetch(raw, f"LCTSC-{case}_CT_plan_{name}_50-label.nrrd") for name in STRUCTURES.values()]
        for image in (cbct, *masks):  # one grid: the files' origins differ in their last digits only
            assert image.GetSize() == provider.GetSize() and np.allclose(image.GetOrigin(), provider.GetOrigin(), atol=1e-6) and \
                np.allclose(image.GetSpacing(), provider.GetSpacing(), atol=1e-9) and image.GetDirection() == provider.GetDirection(), case
        original = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(verified_ct(raw, case))), sitk.sitkInt16)
        ct, fit = hounsfield(provider, original)
        sitk.WriteImage(ct, str(folder / "ct.nii.gz"), True)
        cbct.CopyInformation(provider)
        sitk.WriteImage(cbct, str(folder / "pcbct.nii.gz"), True)

        cone = sitk.RelabelComponent(sitk.ConnectedComponent(cbct == 0), CONE_VOXELS) > 0
        fov = sitk.GetArrayFromImage(cone) == 0
        organs = np.stack([sitk.GetArrayFromImage(mask) for mask in masks])
        assert set(np.unique(organs)) == {0, 1}, case
        overlap = organs.sum(0) > 1
        lost = [int((organ[~fov] > 0).sum()) for organ in organs]
        labels = np.zeros(fov.shape, np.uint8)
        for value, (name, organ) in enumerate(zip(STRUCTURES, organs), 1):
            labels[(organ > 0) & ~overlap & fov] = value
            sitk.WriteImage(like((organ * fov).astype(np.uint8), provider), str(folder / f"{name}.nii.gz"), True)
        body = fov & (sitk.GetArrayFromImage(ct) > BODY_HU)
        for name, array in (("fov", fov), ("labels", labels), ("ignore", overlap | ~fov), ("mask", body)):
            sitk.WriteImage(like(array.astype(np.uint8), provider), str(folder / f"{name}.nii.gz"), True)

        margin = int(np.ceil(info["warp"]["amplitude_mm"] / min(provider.GetSpacing()))) + 2
        inside = sitk.BinaryErode(like(body.astype(np.uint8), provider), [margin] * 3, sitk.sitkBox, 0, 1, False)  # the image's edge is an edge
        voxels = np.argwhere(sitk.GetArrayFromImage(inside) > 0)[:, ::-1]
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"2026:PsCBCTThorax:{case}:points".encode()).digest()[:8], "little"))
        indices = voxels[rng.choice(len(voxels), POINTS, replace=False)] + rng.uniform(-0.5, 0.5, (POINTS, 3))
        np.savetxt(folder / "landmarks.csv", [provider.TransformContinuousIndexToPhysicalPoint(index) for index in indices.tolist()],
                   delimiter=",", fmt="%.17g")
        print(case, provider.GetSize(), json.dumps(fit), f"cone {1 - fov.mean():.4f}", f"labelled voxels in it {lost}",
              f"overlap {int(overlap.sum())}", f"body {body.mean():.3f}", f"points among {len(voxels)}", flush=True)


if __name__ == "__main__":
    standard("PsCBCTThorax")
