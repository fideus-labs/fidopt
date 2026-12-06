"""CT-vs-PET-Ventilation-Imaging, attenuation CT to Galligas ventilation PET: one folder a patient, from TCIA
(doi.org/10.7937/3ppx-7s22).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives two series a patient from the NBIA API, which needs no account (CC BY 4.0), one folder a series: the
low-dose CT of the PET's attenuation correction ('CT Lung  3.0  B31f') and the PET ('Galligas Lung'), the two UIDs SERIES
pins for each patient. The pool is the 19 patients who have that CT (CT-PET-VI-07 does not). The breath-hold CTs and
the 4DCT of the collection are never read: nothing aligns them with the PET. Each case is one session on one Siemens Biograph mCT,
both series in free breathing, the PET corrected with that CT: the two share the scanner's frame. In each case folder
of OUT, all three on the PET's grid:

- CT.nii.gz: the CT brought onto the PET's grid through the scanner's frame, by a cubic B-spline, -1024 outside the CT,
  rounded to whole Hounsfield units (as ../AutoPET_CTPET_Syn does).
- PET.nii.gz: the ventilation map: the PET as read, in Bq/mL (the series' rescale slope applied by the reader), divided by
  its own 99th percentile inside the mask, float32, so that 1 is the case's high ventilation. The activity inhaled
  varies some 300-fold between patients (that percentile runs from 37 to 17,400 Bq/mL) and nothing in a CT tells it:
  the absolute scale is not a target. Not SUV either: the collection's page warns that its SUV factors do not hold for
  an inhaled tracer.
- mask.nii.gz: the body: the CT, on the PET's grid, above -500 HU, opened by one voxel in the slice so that the table
  comes apart, its largest component, each slice's holes filled (the lungs). The PET's zeros stay in it: the
  reconstruction reads exactly 0 wherever it finds no tracer, inside the body too.

Each series' geometry is checked on the slices' own positions (axial, evenly spaced, in the order read). The CT and
the PET of CT-PET-VI-06 carry two frame-of-reference UIDs, in one study, 11 minutes apart, with positions that agree
as on the other patients (the same table position, the same centre): it is read like the others. No patient who has
the CT is dropped. Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series  # noqa: E402

HERE = Path(__file__).resolve().parent
SERIES = {  # case: (PET series 'Galligas Lung', CT series 'CT Lung  3.0  B31f')
    "CT-PET-VI-01": ("1.3.6.1.4.1.14519.5.2.1.246352124462042526540512717085218914533",
                     "1.3.6.1.4.1.14519.5.2.1.144290664661094087520106463315193000993"),
    "CT-PET-VI-02": ("1.3.6.1.4.1.14519.5.2.1.229618999890970197531415682479310203537",
                     "1.3.6.1.4.1.14519.5.2.1.144951524860072109435466295249203161322"),
    "CT-PET-VI-03": ("1.3.6.1.4.1.14519.5.2.1.63528991681225371381925526687744615379",
                     "1.3.6.1.4.1.14519.5.2.1.15129089842143405719341773003659808354"),
    "CT-PET-VI-04": ("1.3.6.1.4.1.14519.5.2.1.333694770786715519605830278004186128037",
                     "1.3.6.1.4.1.14519.5.2.1.157713113790442753432939912162624498716"),
    "CT-PET-VI-05": ("1.3.6.1.4.1.14519.5.2.1.182438111877892881938626826708284226361",
                     "1.3.6.1.4.1.14519.5.2.1.58820889162996261878199126786961690638"),
    "CT-PET-VI-06": ("1.3.6.1.4.1.14519.5.2.1.171345528611090764075830470190456842678",
                     "1.3.6.1.4.1.14519.5.2.1.289009602283528290041965670821663097044"),
    "CT-PET-VI-08": ("1.3.6.1.4.1.14519.5.2.1.324151026242989356341661811024848286595",
                     "1.3.6.1.4.1.14519.5.2.1.308615891576232412233105653564863688911"),
    "CT-PET-VI-09": ("1.3.6.1.4.1.14519.5.2.1.84278790506185044720331625696541899831",
                     "1.3.6.1.4.1.14519.5.2.1.332971868351668479395917266003132862115"),
    "CT-PET-VI-10": ("1.3.6.1.4.1.14519.5.2.1.251689387174022945684579949022661364635",
                     "1.3.6.1.4.1.14519.5.2.1.167662836413516438695160735712018333119"),
    "CT-PET-VI-11": ("1.3.6.1.4.1.14519.5.2.1.204684212084566450096153655009891611779",
                     "1.3.6.1.4.1.14519.5.2.1.214383941251578900682399432485667366559"),
    "CT-PET-VI-12": ("1.3.6.1.4.1.14519.5.2.1.102987086916564733386687351346786068597",
                     "1.3.6.1.4.1.14519.5.2.1.288256626077315725663976639394921412588"),
    "CT-PET-VI-13": ("1.3.6.1.4.1.14519.5.2.1.68508774889956635755141882482838244865",
                     "1.3.6.1.4.1.14519.5.2.1.151988596593621887703242581197868306540"),
    "CT-PET-VI-14": ("1.3.6.1.4.1.14519.5.2.1.102269339516673907760585133588402441216",
                     "1.3.6.1.4.1.14519.5.2.1.178493377932227460573099011815441950203"),
    "CT-PET-VI-15": ("1.3.6.1.4.1.14519.5.2.1.272123055161608800594737591932431832766",
                     "1.3.6.1.4.1.14519.5.2.1.259345971189258484509671072519813425459"),
    "CT-PET-VI-16": ("1.3.6.1.4.1.14519.5.2.1.39137314434725605469345924116860560365",
                     "1.3.6.1.4.1.14519.5.2.1.2363374790079444279910581625894151921"),
    "CT-PET-VI-17": ("1.3.6.1.4.1.14519.5.2.1.21066506823828031951157584921360296437",
                     "1.3.6.1.4.1.14519.5.2.1.284447195292792282126717858674595910054"),
    "CT-PET-VI-18": ("1.3.6.1.4.1.14519.5.2.1.136697383186336700883590559951380702193",
                     "1.3.6.1.4.1.14519.5.2.1.306169804081095143378175723835895706280"),
    "CT-PET-VI-19": ("1.3.6.1.4.1.14519.5.2.1.28871365875839980376812414510009745699",
                     "1.3.6.1.4.1.14519.5.2.1.242996409162095408473528523864724394127"),
    "CT-PET-VI-20": ("1.3.6.1.4.1.14519.5.2.1.248148311016691031121869627880711669212",
                     "1.3.6.1.4.1.14519.5.2.1.161477329152999562347740394838984689489"),
}


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [1, 1, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def read(folder: Path, uid: str) -> tuple[sitk.Image, pydicom.Dataset]:
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    assert all(np.allclose(np.array(h.ImageOrientationPatient, float), [1, 0, 0, 0, 1, 0], atol=1e-4) for h in headers), f"{uid}: not axial"
    positions = np.array([h.ImagePositionPatient for h in headers], float)
    steps = np.diff(positions[:, 2])
    assert (steps > 0).all() and np.ptp(steps) < 1e-3 and np.ptp(positions[:, :2], axis=0).max() < 1e-3, f"{uid}: slices not evenly spaced"
    image = sitk.ReadImage(files)
    assert np.allclose(image.GetOrigin(), positions[0], atol=1e-3) and abs(image.GetSpacing()[2] - steps[0]) < 1e-3, uid
    return image, headers[0]


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    for name in names:
        if name not in SERIES:
            raise SystemExit(f"{name}: not a case of this dataset (--pool)")
        (pet_uid, ct_uid), folder = SERIES[name], out / name
        folder.mkdir(parents=True, exist_ok=True)
        pet, header = read(tcia_series(raw, pet_uid), pet_uid)
        assert header.Units == "BQML", name
        pet = sitk.Cast(pet, sitk.sitkFloat32)
        ct, _ = read(tcia_series(raw, ct_uid), ct_uid)
        ct = sitk.Cast(sitk.Round(sitk.Resample(ct, pet, sitk.Transform(), sitk.sitkBSpline, -1024, sitk.sitkFloat32)), sitk.sitkInt16)
        mask = body(ct)
        high = float(np.percentile(sitk.GetArrayViewFromImage(pet)[sitk.GetArrayViewFromImage(mask) > 0], 99))
        ventilation = pet / high
        for image, file in ((ct, "CT"), (ventilation, "PET"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(ventilation)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, pet.GetSize(), f"mask {inside.size * np.prod(pet.GetSpacing()) / 1e6:.1f} L, 99th percentile {high:.0f} Bq/mL; "
              f"the map in it: median {np.median(inside):.3f}, 99.9th percentile {np.percentile(inside, 99.9):.2f}, max {inside.max():.1f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in SERIES:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads((HERE / "dataset.json").read_text())
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
