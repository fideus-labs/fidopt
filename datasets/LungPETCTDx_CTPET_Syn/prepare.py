"""Lung-PET-CT-Dx, CT to PET: one folder a patient, from TCIA (doi.org/10.7937/TCIA.2020.NNC2-0461).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the CT and PET series from the NBIA API, which needs no account (CC BY 4.0), one folder a series. A case's
two series are those of the patient's one PET/CT study that holds a whole-body CT: the attenuation-corrected FDG PET
('PET WB Corrected') and that CT ('CT WB 1.0 B30f', or 'CT WB 3.0 B30f' where it is the only one), which share a frame
of reference. The pool is the 48 patients whose study holds both, as the API lists them (listed); SERIES pins the two
series of the test and development cases. The study's other CTs (the chest series, 'Thorax ... B31f/B70f') and the
fused 'Range' reformats are not used. In each case folder of OUT, all three on the PET's grid, as
../ACRIN6668_CTPET_Syn/prepare.py makes them (its prepare, with ../AutoPET_CTPET_Syn/prepare.py's suv_factor and body):

- CT.nii.gz: the CT brought onto the PET's grid by a cubic B-spline, -1024 outside the CT, rounded to whole Hounsfield
  units. The collection keeps only part of each CT, mostly the chest: the PET's field runs past it.
- SUV.nii.gz: the PET in body-weight SUV, the dose decayed from the injection to the start of the series; float32.
- mask.nii.gz: the body where both images hold data: the CT above -500 HU and the air it encloses in the body (the
  lungs and airways), opened by one voxel in the slice, its largest component, each slice's holes filled, minus the
  voxels where the PET reads exactly 0.

Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import TCIA  # noqa: E402

SERIES = {  # case: (PET series, CT series)
    "Lung_Dx-A0164": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.788162910000882035217022916485",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.213900951003442339697333064949"),
    "Lung_Dx-A0178": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.338794273727448744999621852018",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.314962153855008610628606728136"),
    "Lung_Dx-A0179": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.241415633639011303135602763427",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.251376590665159516634750578652"),
    "Lung_Dx-A0190": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.221740099658228538963494670669",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.244085574995137467881272531486"),
    "Lung_Dx-A0193": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.322247016891201091399335804718",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.309667371031988114057324121761"),
    "Lung_Dx-A0202": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.252007972349387942108675204776",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.312364987930522321527604431679"),
    "Lung_Dx-A0220": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.243176954684889116144761073952",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.356812167555244991600004160816"),
    "Lung_Dx-A0222": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.226534783140115327311670530358",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.890005550153384921896601387843"),
    "Lung_Dx-A0231": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.532714265941696581097846005061",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.312572174780009616550167393907"),
    "Lung_Dx-A0251": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.124709058062440898587473607333",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.440515463141212642373785975980"),
    "Lung_Dx-A0258": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.212932255517341264684447731305",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.126290316727473168037443938025"),
    "Lung_Dx-A0263": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.594718314657441527730748498440",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.582324138684333726873134298413"),
    "Lung_Dx-B0034": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.145433831446238026835108986845",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.199976111023246107640387546836"),
    "Lung_Dx-G0033": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.290928844370840532860291229409",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.890703808762813850294431266483"),
    "Lung_Dx-G0035": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.738836089653332347984849528028",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.156899919483454411007987033548"),
    "Lung_Dx-G0037": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.160865960178069767543799171306",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.245064158189711137841524126551"),
    "Lung_Dx-G0041": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.336792539594397174613710162397",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.240343507599199635858295628249"),
    "Lung_Dx-G0050": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.263934331753707257072082957519",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.271888981993729624087459589525"),
    "Lung_Dx-G0053": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.104380383788723484798600108726",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.251794374963815812092336879289"),
    "Lung_Dx-G0057": ("1.3.6.1.4.1.14519.5.2.1.6655.2359.133760121008519804376391552308",
                      "1.3.6.1.4.1.14519.5.2.1.6655.2359.235759890570338997641366790533"),
}


def listed() -> dict:
    """case: (PET series, CT series), for every patient whose PET/CT study holds the two, as the NBIA API lists them."""
    studies = {}  # study: {series description: series}, and its patient
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Lung-PET-CT-Dx&format=json", timeout=600) as response:
        for s in json.load(response):
            study = studies.setdefault(s["StudyInstanceUID"], {"patient": s["PatientID"]})
            study[" ".join(s.get("SeriesDescription", "").split())] = s["SeriesInstanceUID"]
    found = {}
    for study in studies.values():
        ct = study.get("CT WB 1.0 B30f") or study.get("CT WB 3.0 B30f")
        if ct and "PET WB Corrected" in study:
            found[study["patient"]] = (study["PET WB Corrected"], ct)
    return found


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in listed():
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        sys.exit()
    spec = importlib.util.spec_from_file_location("acrin_prepare", HERE.parent / "ACRIN6668_CTPET_Syn" / "prepare.py")
    acrin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acrin)
    info = json.loads((HERE / "dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    acrin.prepare({**listed(), **SERIES}, Path(sys.argv[1]), Path(sys.argv[2]), names)
