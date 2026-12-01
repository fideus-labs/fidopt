"""RIDER Lung PET-CT, CT to PET: one folder a patient, from TCIA (doi.org/10.7937/k9/tcia.2015.ofip7tvm).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the CT and PET series from the NBIA API, which needs no account (CC BY 3.0), one folder a series. A case's
two series come from the patient's first study holding a 'PET FDG SUV' series (the scanner's attenuation-corrected FDG
PET, in Bq/mL with the dose, injection time and weight that SUV needs) and, in its frame of reference, a CT
reconstructed on an even 2.5 mm grid over the whole PET field ('CT 2.5MM STD', or 'Recon 2: CTAC 2.5 THICK' on the 2005
studies): that PET and that CT. SERIES pins those of the test and development cases; first_study finds any patient's
through the API, the frames from one header a series. The pool is the 38 patients with such a study as the NBIA API
lists them, but OUTSIDE: AorticTreeCTA's patients, and RIDER-2779755504, whose PET header gives neither the dose nor the
injection time. In each case folder of OUT, all three on the PET's grid, as ../ACRIN6668_CTPET_Syn/prepare.py makes them
(its prepare, with ../AutoPET_CTPET_Syn/prepare.py's suv_factor and body):

- CT.nii.gz: the CT brought onto the PET's grid by a cubic B-spline, -1024 outside the CT, rounded to whole Hounsfield
  units; the padding around the reconstructed circle (-3024) is air first.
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

CT = {"CT 2.5MM STD", "Recon 2: CTAC 2.5 THICK"}
OUTSIDE = {f"RIDER-{n}" for n in (  # AorticTreeCTA's 19 names, then a PET without its dose
    "2222309794", "6511693593", "3125203907", "1711411287", "2227749440", "2514734092", "4801820256", "3259879473",
    "1739689988", "1006487867", "1127493146", "1165756761", "7394169074", "4878739335", "1940675042", "1284094278",
    "7363452790", "2112049538", "2766484014", "2779755504")}

SERIES = {  # case: (PET series, CT series)
    "RIDER-1172912404": ("1.3.6.1.4.1.9328.50.17.10308613002188064065304746188291350954",
                         "1.3.6.1.4.1.9328.50.17.288801736715013511852405844808845942353"),
    "RIDER-1298598021": ("1.3.6.1.4.1.9328.50.17.189369702894427856136972594223588468248",
                         "1.3.6.1.4.1.9328.50.17.66996806400097919455702483172323107224"),
    "RIDER-1887858289": ("1.3.6.1.4.1.9328.50.17.80688587072224532400635289392618344465",
                         "1.3.6.1.4.1.9328.50.17.284341180402413861881945597397569981896"),
    "RIDER-2020571155": ("1.3.6.1.4.1.9328.50.17.46680275970332192376899520931363950871",
                         "1.3.6.1.4.1.9328.50.17.61768937295692483399636073341586114839"),
    "RIDER-2117238498": ("1.3.6.1.4.1.9328.50.17.204374867518896368046331867041150047003",
                         "1.3.6.1.4.1.9328.50.17.256529941614696071155662725019787081194"),
    "RIDER-2310941115": ("1.3.6.1.4.1.9328.50.17.106896902246560840483720280271100209056",
                         "1.3.6.1.4.1.9328.50.17.294051108992954344174729892756855697774"),
    "RIDER-2388849043": ("1.3.6.1.4.1.9328.50.17.134762421074741168277537696851409194285",
                         "1.3.6.1.4.1.9328.50.17.2713980757748829851357453625877117161"),
    "RIDER-2414443006": ("1.3.6.1.4.1.9328.50.17.160178391964759708920535101011133133571",
                         "1.3.6.1.4.1.9328.50.17.316414387987150459644960011775044575961"),
    "RIDER-2479814957": ("1.3.6.1.4.1.9328.50.17.84429238498356563130772362272934337061",
                         "1.3.6.1.4.1.9328.50.17.146660158721308984960322487600733326902"),
    "RIDER-2609389147": ("1.3.6.1.4.1.9328.50.17.195631109752528645674679696712839466430",
                         "1.3.6.1.4.1.9328.50.17.182053705282342149500403113416957925114"),
    "RIDER-2610856938": ("1.3.6.1.4.1.9328.50.17.82087354327214778991270434017302338968",
                         "1.3.6.1.4.1.9328.50.17.182123437929707893812055873902471111180"),
    "RIDER-2624615528": ("1.3.6.1.4.1.9328.50.17.73819534631360504202474227850661911759",
                         "1.3.6.1.4.1.9328.50.17.57223546692059799200480508009059711899"),
    "RIDER-2736200846": ("1.3.6.1.4.1.9328.50.17.93391116731517116789798368614070767721",
                         "1.3.6.1.4.1.9328.50.17.20478773742250761796367191634269158358"),
    "RIDER-2852173628": ("1.3.6.1.4.1.9328.50.17.208967831305318339734565513261318285137",
                         "1.3.6.1.4.1.9328.50.17.338540265250174251992632070387668368707"),
    "RIDER-2883392803": ("1.3.6.1.4.1.9328.50.17.232001603018783463607229937587073898998",
                         "1.3.6.1.4.1.9328.50.17.140705920084444632527326181488901895470"),
    "RIDER-3089263741": ("1.3.6.1.4.1.9328.50.17.334223281278250039861986121771786047448",
                         "1.3.6.1.4.1.9328.50.17.330070582017474260004490266258396035746"),
    "RIDER-3640513565": ("1.3.6.1.4.1.9328.50.17.97712535130998521366547037100213549873",
                         "1.3.6.1.4.1.9328.50.17.287558298148630144177283885222708183521"),
    "RIDER-6525572907": ("1.3.6.1.4.1.9328.50.17.322201910357102769482181207069524014435",
                         "1.3.6.1.4.1.9328.50.17.302235280399184448802985471496225055464"),
    "RIDER-8054797922": ("1.3.6.1.4.1.9328.50.17.194295151566641072099927756689142264340",
                         "1.3.6.1.4.1.9328.50.17.313329168427442189494202883120865937532"),
    "RIDER-9640765801": ("1.3.6.1.4.1.9328.50.17.108884955928188458718871976996264879015",
                         "1.3.6.1.4.1.9328.50.17.11527879251296425726955307637684034643"),
}


def first_study(patient: str) -> tuple[str, str]:
    """The patient's (PET, CT) series by the rule SERIES follows (see above), through the NBIA API."""
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=RIDER%20Lung%20PET-CT&PatientID={patient}&format=json", timeout=600) as response:
        listing = sorted(json.load(response), key=lambda item: item.get("StudyDate", ""))
    for pet in listing:
        cts = [ct for ct in listing if ct["StudyInstanceUID"] == pet["StudyInstanceUID"] and ct.get("SeriesDescription") in CT]
        if pet.get("SeriesDescription") == "PET FDG SUV" and cts:
            frame = acrin.header(pet["SeriesInstanceUID"]).FrameOfReferenceUID
            for ct in cts:
                if acrin.header(ct["SeriesInstanceUID"]).FrameOfReferenceUID == frame:
                    return pet["SeriesInstanceUID"], ct["SeriesInstanceUID"]
    raise SystemExit(f"{patient}: no 'PET FDG SUV' series with a CT of its frame")


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        studies = {}  # (patient, study): its series descriptions
        with urllib.request.urlopen(f"{TCIA}getSeries?Collection=RIDER%20Lung%20PET-CT&format=json", timeout=600) as response:
            for item in json.load(response):
                studies.setdefault((item["PatientID"], item["StudyInstanceUID"]), set()).add(item.get("SeriesDescription"))
        for name in {p for (p, _), held in studies.items() if "PET FDG SUV" in held and held & CT} - OUTSIDE:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    spec = importlib.util.spec_from_file_location("acrin_prepare", HERE.parent / "ACRIN6668_CTPET_Syn" / "prepare.py")
    acrin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acrin)
    info = json.loads((HERE / "dataset.json").read_text())
    acrin.prepare(SERIES, Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"], first_study)
