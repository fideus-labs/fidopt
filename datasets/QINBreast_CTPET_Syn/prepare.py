"""QIN-BREAST, CT to PET: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2016.21JUEBH0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the CT and PET series from the NBIA API, which needs no account (CC BY 3.0), one folder a series. The pool
is the 43 patients the NBIA API lists with a PET series, each in a prone PET/CT study. A case's two series are the
'PET AC 3DWB' and the 'CTAC' of the patient's first PET/CT study by date, prone for all 43, one bed position over the
breasts on a GE Discovery STE, which share one frame of reference: SERIES pins those of the test and development
cases, first_study finds any patient's in the API's listing. In each case folder of OUT, all three on the PET's grid, as
../ACRIN6668_CTPET_Syn/prepare.py makes them (its prepare, with ../AutoPET_CTPET_Syn/prepare.py's suv_factor and
body):

- CT.nii.gz: the CT brought onto the PET's grid by a cubic B-spline, -1024 outside the CT, rounded to whole Hounsfield
  units; the scanner's padding around the reconstructed circle (-3024) is air first.
- SUV.nii.gz: the PET in body-weight SUV, the dose decayed from the injection to the start of the series; float32.
- mask.nii.gz: the body where the PET holds data: the CT above -500 HU and the air it encloses in the body (the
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
    "QIN-BREAST-01-0001": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.187762170363678903164381532672",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.438561612868232923853535902377"),
    "QIN-BREAST-01-0002": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.245292545027456643528399952072",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.297014427538501214651980614691"),
    "QIN-BREAST-01-0005": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.940089007416157274895057163719",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.948729182891632449557561100000"),
    "QIN-BREAST-01-0006": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.272345977664722369820544794103",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.197953452011738747354955682782"),
    "QIN-BREAST-01-0010": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.754050641544455874230765747403",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.202610710605020346632745674882"),
    "QIN-BREAST-01-0013": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.281198073566105566123176721255",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.152472644403923501472809135892"),
    "QIN-BREAST-01-0014": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.838809311881697318855748730905",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.785481320875257969765370517995"),
    "QIN-BREAST-01-0016": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.266057057909311856597614757238",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.149875701184879394926135944583"),
    "QIN-BREAST-01-0017": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.724082315865933561921011298765",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.311022826889569211375070576706"),
    "QIN-BREAST-01-0020": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.344190739340929712959389905800",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.187830048190639314906989025795"),
    "QIN-BREAST-01-0021": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.928800632205111347794304187550",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.151355718383148891963344340574"),
    "QIN-BREAST-01-0022": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.424182621911780361762924988665",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.217472890048560971281066511289"),
    "QIN-BREAST-01-0023": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.118590909329645892999196534053",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.603913160859397438340883206869"),
    "QIN-BREAST-01-0025": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.463661180213760923736248089592",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.204031393231074827287773554972"),
    "QIN-BREAST-01-0032": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.151703969445738074600711839414",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.177563865878724655710387737249"),
    "QIN-BREAST-01-0033": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.187097041242043986419900110458",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.181865526693317522193265852959"),
    "QIN-BREAST-01-0034": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.384007831633433010592229587094",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.122590809539816051753580470879"),
    "QIN-BREAST-01-0035": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.335500971827543105380940423898",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.241346071214464402972531506867"),
    "QIN-BREAST-01-0061": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.199109458999019398195584560252",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.316135394538222879897913945402"),
    "QIN-BREAST-01-0066": ("1.3.6.1.4.1.14519.5.2.1.8162.7003.296241786689790224635575019031",
                           "1.3.6.1.4.1.14519.5.2.1.8162.7003.714799611344861867831130031334"),
}


def first_study(patient: str) -> tuple[str, str]:
    """The patient's (PET, CT) series: the 'PET AC 3DWB' and the 'CTAC' of its first study by date that holds both."""
    studies = {}  # (date, study): {series description: series}
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=QIN-BREAST&PatientID={patient}&format=json", timeout=600) as response:
        for item in json.load(response):
            studies.setdefault((item["StudyDate"], item["StudyInstanceUID"]), {})[item.get("SeriesDescription")] = item["SeriesInstanceUID"]
    return next((s["PET AC 3DWB"], s["CTAC"]) for _, s in sorted(studies.items()) if "PET AC 3DWB" in s and "CTAC" in s)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        with urllib.request.urlopen(f"{TCIA}getSeries?Collection=QIN-BREAST&Modality=PT&format=json", timeout=600) as response:
            for item in json.load(response):
                (Path(sys.argv[2]) / item["PatientID"]).mkdir(parents=True, exist_ok=True)
        sys.exit()
    spec = importlib.util.spec_from_file_location("acrin_prepare", HERE.parent / "ACRIN6668_CTPET_Syn" / "prepare.py")
    acrin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acrin)
    info = json.loads((HERE / "dataset.json").read_text())
    acrin.prepare(SERIES, Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"], first_study)
