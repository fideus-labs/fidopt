"""NSCLC Radiogenomics, CT to PET: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2017.7hs46erv).

    python prepare.py RAW OUT [CASE ...]

RAW receives the CT and PET series from the NBIA API, which needs no account (CC BY 3.0), one folder a series; the
cases are the descriptor's test and development patients, or the ones named. SERIES names each case's two series: the
attenuation-corrected FDG PET of the patient's PET/CT study and the CT of that session, in the PET's frame of reference
(the descriptor says how the two were chosen). In each case folder of OUT, all three on the PET's grid, as
../ACRIN6668_CTPET_Syn/prepare.py makes them (its prepare, with ../AutoPET_CTPET_Syn/prepare.py's suv_factor and
body):

- CT.nii.gz: the CT brought onto the PET's grid by a cubic B-spline, -1024 outside the CT, rounded to whole Hounsfield
  units; the GE scanners' padding around the reconstructed circle (-3024) is air first.
- SUV.nii.gz: the PET in body-weight SUV, the dose decayed from the injection to the start of the series; float32.
- mask.nii.gz: the body where the PET holds data: the CT above -500 HU and the air it encloses in the body (the
  lungs and airways), opened by one voxel in the slice, its largest component, each slice's holes filled, minus the
  voxels where the PET reads exactly 0.

Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SERIES = {  # case: (PET series, CT series)
    "AMC-003": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.239170050903449705007919719283",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.171727643865200403165802871787"),
    "AMC-004": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.187013494438330655237478095957",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.234313194754914599857025967395"),
    "AMC-018": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.227954453627390815238913946420",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.716515264650716093313703627247"),
    "AMC-020": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.356150317072943880686737501954",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.121807847758637740676933030284"),
    "AMC-032": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.116400223021146568561486398873",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.322979914972386515674559418098"),
    "AMC-040": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.276250177897493307471045011630",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.168977800471406124548253247357"),
    "R01-082": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.986213465161220784538035479251",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.270817024366536520099029138148"),
    "R01-087": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.194646947721351662521879628594",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.273495800050667531448464697410"),
    "R01-093": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.204884611948428816419269906683",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.133664984480262659047625676012"),
    "R01-100": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.218875198716787760021326174673",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.225148828748016689400858143130"),
    "R01-108": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.620719060087224366404904242761",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.970855001107431893122576557239"),
    "R01-109": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.115971732974912567583399158576",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.255540701827020784985861614515"),
    "R01-117": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.236779937874319150737580161168",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.158716693309191781517159406976"),
    "R01-124": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.219294180100061956084126656068",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.327497370992062854827023938646"),
    "R01-126": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.242840707834073652097338889716",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.293988423748139109354592765133"),
    "R01-128": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.189671899364259952162151620357",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.222869597543467572454351398483"),
    "R01-129": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.199399371037269915665278753481",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.666020599801844751964896895551"),
    "R01-140": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.179895444730060384099103361798",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.126276390215220870077127604312"),
    "R01-160": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.161508741526955709462439192541",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.376594323251789726187566750591"),
    "R01-163": ("1.3.6.1.4.1.14519.5.2.1.4334.1501.533470006629680313306328278732",
                "1.3.6.1.4.1.14519.5.2.1.4334.1501.517339003271383715954790193394"),
}

if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("acrin_prepare", HERE.parent / "ACRIN6668_CTPET_Syn" / "prepare.py")
    acrin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acrin)
    info = json.loads((HERE / "dataset.json").read_text())
    acrin.prepare(SERIES, Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
