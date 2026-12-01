"""SAROS: one folder a CT, the image as the provider's script makes it and its body regions, from TCIA.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

SAROS (doi.org/10.25737/SZ96-ZG60) is an analysis result: label maps for 900 CT series that 28 TCIA collections
already held. Its page gives the label maps as one zip (91,193,563 bytes, md5 fe60a8c0f7616785111db3d93cf7b4e1; read
from RAW/labels.zip when it is there, else by HTTP ranges, the members asked for only), a table of the 900 series
(case, series UID, collection, patient, region, split) and one NBIA manifest a licence of the source images. The
images come from the NBIA API, a series at a time, without an account.

For each case:

- the CT is read from its DICOM series with SimpleITK and resampled along the body to slices 5 mm apart, exactly as
  the provider's download.py does (github.com/UMEssen/saros-dataset: linear interpolation, the pixel size, origin
  and direction kept, round(slices x spacing / 5) slices), since the labels were drawn on that grid and on no other
  (image.nii.gz, Hounsfield units as read). The script stops if the grid is not the label map's;
- body-regions.nii.gz gives labels.nii.gz, its 13 regions as they are, and ignore.nii.gz, 1 on the slices the provider
  set to 255: only every fifth slice was reviewed and corrected, with the first and the last, and the others carry no
  truth. Both are written on the image's header.

body-parts.nii.gz (torso, head, legs, arms: 809 of the 900 cases) is not used: a case holds one label map.

The pool, so that every image is under an open licence and none is held twice:
- only the series of the CC BY 3.0 and CC BY 4.0 manifests: 76 series of NSCLC-Radiomics and NSCLC-Radiomics-Genomics
  are CC BY-NC 3.0, and 174 of six head and neck collections are under NIH controlled access;
- no series of a collection another dataset of the corpus draws on without naming its patients: Anti-PD-1_Lung
  (AbdomenDIRQA), TCGA-LUAD and TCGA-LUSC (LungDIRQA), NSCLC Radiogenomics (MSD_Lung);
- no series of a patient the corpus holds: the 20 C4KC-KiTS patients of KiTSCT's test and development cases and the
  20 of AorticTreeCTA, the 43 Pancreas-CT patients of Gibson's labels (PancreasCT8), the 20 Soft-tissue-Sarcoma
  patients of SarcomaLimbMR, the patients of the test and development cases of LIDCNodules (LIDC-IDRI; 60 since 2026-10-19),
  CPTACPDALesions (CPTAC-PDA) and CPTACUCECLesions (CPTAC-UCEC), the 2 TCGA-LIHC patients of L2R_AbdomenMRCT, and
  the 20 ACRIN-NSCLC-FDG-PET patients of ACRIN6668_CTPET_Syn's test and development cases (added on 2026-10-19, with
  KiTSCT's 13 new cases);
- one series a patient, the first by case name (18 series are a patient's second or third);
- no case whose label map is off its image's grid (BROKEN).
The pool holds the provider's test split and its five folds: the test cases are what is left of its test split, the
development cases come from its folds; the provider put a patient's series in one split. RAW keeps the downloads.

Needs SimpleITK, numpy and requests.
"""
import csv
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip, tcia_series

SITE = "https://www.cancerimagingarchive.net/wp-content/uploads/"
LABELS = "SAROS-Collection-NIfTI-files-v2_03-70-2024"  # version 2: the zip, and the folder inside it
OPEN = ["SAROS_SourceImages_CCby30_9-12-2023.tcia", "SAROS_SourceImages_CCby40_9-12-2023.tcia"]
COLLECTIONS_IN_CORPUS = {"Anti-PD-1_Lung", "TCGA-LUAD", "TCGA-LUSC", "NSCLC Radiogenomics"}
KITS = [0, 4, 5, 18, 20, 34, 39, 57, 71, 83, 91, 97, 102, 123, 130, 132, 155, 164, 182, 185,  # KiTSCT
        16, 42, 43, 51, 65, 70, 119, 131, 148, 158, 160, 188, 190,  # KiTSCT, added on 2026-10-19
        8, 26, 29, 47, 73, 79, 88, 124, 151, 162, 165, 170, 171, 184, 186, 189, 194, 198, 203, 207]  # AorticTreeCTA
PANCREAS = [n for n in range(2, 49) if n not in (15, 23, 36, 37)]  # Gibson's 43, 0025 among them
SARCOMA = [1, 3, 4, 8, 11, 18, 23, 28, 31, 33, 35, 36, 38, 39, 40, 42, 43, 46, 48, 50]
LIDC = [170, 208, 209, 310, 334, 338, 427, 550, 580, 640, 659, 699, 704, 733, 790, 800, 815, 844, 850, 980]  # LIDCNodules
LIDC += [13, 16, 45, 88, 91, 111, 128, 172, 212, 254, 258, 317, 348, 392, 402, 434, 447, 457, 476, 480, 503, 529, 549, 582, 602, 633, 692, 702, 722, 727, 732, 756, 785, 836, 886, 917, 939, 966, 969, 993]  # LIDCNodules, added on 2026-10-19
CPTAC = ["C3L-00395", "C3L-01702", "C3L-02112", "C3L-02890", "C3L-03123", "C3L-03356", "C3L-03629", "C3L-03743",
         "C3L-04495", "C3L-04848", "C3L-04853", "C3L-05053", "C3L-05057", "C3L-05708", "C3L-05754", "C3L-06146",
         "C3N-00957", "C3N-01167", "C3N-02997", "C3N-02998", "C3L-00963", "C3L-01248", "C3N-00858", "C3N-01003",
         "C3N-01007", "C3N-01172", "C3N-01342", "C3N-01763", "C3N-01764", "C3N-01765", "C3N-01871", "C3N-01875",
         "C3N-01877", "C3N-01878", "C3N-01879", "C3N-02595", "C3N-02631", "C3N-02976", "C3N-02979", "C3N-03417"]  # CPTACPDALesions, then CPTACUCECLesions
ACRIN6668 = [16, 46, 102, 110, 115, 137, 139, 144, 145, 168, 171, 39, 87, 129, 91, 232, 33, 96, 192, 143, 128]  # ACRIN6668_CTPET_Syn
LUNGPETCTDX = ["A0164", "A0179", "A0190", "A0193", "A0220", "A0231", "A0258", "A0263", "G0037", "G0057",
               "B0034", "G0041", "G0035", "G0053", "A0178", "G0033", "A0202", "G0050", "A0222", "A0251"]  # LungPETCTDx_CTPET_Syn
PATIENTS_IN_CORPUS = {*(f"KiTS-{n:05d}" for n in KITS), *(f"ACRIN-NSCLC-FDG-PET-{n:03d}" for n in ACRIN6668), *(f"PANCREAS_{n:04d}" for n in PANCREAS),
                      *(f"STS_{n:03d}" for n in SARCOMA), *(f"LIDC-IDRI-{n:04d}" for n in LIDC), *CPTAC,
                      *(f"Lung_Dx-{n}" for n in LUNGPETCTDX), "TCGA-DD-A1EI", "TCGA-DD-A4NJ"}


BROKEN = {"case_647": "its label map is not on its image's grid (found 2026-10-19, when the test set took the whole test split)"}


def read(name: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(SITE + name, headers={"User-Agent": "prepare.py"}), timeout=600) as reply:
        return reply.read().decode("utf-8-sig")


def pool() -> dict[str, dict]:
    """The cases of the pool by name, each the row of the provider's table."""
    allowed = {line.strip() for name in OPEN for line in read(name).splitlines() if line[:1].isdigit()}
    cases, patients = {}, set()
    for row in sorted(csv.DictReader(io.StringIO(read("Segmentation-Info_09-29-2023.csv"))), key=lambda row: row["id"]):
        if (row["tcia_series_instance_uid"] in allowed and row["tcia_collection"] not in COLLECTIONS_IN_CORPUS and row["id"] not in BROKEN
                and row["tcia_case_id"] not in PATIENTS_IN_CORPUS | patients):
            patients.add(row["tcia_case_id"])
            cases[row["id"]] = row
    return cases


def resampled(image: sitk.Image, thickness: float = 5.0) -> sitk.Image:
    """The provider's _resample_image_to_thickness (download.py), unchanged."""
    size, spacing = image.GetSize(), image.GetSpacing()
    return sitk.Resample(image, (size[0], size[1], round(size[2] * spacing[2] / thickness)), sitk.Transform(), sitk.sitkLinear,
                         image.GetOrigin(), (spacing[0], spacing[1], thickness), image.GetDirection())


def main() -> None:
    cases = pool()
    if sys.argv[1] == "--pool":
        for name in cases:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    archive = open_zip(raw / "labels.zip" if (raw / "labels.zip").exists() else f"{SITE}{LABELS}.zip")
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        if name not in cases:
            raise SystemExit(f"{name}: not a case of this dataset (--pool)")
        uid = cases[name]["tcia_series_instance_uid"]
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid))
        image = resampled(reader.Execute())
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "regions.nii.gz").write_bytes(archive.read(f"{LABELS}/{name}/body-regions.nii.gz"))
        regions = sitk.ReadImage(str(out / name / "regions.nii.gz"))
        (out / name / "regions.nii.gz").unlink()
        same = regions.GetSize() == image.GetSize() and all(
            np.allclose(get(regions), get(image), atol=1e-2) for get in (sitk.Image.GetSpacing, sitk.Image.GetOrigin, sitk.Image.GetDirection))
        if not same:
            raise SystemExit(f"{name}: the image's grid is not its label map's")
        array = sitk.GetArrayFromImage(regions).astype(np.uint8)
        sitk.WriteImage(image, str(out / name / "image.nii.gz"), True)
        for file, values in (("labels", np.where(array == 255, 0, array)), ("ignore", (array == 255).astype(np.uint8))):
            written = sitk.GetImageFromArray(values)
            written.CopyInformation(image)
            sitk.WriteImage(written, str(out / name / f"{file}.nii.gz"), True)
        print(name, image.GetSize(), flush=True)


if __name__ == "__main__":
    main()
