"""Prepare the manually obtained BraTS-MEN training archive, Synapse syn51514055 version 3.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive needs a Synapse account and the challenge's data terms: download
ASNR-MICCAI-BraTS2023-MEN-Challenge-TrainingData.zip from https://www.synapse.org/Synapse:syn51514055 (version 3)
into RAW. Only the first examination of each patient is eligible: the pool is the archive's 944 patients, written
below (PATIENTS) and checked against its member list. The older FIX-V4 archive must not overwrite this later
training release.
Channels are T1, contrast-enhanced T1, T2 and FLAIR; released voxels and label IDs are retained.
Needs SimpleITK and numpy. Set TMPDIR to disk-backed scratch space for the temporary source files.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ARCHIVE = "ASNR-MICCAI-BraTS2023-MEN-Challenge-TrainingData.zip"
MD5 = "96de39aceab975e36b245034dc7f5b25"  # Synapse's contentMd5 of syn51514055 version 3
SEQUENCES = ("t1n", "t1c", "t2w", "t2f")
#: the training archive's patients, BraTS-MEN-<number>, as ranges of numbers; each enters by its first examination,
#: -000 but for those of FIRST
PATIENTS = """
4 8 10 12 16-18 20-28 31-34 37 40-43 45 47-48 52-54 56-57 59-62 65-67 69-71 73-78 81 83-88 90 93-94 96 101-106
108-114 119 122-123 125 129 131-133 136 138 140-141 144 146-147 150 152-157 159 161 163-170 172-179 181 183 187
191-192 194-196 198-200 202 204 206-210 212-213 215-217 219-221 223-227 229-233 235-239 243-247 253 255-256 258-260
263 266-271 276 278-279 281 284-286 288-290 293 298-299 302-308 311-313 315 318-322 324 326-327 330 332 334-336 338
341-342 344-346 349-354 356-359 362-364 366-367 369-372 375 378-383 385 387-390 393 396-406 408-410 412 414-421
423-426 428-429 431 433-435 437-438 440-441 443-446 451 455 457 459 461-462 465-468 470-472 474-476 478 481-482 484
487-488 490-493 495-498 501-506 508-512 514-518 520-521 523-525 527 529-530 532-535 540-542 544-545 547-549 551-555
557-559 561-564 566 571-576 578-580 583-584 587-590 594 596 598-599 601-604 606-616 618-623 625-634 636-641 643-646
648 650 653 655-656 658-659 662-674 676-677 681-691 693 696-698 702-706 708-709 711-714 717 719-722 725-726 728-731
734-735 737-739 741 743-748 750-752 754-755 757-759 762-766 768 770-774 776-777 779-782 786-790 792 794-795 797-798
804-805 807-811 813 817-821 823-826 828-829 831-833 835 837 840-844 846 848 851-852 854 857-859 861 868 873 875-880
883-887 889-891 894-899 902-907 909-911 913 916 918 920-925 927 929-930 932 935-936 940-942 945-948 950-951 954-955
957 959-960 962-967 970-971 973-974 977 981-985 987 989-991 993 996-997 999-1003 1005-1010 1012 1014-1018 1020-1021
1026 1028-1036 1038-1042 1044 1046-1048 1050-1055 1058-1063 1065-1067 1069-1071 1073-1081 1083 1085 1087-1090
1092-1096 1099-1105 1107-1108 1112-1114 1116-1119 1121-1124 1126-1130 1132 1134-1138 1140-1141 1143-1144 1147-1148
1151-1159 1161 1163-1173 1176 1178-1179 1181 1183-1185 1187 1189 1191-1192 1194 1198-1200 1202-1203 1205-1206 1208
1214-1216 1218 1220-1222 1224-1226 1229 1231 1233-1235 1237 1240-1242 1246-1247 1250 1252 1254 1256-1257 1259 1261
1264 1266 1268 1271-1272 1274-1275 1278-1285 1290-1292 1294 1296 1298 1300 1302-1303 1305-1310 1312 1314-1317
1320-1323 1326-1327 1329-1331 1333-1336 1338-1340 1342 1344-1345 1348-1351 1353-1355 1357 1359-1360 1362-1363
1365-1368 1370-1371 1375 1380 1382-1385 1388-1390 1392 1396 1399 1401 1403-1404 1407-1409 1411 1414 1416-1417
1419-1424 1426 1429-1435
"""
FIRST = {108: "004", 717: "003", 743: "001", 781: "005", 932: "003", 983: "006", 1003: "007", 1008: "009", 1198: "004",
         1246: "001"}
POOL = [f"BraTS-MEN-{n:05d}-{FIRST.get(n, '000')}"
        for part in PATIENTS.split() for a, _, b in [part.partition("-")] for n in range(int(a), int(b or a) + 1)]


def main(source: Path, output: str, cases: list[str]) -> None:
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("Expected the pinned version 3 BraTS-MEN training archive")
    with open_zip(source) as archive:
        files = {Path(n).name: n for n in archive.namelist() if n.endswith(".nii.gz")}
        exams = sorted(n.removesuffix("-seg.nii.gz") for n in files if n.endswith("-seg.nii.gz"))
        patients = {}
        for exam in exams:
            patients.setdefault(exam.rsplit("-", 1)[0], exam)
        pool = set(patients.values())
        if len(exams) != 1000 or pool != set(POOL):
            raise ValueError("Unexpected training examination or patient inventory")
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        cases = cases or info["cases"] + info["development"]
        if len(set(cases)) != len(cases) or set(cases) - pool:
            raise ValueError("Cases must be distinct first examinations from the patient pool")
        for case in cases:
            folder = Path(output) / case
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as temporary:
                paths = {}
                for sequence in (*SEQUENCES, "seg"):
                    paths[sequence] = Path(temporary) / f"{sequence}.nii.gz"
                    with archive.open(files[f"{case}-{sequence}.nii.gz"]) as stream, paths[sequence].open("wb") as out:
                        shutil.copyfileobj(stream, out)
                images = [sitk.ReadImage(str(paths[q])) for q in SEQUENCES]
                labels = sitk.ReadImage(str(paths["seg"]))
                if not all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images):
                    raise ValueError(f"{case}: channels and labels must share geometry and channel pixel type")
                values = set(np.unique(sitk.GetArrayViewFromImage(labels)).tolist())
                if not values <= {0, 1, 2, 3} or not values - {0}:
                    raise ValueError(f"{case}: unexpected or empty tumour labels: {values}")
                if not all(np.isfinite(sitk.GetArrayViewFromImage(i)).all() for i in images):
                    raise ValueError(f"{case}: non-finite image values")
                sitk.WriteImage(sitk.Compose(images), str(folder / "image.nii"))
                shutil.copyfile(paths["seg"], folder / "seg.nii.gz")
            print(case, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in POOL:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        main(Path(sys.argv[1]) / ARCHIVE, sys.argv[2], sys.argv[3:])
