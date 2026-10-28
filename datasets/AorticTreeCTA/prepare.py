"""AVT aortic vessel tree: one folder a CT, from the provider's three archives (figshare item 14806362,
https://doi.org/10.6084/m9.figshare.14806362.v1):

    KiTS.zip      1,535,756,397 bytes, md5 caf0541b72905c4a1024fcc4074f47cc, ndownloader.figshare.com/files/30950821
    Rider.zip     3,898,076,191 bytes, md5 22ba524a5217f74e018dd0a5d75de4e4, ndownloader.figshare.com/files/30950914
    Dongyang.zip    875,513,674 bytes, md5 e77e5baf54bb8bf21e168bcf9ba11a99, ndownloader.figshare.com/files/30950971

    python prepare.py AVT OUT [CASE ...]    AVT holds the unpacked KiTS/, Rider/ and Dongyang/ folders, or some

Each CT <c> (K1 to K20, R1 to R18, D1 to D18) gives OUT/<c>/image.nrrd (<c>.nrrd) and OUT/<c>/labels.seg.nrrd
(<c>.seg.nrrd: the 3D Slicer segmentation, one segment, label 1, on the CT's grid), the label map copied byte for byte;
the pathology the provider writes in six folder names, "R1 (AD)" or "R6 (AAA)", stays out of the case's name. None is
dropped. The members of the cases drawn can be read from the zips by HTTP ranges, without the whole archives.

One change, the Hounsfield units: the KiTS and RIDER files hold them plus 1024, whatever their type (unsigned 16 bits
for 18 KiTS files, signed for K7 and the RIDER files), except K18, in Hounsfield units like the Dongyang files. Those
CTs are written back in Hounsfield units, 16 bits signed; the others are copied byte for byte. Checked against TCIA:
one slice of each of the 16 CTs that were built or looked odd (K1, K2, K7, K8, K10, K12-K15, K18, R1, R5, R12, R13,
R17, R18) equals its DICOM slice in Hounsfield units after that shift (none for K18), voxel for voxel; the other files
show the same minimum (0 for the unsigned KiTS files, -2000 for RIDER: TCIA's padding of -1024 and -3024 HU, plus 1024).

Where the CTs come from, each matched to one CT series on TCIA by its slice count, pixel spacing and origin (a dataset
built later from these collections leaves these patients out, so that no image is held twice):
    KiTS19 training set, C4KC-KiTS on TCIA (patient KiTS-00nnn is KiTS19's case_00nnn): K1 00151, K2 00203, K3 00165,
    K4 00170, K5 00026, K6 00198, K7 00124, K8 00008, K9 00184, K10 00189, K11 00186, K12 00207, K13 00073, K14 00047,
    K15 00029, K16 00171, K17 00079, K18 00194, K19 00088, K20 00162.
    RIDER Lung PET-CT on TCIA (the provider's paper names RIDER Lung CT, whose series are all shorter): R1 2222309794,
    R2 6511693593, R3 3125203907, R4 1711411287, R5 2227749440, R6 2514734092, R7 4801820256, R8 3259879473 (1087 of
    its 1172 slices), R9 1739689988, R10 1006487867, R11 1127493146, R12 1165756761, R13 7394169074, R14 4878739335,
    R15 1940675042, R16 1284094278, R17 7363452790, R18 2112049538 (TCIA holds the same series again under
    2766484014), each RIDER-<number>.
"""
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

PLUS_1024 = {f"K{i}" for i in range(1, 21)} - {"K18"} | {f"R{i}" for i in range(1, 19)}

source, out = Path(sys.argv[1]), Path(sys.argv[2])
for path in sorted(source.glob("*/*/*.nrrd")):
    case = path.name.removesuffix(".nrrd")
    if case.endswith(".seg") or sys.argv[3:] and case not in sys.argv[3:]:
        continue
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    if case in PLUS_1024:
        sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkInt16) - 1024, str(folder / "image.nrrd"), True)
    else:
        shutil.copyfile(path, folder / "image.nrrd")
    shutil.copyfile(path.with_name(f"{case}.seg.nrrd"), folder / "labels.seg.nrrd")
    print(case, flush=True)
