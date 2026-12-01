"""Liver lesions, curated MRI subset: one folder a scan, from TotalSegmentator's liver_lesions_mr training set
(Dataset589_liver_lesions_mr.zip of zenodo.org/records/20272348, 20,465,026,976 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the explicitly curated MRI allowlist, confirmed_mri.json, is eligible: the pool is its 299 scans, of the archive's
750 (dataset.json says how they were chosen). The image and label map of each case asked are read out of the archive
into RAW/imagesTr and RAW/labelsTr, zipfile checking each one's CRC-32; hashes pin the selected source files.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = 'https://zenodo.org/api/records/20272348/files/Dataset589_liver_lesions_mr.zip/content'
SIZE = 20465026976


def eligible(path):
    try:
        image = sitk.ReadImage(str(path))
    except RuntimeError:
        return False
    a = sitk.GetArrayViewFromImage(image)
    return set(np.unique(a)) <= {0, 1} and bool(np.any(a > 0))


def prepare(raw, out, name):
    image_path = raw / 'imagesTr' / f'{name}_0000.nii.gz'
    label_path = raw / 'labelsTr' / f'{name}.nii.gz'
    allow = json.loads(Path(__file__).with_name('confirmed_mri.json').read_text())
    if name not in allow:
        raise ValueError(f'Case is outside the curated MRI allowlist: {name}')
    for key, path in [('image', image_path), ('labels', label_path)]:
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != allow[name][key + '_sha256']:
            raise ValueError(f'Source checksum mismatch: {name}/{key}')
    image = sitk.ReadImage(str(image_path))
    labels = sitk.ReadImage(str(label_path))
    same = image.GetSize() == labels.GetSize() and np.allclose(image.GetOrigin(), labels.GetOrigin(), atol=1e-3) and \
        np.allclose(image.GetSpacing(), labels.GetSpacing(), atol=1e-3) and np.allclose(image.GetDirection(), labels.GetDirection(), atol=1e-4)
    if image.GetDimension() != 3 or not same:  # to a thousandth of a mm: some masks' origin is a float rounding off
        raise ValueError(f'Image and mask must share a 3D grid: {name}')
    if not eligible(label_path) or not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError(f'Invalid image or empty/nonbinary mask: {name}')
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(image_path, folder / 'image.nii.gz')
    shutil.copyfile(label_path, folder / 'labels.nii.gz')
    print(name, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--pool':
        for name in json.loads(Path(__file__).with_name('confirmed_mri.json').read_text()):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        raw = Path(sys.argv[1])
        archive = open_zip(URL)
        if archive.fp.raw.size != SIZE:
            raise SystemExit('Dataset589_liver_lesions_mr.zip is not the archive pinned')
        info = json.loads(Path(__file__).with_name('dataset.json').read_text())
        for name in sys.argv[3:] or info['cases'] + info['development']:
            for member in (f'imagesTr/{name}_0000.nii.gz', f'labelsTr/{name}.nii.gz'):
                archive.extract(member, raw)
            prepare(raw, Path(sys.argv[2]), name)
