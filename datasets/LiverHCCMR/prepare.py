"""LiverHccSeg: one folder a patient, its arterial image and rater 1's labels, from the dataset's archive
(nifti_and_segms.zip of zenodo.org/records/8179129, version 1.1, 977,885,191 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a patient's TCGA ID; the pool is the archive's 17 patients but TCGA-DD-A4NJ, which L2R_AbdomenMRCT holds.
Of each case asked, art.nii.gz and the rater1_*.nii.gz masks are read out of the archive, zipfile checking each one's
CRC-32, into RAW/nifti_and_segms/<TCGA-ID>/<date>/. Images and masks are retained on their released grid. Tumours
override liver.
"""
import json
import re
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = 'https://zenodo.org/api/records/8179129/files/nifti_and_segms.zip/content'
SIZE = 977885191
LEFT_OUT = {'TCGA-DD-A4NJ'}  # L2R_AbdomenMRCT holds this patient


def prepare(raw, out, names):
    for name in names:
        files = list((raw / name).glob('*/art.nii.gz'))
        if len(files) != 1:
            raise ValueError(f'Expected one arterial scan: {name}')
        path = files[0]
        image = sitk.ReadImage(str(path))
        truth = np.zeros(sitk.GetArrayViewFromImage(image).shape, np.uint8)
        masks = [path.with_name('rater1_liver.nii.gz')] + sorted(path.parent.glob('rater1_tumor*.nii.gz'))
        for i, mask in enumerate(masks):
            label = sitk.ReadImage(str(mask))
            if label.GetSize() != image.GetSize():
                raise ValueError(f'Grid size mismatch: {mask}')
            for get in ('GetSpacing', 'GetOrigin', 'GetDirection'):
                if not np.allclose(getattr(label, get)(), getattr(image, get)(), rtol=0, atol=1e-5):
                    raise ValueError(f'Grid mismatch: {mask}, {get}')
            values = sitk.GetArrayFromImage(label)
            if set(np.unique(values)) != {0, 1}:
                raise ValueError(f'Expected a nonempty binary mask: {mask}')
            truth[values > 0] = 1 if i == 0 else 2
        labels = sitk.GetImageFromArray(truth)
        labels.CopyInformation(image)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / 'image.nii.gz'), True)
        sitk.WriteImage(labels, str(folder / 'labels.nii.gz'), True)
        print(name, image.GetSize(), dict(zip(*np.unique(truth, return_counts=True))), flush=True)


if __name__ == '__main__':
    archive = open_zip(URL)
    if archive.fp.raw.size != SIZE:
        raise SystemExit('nifti_and_segms.zip is not the archive pinned')
    members = [item for item in archive.namelist() if re.fullmatch(r'nifti_and_segms/TCGA-[^/]+/[^/]+/(art|rater1_\w+)\.nii\.gz', item)]
    if sys.argv[1] == '--pool':
        for name in {item.split('/')[1] for item in members} - LEFT_OUT:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw = Path(sys.argv[1])
    info = json.loads(Path(__file__).with_name('dataset.json').read_text())
    names = sys.argv[3:] or info['cases'] + info['development']
    for item in members:
        if item.split('/')[1] in names:
            archive.extract(item, raw)
    prepare(raw / 'nifti_and_segms', Path(sys.argv[2]), names)
