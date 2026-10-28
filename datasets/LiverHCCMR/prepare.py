"""Prepare the arterial images and rater-1 labels from LiverHccSeg.
Usage: python prepare.py RAW/nifti_and_segms OUT [TCGA-ID ...]
Images and masks are retained on their released grid. Tumours override liver.
"""
import json
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk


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
    info = json.loads(Path(__file__).with_name('dataset.json').read_text())
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info['cases'] + info['development'])
