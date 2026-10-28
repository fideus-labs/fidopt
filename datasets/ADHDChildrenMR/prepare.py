"""Prepare native pairs: python prepare.py RAW OUT [PAIR ...].
RAW holds sub-XX_T1w.nii.gz from OpenNeuro ds002424 ses-T1/anat/; a missing one is downloaded from the public S3
bucket (no account) at the URL in source_checksums.json, and every file must match its SHA-256 there.
Then run FASTSURFER/venv/bin/python labels.py FASTSURFER OUT PAIR ...
using FastSurfer v2.5.4 (setup instructions and pinned requirements in ../LUMIR/labels_setup.sh).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote


def prepare(raw, out, name, checksums):
    subjects = name.split('__')
    if len(subjects) != 2 or subjects[0] == subjects[1]:
        raise ValueError(f'Expected distinct subject IDs: {name}')
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in zip(('fixed', 'moving'), subjects):
        source = raw / f'{subject}_T1w.nii.gz'
        if not source.exists():
            raw.mkdir(parents=True, exist_ok=True)
            part = source.with_name(source.name + '.part')
            with Remote(checksums[subject]['url']) as remote, part.open('wb') as stream:
                shutil.copyfileobj(remote, stream, 1 << 20)
            with part.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != checksums[subject]['sha256']:
                    raise ValueError(f'Source checksum mismatch: {subject}')
            part.replace(source)
        with source.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != checksums[subject]['sha256']:
            raise ValueError(f'Source checksum mismatch: {subject}')
        image = sitk.ReadImage(str(source))
        if image.GetDimension() != 3 or not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
            raise ValueError(f'Invalid native volume: {subject}')
        shutil.copyfile(source, folder / f'{side}.nii.gz')
    print(name, flush=True)


if __name__ == '__main__':
    here = Path(__file__).parent
    info = json.loads((here / 'dataset.json').read_text())
    checksums = {row['id']: row for row in json.loads((here / 'source_checksums.json').read_text())}
    if sys.argv[2] == '--pool':
        print('\n'.join(sorted(info['cases'] + info['development'])))
    else:
        for name in sys.argv[3:] or info['cases'] + info['development']:
            if name not in info['cases'] + info['development']:
                raise ValueError(f'Pair outside the subject-disjoint selection: {name}')
            prepare(Path(sys.argv[1]), Path(sys.argv[2]), name, checksums)
