"""ADHDChildrenMR: one folder a pair of native T1-weighted scans of two children, from OpenNeuro ds002424 (ses-T1).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds sub-XX_T1w.nii.gz from OpenNeuro ds002424 ses-T1/anat/; a missing one is downloaded from the public S3
bucket (no account) at the URL in source_checksums.json, and every file must match its SHA-256 there. The pool comes
from the provider's participants.tsv (pinned by its SHA-256): its 35 subjects with ADHD_diagnosis 1 in the order of
sha256("2026:ADHDChildrenMR:subjects:<id>"), paired two by two (the last one unpaired), then the first six of its 44
controls in the order of sha256("2026:ADHDChildrenMR:controls:<id>"), paired the same way.
Then run FASTSURFER/venv/bin/python labels.py FASTSURFER OUT PAIR ...
using FastSurfer v2.5.4 (setup instructions and pinned requirements in ../LUMIR/labels_setup.sh).
"""
import csv
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, _session

PARTICIPANTS = ('https://s3.amazonaws.com/openneuro.org/ds002424/participants.tsv',
                '0ebb4dff7b0bfc926eab5e6c83a6d3e1509efa756a14829c7be53c3e6c404bc8')


def pairs(subjects, salt):
    order = sorted(subjects, key=lambda subject: hashlib.sha256(f'{salt}:{subject}'.encode()).hexdigest())
    return [f'{a}__{b}' for a, b in zip(order[::2], order[1::2])]


def pool():
    data = _session().get(PARTICIPANTS[0], timeout=300).content
    if hashlib.sha256(data).hexdigest() != PARTICIPANTS[1]:
        raise ValueError('participants.tsv is not the file pinned')
    rows = list(csv.DictReader(io.StringIO(data.decode()), delimiter='\t'))
    diagnosed, controls = ([row['participant_id'] for row in rows if row['ADHD_diagnosis'] == d] for d in ('1', '0'))
    return pairs(diagnosed, '2026:ADHDChildrenMR:subjects') + pairs(controls, '2026:ADHDChildrenMR:controls')[:3]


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
    if sys.argv[1] == '--pool':
        for name in pool():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        for name in sys.argv[3:] or info['cases'] + info['development']:
            if name not in info['cases'] + info['development']:
                raise ValueError(f'Pair outside the subject-disjoint selection: {name}')
            prepare(Path(sys.argv[1]), Path(sys.argv[2]), name, checksums)
