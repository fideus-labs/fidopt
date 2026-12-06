"""OpenEar segmentation (zenodo.org/records/1473724, CC BY 4.0): one folder a specimen, ALPHA to THETA.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The deposit holds one zip a specimen (ALPHA.zip ... THETA.zip, 4 to 14 GB). Two members of each are read out of it by
HTTP range requests into RAW/NAME, when not there, and checked against source_checksums.json: the registered
full-specimen CBCT NRRD of 05_Registred_Slicer_Volumes (ALPHA uses its only CBCT) and
06_Segmentation/Segmentation.seg.nrrd. The pool is the seven specimens of source_checksums.json: BETA has no registered
CBCT in that release. The Slicer segmentation's component names, not their order, identify structures. Needs
SimpleITK, numpy and requests.
"""
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

DEPOSIT = 'https://zenodo.org/api/records/1473724/files/{}.zip/content'
MEMBERS = (r'05_Registred_Slicer_Volumes/CBCT_(Unembedded|UNEMBEDDED|UNEMBEDDED_Delta|Alpha)\.nrrd'
           r'|06_Segmentation/Segmentation\.seg\.nrrd')
PINNED = {f['file']: f['sha256'] for f in json.loads(Path(__file__).with_name('source_checksums.json').read_text())}

NAMES = {
    1: ('scalatympani',), 2: ('scalavestibuli',), 3: ('malleus',),
    4: ('incus',), 5: ('stapes',),
    6: ('cochleovestibularnerve', 'vestibucochlearnerve', 'vestibulcochlearnerve', 'vestibulocochlearnerve'),
    7: ('facialnerve',), 8: ('chorda', 'chordatympani'),
    9: ('tympanicdrum', 'tympanicmembrane'),
    10: ('outerearcanal', 'externalearcanal', 'outerauditorycanal', 'externalauditorycanal', 'eac'),
    11: ('bone',), 12: ('sinusdura', 'sinus'),
    13: ('carotis', 'carotisinterna', 'carotide'),
}
SINUS = 12  # read to be ignored, never scored


def fetch(raw, name):
    """RAW/NAME: the specimen's registered CBCT and segmentation, read out of its zip 16 MB a range request."""
    archive = open_zip(DEPOSIT.format(name))
    for member in archive.namelist():
        path = raw / name / member.rpartition('/')[2]
        if re.fullmatch(MEMBERS, member) and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part, digest = path.with_name(path.name + '.part'), hashlib.sha256()
            with archive.open(member) as source, open(part, 'wb') as file:
                while chunk := source.read(1 << 24):
                    digest.update(chunk), file.write(chunk)
            if digest.hexdigest() != PINNED[f'{name}/{path.name}']:
                raise ValueError(f'{name} {member}: the deposit changed')
            part.replace(path)


def image_path(raw, name):
    # Table 1 of the source paper: bone, sinus and carotid follow full-specimen CBCT.
    # The embedded specimen was physically trimmed, so its blank area is not background truth.
    candidates = list((raw / name).glob('CBCT*.nrrd'))
    selected = [p for p in candidates if 'unembedded' in p.name.lower()]
    if name == 'ALPHA':
        selected = [p for p in candidates if p.name == 'CBCT_Alpha.nrrd']
    if len(selected) != 1:
        raise ValueError(f'Expected registered full-specimen CBCT (ALPHA exception): {name}')
    return selected[0]


def components(path):
    """The Slicer segmentation's binary components as one bit each of a 16-bit image, read a slice at a time: DELTA's
    13 components at 62.6 µm are 18 GB as a vector image, 2.8 GB as bits."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    n, size = reader.GetNumberOfComponents(), reader.GetSize()
    names = [reader.GetMetaData(f'Segment{k}_Name') for k in range(n)]
    with open(path, 'rb') as f:
        header = f.read(1 << 16).split(b'\n\n', 1)[0].decode()
        assert n <= 16 and 'type: unsigned char' in header and 'encoding: gzip' in header and 'kinds: list domain domain domain' in header, path
        f.seek(len(header) + 2)
        stream, plane = gzip.GzipFile(fileobj=f), size[0] * size[1] * n
        bits = np.empty(size[::-1], np.uint16)
        for z in range(size[2]):
            chunk = np.frombuffer(stream.read(plane), np.uint8).reshape(size[1], size[0], n)
            if chunk.max() > 1:
                raise ValueError(f'Expected binary components: {path}')
            bits[z] = (chunk.astype(np.uint16) << np.arange(n, dtype=np.uint16)).sum(2)
    image = sitk.GetImageFromArray(bits)
    image.SetSpacing(reader.GetSpacing()), image.SetOrigin(reader.GetOrigin()), image.SetDirection(reader.GetDirection())
    return image, names


def prepare(raw, out, names):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    for name in names:
        fetch(raw, name)
        image = sitk.ReadImage(str(image_path(raw, name)))
        segments, source_names = components(raw / name / 'Segmentation.seg.nrrd')
        # ALPHA is on a slightly different lattice; DELTA labels have twice the CBCT resolution.
        # The released physical transforms are already in the headers: only sample the labels.
        box = sitk.Image(segments.GetSize(), sitk.sitkUInt8) + 1
        box.CopyInformation(segments)
        box = sitk.GetArrayFromImage(sitk.Resample(box, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
        bits = sitk.GetArrayFromImage(sitk.Resample(segments, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
        labels = np.zeros(box.shape, np.uint8)
        overlap = np.zeros(box.shape, bool)
        seen = set()
        counts = {}
        for k in range(len(source_names)):
            source = source_names[k]
            key = re.sub('[^a-z]', '', source.lower())
            ids = [i for i, aliases in NAMES.items() if key in aliases]
            if not ids:
                if key not in ('rw', 'duct'):
                    raise ValueError(f'Unmapped segment: {name}, {source}')
                continue
            value = ids[0]
            if value in seen:
                raise ValueError(f'Two segments for one structure: {name}, {source}')
            seen.add(value)
            mask = (bits >> k & 1) > 0
            overlap |= mask & (labels > 0)
            labels[mask] = value
            counts[value] = int(mask.sum())
        if seen != set(NAMES):
            raise ValueError(f'Missing structures: {name}, {set(NAMES) - seen}')
        # Ignored: voxels two structures claim, sinus_and_dura (a drawn volume over empty space, not scored),
        # and everything outside the provider's segmentation box, where nothing was labelled.
        ignore = overlap | (labels == SINUS) | ~box
        labels[ignore] = 0
        for value in seen - {SINUS}:
            if not np.any(labels == value):
                raise ValueError(f'Empty structure after exclusion: {name}, {value}')
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename, array in [('labels.nii.gz', labels), ('ignore.nii.gz', ignore.astype(np.uint8))]:
            written = sitk.GetImageFromArray(array)
            written.CopyInformation(image)
            sitk.WriteImage(written, str(folder / filename), True)
        sitk.WriteImage(image, str(folder / 'image.nii.gz'), True)
        print(name, 'overlap', int(overlap.sum()), 'sinus_and_dura', counts[SINUS], 'outside box', int((~box).sum()),
              'of', box.size, 'voxels', counts, flush=True)
        del segments, bits, image, labels, overlap, ignore, box, mask


if __name__ == '__main__':
    if sys.argv[1] == '--pool':
        for name in {file.split('/')[0] for file in PINNED}:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads(Path(__file__).with_name('dataset.json').read_text())
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info['cases'] + info['development'])
