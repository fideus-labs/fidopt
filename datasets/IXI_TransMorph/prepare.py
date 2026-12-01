"""IXI, TransMorph's atlas-to-subject release: one folder a subject, from IXI_data.zip (1,541,951,071 bytes, on Google
Drive, no account, linked from TransMorph's IXI/TransMorph_on_IXI.md), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive holds the atlas (IXI_data/atlas.pkl) and 576 subjects, IXI_data/<Train|Val|Test>/subject_<N>.pkl. The pool
is the subjects of the three splits less the 76 selection.json leaves out (IXI_T2PD's, and those whose IXI identity is
unknown): 500. Only the members asked for are downloaded, nothing to RAW; zipfile checks each one's CRC, and a file
source_checksums.json lists must match its size and SHA-256. Only NumPy numeric arrays may be unpickled."""
import io,pickle,json,hashlib,re,sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL,SIZE='https://drive.usercontent.google.com/download?id=1-VQewCVNj5eTtc3eQGhTM2yXBQmgm8Ol&export=download&confirm=t',1541951071

class RestrictedUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  allowed={('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype}
  if (module,name) not in allowed:raise pickle.UnpicklingError(f'Disallowed global {module}.{name}')
  return allowed[module,name]
 def persistent_load(self,pid):raise pickle.UnpicklingError('Persistent references are forbidden')

def load(data,expected):
 if expected and (len(data)!=expected['bytes'] or hashlib.sha256(data).hexdigest()!=expected['sha256']):raise ValueError('Source checksum mismatch: '+expected['file'])
 pair=RestrictedUnpickler(io.BytesIO(data)).load()
 if not isinstance(pair,(tuple,list)) or len(pair)!=2:raise ValueError('Expected image/labels pair')
 im,lab=pair
 for a in pair:
  if type(a) is not np.ndarray or a.shape!=(160,192,224) or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():raise ValueError('Unexpected nonnumeric or malformed array')
 if im.min()<0 or im.max()>1 or lab.min()<0 or lab.max()>255 or not np.array_equal(lab,np.rint(lab)):raise ValueError('Unexpected image range or fractional labels')
 # Preserve released array ordering. SimpleITK names the NumPy axes z,y,x.
 return sitk.GetImageFromArray(im.astype('float32')),sitk.GetImageFromArray(lab.astype('uint16'))

if __name__=='__main__':
 here=Path(__file__).parent;d=json.loads((here/'dataset.json').read_text());selection=json.loads((here/'selection.json').read_text())
 archive=open_zip(URL)
 if archive.fp.raw.size!=SIZE:raise SystemExit('IXI_data.zip is not the archive pinned')
 left_out={k.split('/')[1] for k in [*selection['excluded'],*selection['unknown']]}
 members={m[2]:m[0] for m in (re.fullmatch(r'IXI_data/(Train|Val|Test)/(subject_\d+)\.pkl',n) for n in archive.namelist()) if m and m[2] not in left_out}
 if sys.argv[1]=='--pool':
  for c in members:(Path(sys.argv[2])/c).mkdir(parents=True,exist_ok=True)
  raise SystemExit
 out=Path(sys.argv[2]);checks={x['file']:x for x in json.loads((here/'source_checksums.json').read_text())};fixed=load(archive.read('IXI_data/atlas.pkl'),checks['atlas.pkl'])
 for c in sys.argv[3:] or d['cases']+d['development']:
  if c not in members:raise ValueError('Not a subject of the pool: '+c)
  moving=load(archive.read(members[c]),checks.get(f'{c}.pkl'));folder=out/c;folder.mkdir(parents=True,exist_ok=True)
  for side,pair in [('fixed',fixed),('moving',moving)]:
   for suffix,image in zip(['','_labels'],pair):sitk.WriteImage(image,str(folder/f'{side}{suffix}.nii.gz'),True)
  print(c,flush=True)
