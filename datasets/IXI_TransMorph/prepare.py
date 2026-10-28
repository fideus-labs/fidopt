"""python prepare.py RAW OUT [CASE ...]. RAW contains the selected subject_N.pkl and atlas.pkl files from IXI_data.zip. Source digests are mandatory; only NumPy numeric arrays may be unpickled."""
import io,pickle,json,hashlib,sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

class RestrictedUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  allowed={('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype}
  if (module,name) not in allowed:raise pickle.UnpicklingError(f'Disallowed global {module}.{name}')
  return allowed[module,name]
 def persistent_load(self,pid):raise pickle.UnpicklingError('Persistent references are forbidden')

def load(path,expected):
 if path.stat().st_size!=expected['bytes'] or hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=expected['sha256']:raise ValueError('Source checksum mismatch: '+str(path))
 pair=RestrictedUnpickler(io.BytesIO(path.read_bytes())).load()
 if not isinstance(pair,(tuple,list)) or len(pair)!=2:raise ValueError('Expected image/labels pair')
 im,lab=pair
 for a in pair:
  if type(a) is not np.ndarray or a.shape!=(160,192,224) or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():raise ValueError('Unexpected nonnumeric or malformed array')
 if im.min()<0 or im.max()>1 or lab.min()<0 or lab.max()>255 or not np.array_equal(lab,np.rint(lab)):raise ValueError('Unexpected image range or fractional labels')
 # Preserve released array ordering. SimpleITK names the NumPy axes z,y,x.
 return sitk.GetImageFromArray(im.astype('float32')),sitk.GetImageFromArray(lab.astype('uint16'))

if __name__=='__main__':
 here=Path(__file__).parent;d=json.loads((here/'dataset.json').read_text());raw=Path(sys.argv[1]);selection=json.loads((here/'selection.json').read_text())
 if sys.argv[2]=='--pool':print('\n'.join(selection['test_pool']));raise SystemExit
 out=Path(sys.argv[2]);checks={x['file']:x for x in json.loads((here/'source_checksums.json').read_text())};fixed=load(raw/'atlas.pkl',checks['atlas.pkl'])
 for c in sys.argv[3:] or d['cases']+d['development']:
  if c not in d['cases']+d['development']:raise ValueError('Unknown selected subject')
  moving=load(raw/f'{c}.pkl',checks[f'{c}.pkl']);folder=out/c;folder.mkdir(parents=True,exist_ok=True)
  for side,pair in [('fixed',fixed),('moving',moving)]:
   for suffix,image in zip(['','_labels'],pair):sitk.WriteImage(image,str(folder/f'{side}{suffix}.nii.gz'),True)
  print(c,flush=True)
