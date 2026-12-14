"""grow.py SOURCE OUT AXES|padN: SOURCE (an OME-Zarr store, read as fidopt's runner reads it, or an image file) grown twice
along each numpy axis in AXES (0 = the stored slices, 1 and 2 = the plane; "s" = the one along the body's long axis,
which KonfAI sweeps after Canonical, whatever the direction): the volume and its mirror end to end, same spacing,
origin and direction, written to OUT. AXES "padN" (or "pads"): slices of air along N instead of the mirror."""
import sys

import numpy as np
import SimpleITK as sitk
import torch
from fidopt import store
from konfai.data.transform.shape import Canonical

source, out, how = sys.argv[1], sys.argv[2], sys.argv[3]
pad = how.startswith("pad")  # padN: the volume and as many slices of its minimum (air) along N, no second anatomy
image = store.read(source)
direction = torch.tensor(image.GetDirection(), dtype=torch.double).reshape(3, 3)
# the input axis Canonical reads into its first array axis (S), by its own choice, an oblique case's too
long_axis = Canonical._nearest_remap(direction.inverse() @ Canonical().canonical_direction)[0][0]
axes = [long_axis if a == "s" else int(a) for a in ([how[3:]] if pad else how.split(","))]
array = sitk.GetArrayFromImage(image)
for axis in axes:
    array = np.concatenate([array, np.full_like(array, array.min()) if pad else np.flip(array, axis)], axis)
grown = sitk.GetImageFromArray(array, isVector=image.GetNumberOfComponentsPerPixel() > 1)
grown.SetSpacing(image.GetSpacing())
grown.SetOrigin(image.GetOrigin())
grown.SetDirection(image.GetDirection())
sitk.WriteImage(grown, out)
assert grown.GetSize()[2 - axes[0]] == 2 * image.GetSize()[2 - axes[0]]
print(out, image.GetSize(), "->", grown.GetSize(), image.GetSpacing(), image.GetPixelIDTypeAsString())
