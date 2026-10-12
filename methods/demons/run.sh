#!/bin/bash
# ITK's fast symmetric forces Demons, run as SimpleITK's own Demons notebook runs it (66_Registration_Demons.ipynb of
# InsightSoftwareConsortium/SimpleITK-Notebooks at 190ad08, Apache-2.0): 20 iterations, the displacement field smoothed
# with sigma 2, a pyramid shrunk by 4 and 2 and smoothed by 8 and 4 mm, then full resolution. Its two functions below are
# the notebook's, verbatim. Demons compares intensities: same modality only (method.json), and on MR the moving image's
# histogram is first matched to the fixed one's, as SimpleITK's Demons examples do (DemonsRegistration1/2 at 9b49b9c).
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz. Masks are accepted and ignored: the notebook uses none. A 2D pair runs the same code in 2D;
# Demons compares one value a pixel, so a colour or multiband image is registered as the mean of its components.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$@" <<'PY'
import os, sys
import numpy as np
import SimpleITK as sitk


def smooth_and_resample(image, shrink_factors, smoothing_sigmas):
    if np.isscalar(shrink_factors):
        shrink_factors = [shrink_factors] * image.GetDimension()
    if np.isscalar(smoothing_sigmas):
        smoothing_sigmas = [smoothing_sigmas] * image.GetDimension()
    smoothed_image = sitk.SmoothingRecursiveGaussian(image, smoothing_sigmas)
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [int(sz / float(sf) + 0.5) for sf, sz in zip(shrink_factors, original_size)]
    new_spacing = [((original_sz - 1) * original_spc) / (new_sz - 1)
                   for original_sz, original_spc, new_sz in zip(original_size, original_spacing, new_size)]
    return sitk.Resample(smoothed_image, new_size, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(), new_spacing,
                         image.GetDirection(), 0.0, image.GetPixelID())


def multiscale_demons(registration_algorithm, fixed_image, moving_image, initial_transform=None, shrink_factors=None,
                      smoothing_sigmas=None):
    def image_pair_generator(fixed_image, moving_image, shrink_factors, smoothing_sigmas):
        end_level = 0
        start_level = 0
        if shrink_factors is not None:
            end_level = len(shrink_factors)
        for level in range(start_level, end_level):
            f_image = smooth_and_resample(fixed_image, shrink_factors[level], smoothing_sigmas[level])
            m_image = smooth_and_resample(moving_image, shrink_factors[level], smoothing_sigmas[level])
            yield (f_image, m_image)
        yield (fixed_image, moving_image)

    if shrink_factors is not None:
        original_size = fixed_image.GetSize()
        original_spacing = fixed_image.GetSpacing()
        s_factors = [shrink_factors[0]] * len(original_size) if np.isscalar(shrink_factors[0]) else shrink_factors[0]
        df_size = [int(sz / float(sf) + 0.5) for sf, sz in zip(s_factors, original_size)]
        df_spacing = [((original_sz - 1) * original_spc) / (new_sz - 1)
                      for original_sz, original_spc, new_sz in zip(original_size, original_spacing, df_size)]
    else:
        df_size = fixed_image.GetSize()
        df_spacing = fixed_image.GetSpacing()
    if initial_transform:
        initial_displacement_field = sitk.TransformToDisplacementField(
            initial_transform, sitk.sitkVectorFloat64, df_size, fixed_image.GetOrigin(), df_spacing, fixed_image.GetDirection())
    else:
        initial_displacement_field = sitk.Image(df_size, sitk.sitkVectorFloat64, fixed_image.GetDimension())
        initial_displacement_field.SetSpacing(df_spacing)
        initial_displacement_field.SetOrigin(fixed_image.GetOrigin())
    for f_image, m_image in image_pair_generator(fixed_image, moving_image, shrink_factors, smoothing_sigmas):
        initial_displacement_field = sitk.Resample(initial_displacement_field, f_image)
        initial_displacement_field = registration_algorithm.Execute(f_image, m_image, initial_displacement_field)
    return sitk.DisplacementFieldTransform(initial_displacement_field)


fixed_path, moving_path, out, fixed_modality = sys.argv[1:5]
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "8")))
def scalar(path):  # the mean of the components of a colour or multiband image
    image = sitk.ReadImage(path)
    n = image.GetNumberOfComponentsPerPixel()
    return sitk.Cast(image, sitk.sitkFloat32) if n == 1 else sum(sitk.VectorIndexSelectionCast(image, c, sitk.sitkFloat32) for c in range(n)) / n
fixed, moving = scalar(fixed_path), scalar(moving_path)
# the notebook's two images share one grid; the moving image is brought onto the fixed grid as it is (no transform)
moving = sitk.Resample(moving, fixed, sitk.Transform(), sitk.sitkLinear, float(sitk.GetArrayViewFromImage(moving).min()))
if fixed_modality == "mr":  # SimpleITK's Demons examples, verbatim: Demons assumes equal intensities, MR breaks that
    matcher = sitk.HistogramMatchingImageFilter()
    matcher.SetNumberOfHistogramLevels(1024)
    matcher.SetNumberOfMatchPoints(7)
    matcher.ThresholdAtMeanIntensityOn()
    moving = matcher.Execute(moving, fixed)
demons_filter = sitk.FastSymmetricForcesDemonsRegistrationFilter()
demons_filter.SetNumberOfIterations(20)
demons_filter.SetSmoothDisplacementField(True)
demons_filter.SetStandardDeviations(2.0)
tx = multiscale_demons(registration_algorithm=demons_filter, fixed_image=fixed, moving_image=moving,
                       shrink_factors=[4, 2], smoothing_sigmas=[8, 4])
field = sitk.Cast(tx.GetDisplacementField(), sitk.sitkVectorFloat32)
field.CopyInformation(fixed)
sitk.WriteImage(field, f"{out}/DVF.nii.gz")
PY
