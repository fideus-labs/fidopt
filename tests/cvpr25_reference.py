"""The prompts of the CVPR 2025 challenge on interactive 3D segmentation (SEGFM3D), as its organizers' code draws them:
the reference fidopt/run/prompted.py is checked against.

Copied from github.com/JunMa11/CVPR-MedSegFMCompetition at 748e862d162e3e3ee8197bd4085b19bbbe0bb8a0:
- get_boxes.py, ``mask2D_to_bbox`` and ``mask3D_to_bbox``;
- CVPR25_iter_eval.py, ``sample_coord``, ``compute_edt`` (its CPU branch) and the body of the click loop, as
  ``click``.

Copyright the challenge's organizers, Apache License 2.0
(https://github.com/JunMa11/CVPR-MedSegFMCompetition/blob/main/LICENSE).

Changes: the random margin of a box is passed in instead of drawn from NumPy's global generator; the click loop's body
is a function of one class's masks.
"""
import cc3d
import numpy as np
from scipy.ndimage import distance_transform_edt


def mask2D_to_bbox(gt2D, bbox_shift):
    y_indices, x_indices = np.where(gt2D > 0)
    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    # add perturbation to bounding box coordinates
    H, W = gt2D.shape
    scale_y, scale_x = gt2D.shape
    bbox_shift_x = int(bbox_shift * scale_x/256)
    bbox_shift_y = int(bbox_shift * scale_y/256)
    x_min = max(0, x_min - bbox_shift_x)
    x_max = min(W-1, x_max + bbox_shift_x)
    y_min = max(0, y_min - bbox_shift_y)
    y_max = min(H-1, y_max + bbox_shift_y)
    boxes = np.array([x_min, y_min, x_max, y_max])
    return boxes


def mask3D_to_bbox(gt3D, bbox_shift):
    b_dict = {}
    z_indices, y_indices, x_indices = np.where(gt3D > 0)
    z_min, z_max = np.min(z_indices), np.max(z_indices)
    z_indices = np.unique(z_indices)
    # middle of z_indices
    z_middle = z_indices[len(z_indices)//2]

    D, H, W = gt3D.shape
    b_dict['z_min'] = z_min
    b_dict['z_max'] = z_max
    b_dict['z_mid'] = z_middle

    gt_mid = gt3D[z_middle]

    box_2d = mask2D_to_bbox(gt_mid, bbox_shift)
    x_min, y_min, x_max, y_max = box_2d
    b_dict['z_mid_x_min'] = x_min
    b_dict['z_mid_y_min'] = y_min
    b_dict['z_mid_x_max'] = x_max
    b_dict['z_mid_y_max'] = y_max
    return b_dict


def sample_coord(edt):
    # Find all coordinates with max EDT value
    np.random.seed(42)

    max_val = edt.max()
    max_coords = np.argwhere(edt == max_val)

    # Uniformly choose one of them
    chosen_index = max_coords[np.random.choice(len(max_coords))]

    center = tuple(chosen_index)
    return center


def compute_edt(error_component):
    # Get bounding box of the largest error component to limit computation
    coords = np.argwhere(error_component)
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0) + 1

    crop_shape = max_coords - min_coords

    # Compute padding (25% of crop size in each dimension)
    padding = np.maximum((crop_shape * 0.25).astype(int), 1)

    # Define new padded shape
    padded_shape = crop_shape + 2 * padding

    # Create new empty array with padding
    center_crop = np.zeros(padded_shape, dtype=np.uint8)

    # Fill center region with actual cropped data
    center_crop[
        padding[0]:padding[0] + crop_shape[0],
        padding[1]:padding[1] + crop_shape[1],
        padding[2]:padding[2] + crop_shape[2]
    ] = error_component[
        min_coords[0]:max_coords[0],
        min_coords[1]:max_coords[1],
        min_coords[2]:max_coords[2]
    ]

    edt = distance_transform_edt(center_crop)

    # Crop out the center (remove padding)
    dist_cropped = edt[
        padding[0]:padding[0] + crop_shape[0],
        padding[1]:padding[1] + crop_shape[1],
        padding[2]:padding[2] + crop_shape[2]
    ]

    # Create full-sized EDT result array and splat back
    dist_full = np.zeros_like(error_component, dtype=dist_cropped.dtype)
    dist_full[
        min_coords[0]:max_coords[0],
        min_coords[1]:max_coords[1],
        min_coords[2]:max_coords[2]
    ] = dist_cropped

    return dist_full


def click(segs_cls, gts_cls):
    """The click of one class: (center (z, y, x), 'fg' or 'bg'), or None when the mask is right."""
    error_mask = (segs_cls != gts_cls).astype(np.uint8)
    if np.sum(error_mask) > 0:
        errors = cc3d.connected_components(error_mask, connectivity=26)  # 26 for 3D connectivity

        # Calculate the sizes of connected error components
        component_sizes = np.bincount(errors.flat)

        # Ignore non-error regions
        component_sizes[0] = 0

        # Find the largest error component
        largest_component_error = np.argmax(component_sizes)

        # Find the voxel coordinates of the largest error component
        largest_component = (errors == largest_component_error)

        edt = compute_edt(largest_component)
        edt *= largest_component  # make sure correct voxels have a distance of 0
        if np.sum(edt) == 0:  # no valid voxels to sample
            edt = largest_component

        center = sample_coord(edt)

        if gts_cls[center] == 0:  # oversegmentation -> place background click
            return center, 'bg'
        return center, 'fg'
    return None
