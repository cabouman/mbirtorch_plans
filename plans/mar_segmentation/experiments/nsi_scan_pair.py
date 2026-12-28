"""Prepare the two NSI scans of the artifact phantom JB-033 for the comparison of segmentations.

The phantom is a plastic part with four pockets.  One scan has a metal part in each pocket, and
the other scan has empty pockets.  The scan without metal shows the plastic without metal
artifacts, and its empty pockets show where the metal of the other scan lies.  The phantom stands
at a different angle in the two scans, so the scans must be aligned.

Usage:
    python nsi_scan_pair.py load <folder of the scan with metal> <folder of the scan without
                                  metal> <work folder> <downsampling factor>
    python nsi_scan_pair.py reconstruct <work folder>
    python nsi_scan_pair.py align <work folder>

load computes both sinograms with mbirtorch's NSI loader, and saves them with the settings of the
cone beam models.  The downsampling factor is the size, in pixels, of the detector blocks that are
averaged.  A factor of 8 gives voxels of 0.29 mm.

reconstruct makes the direct reconstruction of the scan with metal and the MBIR reconstruction of
the scan without metal.

align finds the rigid motion between the two volumes and writes pair.npz.  This file holds the
scan without metal on the voxel grid of the scan with metal (reference), and the fraction of each
voxel that a pocket fills (pocket_fraction).

The other scripts of the measured comparison call load_pair and load_scan.
"""
import os
import pickle
import sys
import time

import numpy as np
from scipy import ndimage, optimize
from scipy.spatial.transform import Rotation

import mbirtorch as mt
import mbirtorch.preprocess as mtp
from mbirtorch.projectors import Projectors

# The limit on the temporary arrays of one projection call, in bytes.  The default of 2 GiB needs
# about 7 GB per process on a CPU.  The limit changes the memory and the speed, not the result.
Projectors.VIEW_BATCH_TRANSIENT_BUDGET_BYTES = 16 * 2 ** 20

# The scan with metal has 450 views and the scan without metal has 200 views, each over 360
# degrees.  Every third view of the first and every second view of the second are used.
VIEW_STEP = {'metal': 3, 'no_metal': 2}
# The number of detector pixels cropped from each side, and from the top and the bottom.
CROP = 96
# The settings of the plastic-metal demo of mbirtorch_applications (nsi/demo_plastic_metal.py).
SHARPNESS = 1.0
# The largest number of iterations of MBIR, which is that of three passes of 15 iterations.
MAX_ITERATIONS = 45
SEED = 0

# A voxel of the scan with metal above this multiple of the plastic attenuation holds metal.
METAL_LEVEL = 5.0
# The alignment uses the voxels within ALIGN_BAND voxels of the phantom that are farther than
# METAL_GAP voxels from metal.  It clips both volumes at CLIP_LEVEL times the plastic attenuation.
ALIGN_BAND = 6
METAL_GAP = 6
CLIP_LEVEL = 1.5
# The step of the search over rotations about the long axis of the phantom, in degrees.
SEARCH_STEP = 5
# The Gaussian blur, in voxels, and the grid step of the search and of each fit.
SEARCH_LEVEL = (2.0, 4)
FIT_LEVELS = [(2.0, 4), (1.0, 3), (0.5, 2)]


def load_scan(work, name):
    """This function returns the sinogram and the cone beam model of a scan.  ``name`` is 'metal'
    or 'no_metal'.  The negative values of the sinogram are set to zero, as in the demo."""
    with open(os.path.join(work, f'{name}.pkl'), 'rb') as f:
        sino, required, optional = pickle.load(f)
    model = mt.build_model(required, optional)
    model.set_params(sharpness=SHARPNESS, positivity_flag=True, verbose=1)
    return np.maximum(sino, 0.0), model


def load_pair(work):
    """This function returns the contents of pair.npz as a dict."""
    return dict(np.load(os.path.join(work, 'pair.npz')))


def save_sinograms(folders, work, downsample):
    """This function loads both scans and saves the sinograms and the model settings."""
    os.makedirs(work, exist_ok=True)
    for name, folder in folders.items():
        sino, required, optional = mtp.nsi._compute_sino_and_params(
            folder, downsample_factor=(downsample, downsample),
            subsample_view_factor=VIEW_STEP[name], crop_pixels_sides=CROP, crop_pixels_top=CROP,
            crop_pixels_bottom=CROP, verbose=0)
        with open(os.path.join(work, f'{name}.pkl'), 'wb') as f:
            pickle.dump((np.asarray(sino, dtype=np.float32), required, optional), f)
        print(name, 'sinogram', sino.shape)


def mbir(model, sino, weights, start=None):
    """This function returns the MBIR reconstruction of a sinogram.  It uses recon_split_sino,
    which recon_plastic_metal also uses for a cone beam scan.  The start image is the direct
    reconstruction if ``start`` is None."""
    np.random.seed(SEED)
    recon, _ = model.recon_split_sino(sino, weights=weights, init_recon=start,
                                      max_iterations=MAX_ITERATIONS, logfile_path=None)
    return np.asarray(recon, dtype=np.float32)


def reconstruct(work):
    """This function makes the two volumes that the alignment uses."""
    sino, model = load_scan(work, 'metal')
    np.save(os.path.join(work, 'metal_direct.npy'),
            np.asarray(model.recon_direct(sino), dtype=np.float32))
    sino, model = load_scan(work, 'no_metal')
    start = time.time()
    weights = mt.gen_weights(sino, weight_type='transmission_root')
    np.save(os.path.join(work, 'no_metal_mbir.npy'), mbir(model, sino, weights))
    print(f'MBIR of the scan without metal: {time.time() - start:.0f} s')


def plastic_value(volume):
    """This function returns the attenuation of the plastic, which is the most frequent value of
    the voxels above half of the 99th percentile."""
    values = volume[volume > 0.5 * np.percentile(volume, 99)]
    counts, edges = np.histogram(values, bins=200, range=(values.min(), np.percentile(values, 95)))
    k = int(np.argmax(counts))
    return float(0.5 * (edges[k] + edges[k + 1]))


def phantom_frame(volume, plastic):
    """This function returns the center of the phantom, the direction of its long axis, and its
    mask with all holes filled.  The axis points to higher slice numbers."""
    parts, _ = ndimage.label(volume > 0.5 * plastic)
    largest = 1 + int(np.argmax(np.bincount(parts.ravel())[1:]))
    mask = ndimage.binary_fill_holes(parts == largest)
    points = np.argwhere(mask).astype(np.float64)
    center = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - center).T))
    axis = vectors[:, -1]
    return center, axis * np.sign(axis[2]), mask


def moved_points(points, motion):
    """This function maps points of the scan with metal to the scan without metal.  ``motion``
    holds the rotation, the center of the phantom in both scans, and the shift."""
    turned = motion['rotation'].apply(points - motion['center_metal'])
    return turned + motion['center_no_metal'] + motion['shift']


def fit_motion(fixed, moving, points, motion):
    """This function improves a motion.  It minimizes a robust sum of the differences between the
    two volumes at ``points``, which are voxels of the fixed volume."""
    target = fixed[tuple(points.T)].astype(np.float64)

    def apply(p):
        return dict(motion, rotation=Rotation.from_rotvec(p[:3]) * motion['rotation'],
                    shift=motion['shift'] + p[3:])

    def difference(p):
        where = moved_points(points, apply(p))
        return ndimage.map_coordinates(moving, where.T, order=1, mode='nearest') - target

    # One radian moves the ends of the phantom by about 60 voxels, so it is scaled accordingly.
    fit = optimize.least_squares(difference, np.zeros(6), loss='soft_l1', f_scale=0.1,
                                 x_scale=[1 / 60] * 3 + [1] * 3)
    return apply(fit.x), fit.cost, difference(fit.x)


def align(work):
    """This function aligns the two volumes and writes pair.npz."""
    metal = np.load(os.path.join(work, 'metal_direct.npy'))
    empty = np.load(os.path.join(work, 'no_metal_mbir.npy'))
    plastic = plastic_value(empty)
    center_metal, axis_metal, solid = phantom_frame(metal, plastic)
    center_empty, axis_empty, _ = phantom_frame(empty, plastic)
    angle = np.degrees(np.arccos(axis_metal @ axis_empty))
    print(f'plastic attenuation {plastic:.5f} per mm; angle between the axes {angle:.1f} degrees')

    fixed = np.clip(metal / plastic, 0, CLIP_LEVEL)
    moving = np.clip(empty / plastic, 0, CLIP_LEVEL)
    near_metal = ndimage.binary_dilation(metal > METAL_LEVEL * plastic, iterations=METAL_GAP)
    usable = ndimage.binary_dilation(solid, iterations=ALIGN_BAND) & ~near_metal

    def level(blur, step):
        grid = np.zeros_like(usable)
        grid[::step, ::step, ::step] = True
        return (ndimage.gaussian_filter(fixed, blur), ndimage.gaussian_filter(moving, blur),
                np.argwhere(usable & grid))

    # The two axes give the tilt.  The rotation about the long axis is found by a search.
    normal = np.cross(axis_metal, axis_empty)
    tilt = Rotation.from_rotvec(normal / np.linalg.norm(normal) * np.radians(angle))
    fixed_blur, moving_blur, points = level(*SEARCH_LEVEL)
    trials = []
    for turn in np.arange(0, 360, SEARCH_STEP):
        motion = dict(rotation=Rotation.from_rotvec(axis_empty * np.radians(turn)) * tilt,
                      center_metal=center_metal, center_no_metal=center_empty, shift=np.zeros(3))
        where = moved_points(points, motion)
        values = ndimage.map_coordinates(moving_blur, where.T, order=1, mode='nearest')
        trials.append((float(np.mean(np.abs(values - fixed_blur[tuple(points.T)]))), turn, motion))
    trials.sort(key=lambda t: t[0])
    print('best rotations about the axis (mean difference, degrees):',
          [(round(t[0], 4), int(t[1])) for t in trials[:4]])
    motion = trials[0][2]
    for blur, step in FIT_LEVELS:
        fixed_blur, moving_blur, points = level(blur, step)
        motion, _, difference = fit_motion(fixed_blur, moving_blur, points, motion)
        print(f'blur {blur}: median difference {100 * np.median(np.abs(difference)):.2f}% of '
              f'plastic at {len(points)} voxels; rotation vector '
              f"{motion['rotation'].as_rotvec(degrees=True).round(3)} degrees, shift "
              f"{motion['shift'].round(3)} voxels")

    grid = np.stack(np.meshgrid(*[np.arange(n) for n in metal.shape], indexing='ij'), axis=-1)
    where = moved_points(grid.reshape(-1, 3), motion)
    reference = ndimage.map_coordinates(empty, where.T, order=1, mode='constant')
    reference = reference.reshape(metal.shape).astype(np.float32)

    # The pockets are the closed holes of the plastic that hold metal in the other scan.
    holes, count = ndimage.label(reference < 0.5 * plastic)
    metal_count = np.bincount(holes[metal > METAL_LEVEL * plastic], minlength=count + 1)
    size = np.bincount(holes.ravel(), minlength=count + 1)
    outside = holes[0, 0, 0]
    pockets = [k for k in range(1, count + 1) if k != outside and metal_count[k] > 0.5 * size[k]]
    print('pockets (voxels, voxels with metal):', [(int(size[k]), int(metal_count[k]))
                                                   for k in pockets])
    pocket_label = np.zeros(metal.shape, dtype=np.int8)
    pocket_fraction = np.zeros(metal.shape, dtype=np.float32)
    # The metal parts are numbered from the largest to the smallest.
    for number, k in enumerate(sorted(pockets, key=lambda k: -size[k]), start=1):
        pocket = holes == k
        # The voxels on the surface of a pocket are partly plastic.
        shell = ndimage.binary_dilation(pocket)
        pocket_fraction[shell] = np.clip(1 - reference[shell] / plastic, 0, 1)
        pocket_label[pocket] = number
    np.savez_compressed(os.path.join(work, 'pair.npz'), reference=reference,
                        pocket_fraction=pocket_fraction, pocket_label=pocket_label,
                        plastic=plastic, rotation=motion['rotation'].as_matrix(),
                        center_metal=motion['center_metal'],
                        center_no_metal=motion['center_no_metal'], shift=motion['shift'])


if __name__ == '__main__':
    step = sys.argv[1]
    if step == 'load':
        save_sinograms({'metal': sys.argv[2], 'no_metal': sys.argv[3]}, sys.argv[4],
                       int(sys.argv[5]))
    elif step == 'reconstruct':
        reconstruct(sys.argv[2])
    elif step == 'align':
        align(sys.argv[2])
    else:
        sys.exit(__doc__)
