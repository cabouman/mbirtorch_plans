"""Read the parallel-beam scan of run_starts.md and its converged references.

The scan and the references come from the runs of November 2026 for the conference paper on MBIRTorch.  This module has the same two
functions as ../test_scans.py, which does not hold a parallel-beam scan.
"""
import os

import h5py
import numpy as np

import mbirtorch

SCANS = {'parallel_657': 2, 'parallel_1313': 1}        # each scan uses every n-th view of the file; the value is n
REFERENCES = {'parallel_657': 'v657/reference.h5', 'parallel_1313': 'v1313/reference.h5'}
MASK = 'mask_oct1313.h5'
LARGEST_RADIUS = 600           # the error counts voxels up to this distance from the axis, in voxels
REGULARIZATION = {'sigma_y': 0.024596840143203735, 'sigma_x': 0.0004295704420655966}       # the values of the references


def load(name, source, folder=None):
    """Return the model, the sinogram, and the weights.  ``source`` is the HDF5 file of the sinogram."""
    views = slice(None, None, SCANS[name])
    with h5py.File(source, 'r') as file:
        sinogram, weights = (np.ascontiguousarray(file[key][()][views], dtype=np.float32) for key in ('sino', 'weights'))
        angles = np.ascontiguousarray(file['angles'][()][views])
        attributes = {key: float(file.attrs[key]) for key in ('sharpness', 'det_channel_offset', 'ror_scale')}
    model = mbirtorch.ParallelBeamModel(sinogram.shape, angles)
    model.set_params(verbose=0, sharpness=attributes['sharpness'], det_channel_offset=attributes['det_channel_offset'])
    model.resize_recon_fov(row_scale=attributes['ror_scale'], col_scale=attributes['ror_scale'])
    model.set_params(no_warning=True, auto_regularize_flag=False, **REGULARIZATION)
    return model, sinogram, weights


def load_reference(name, folder):
    """Return the converged reconstruction and the mask for its error, as arrays in host memory."""
    with h5py.File(os.path.join(folder, REFERENCES[name]), 'r') as file:
        reference = file['mean'][()]
    with h5py.File(os.path.join(folder, MASK), 'r') as file:
        mask = file['mask'][()]
    rows, cols = (np.arange(n) - (n - 1) / 2 for n in reference.shape[:2])
    mask[rows[:, None] ** 2 + cols ** 2 > LARGEST_RADIUS ** 2] = 0
    return reference, mask
