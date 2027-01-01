"""Estimate the GPU memory of each step of a large cone-beam reconstruction, with and without small subset counts.

The script needs no GPU.  It uses a private function of mbirtorch, so it can fail with other versions of the package.
See estimate_phase_memory.md for the command and the results.
"""
import warnings

import numpy as np
import torch

import mbirtorch
from mbirtorch.resources import _gpu_projection_functions

GIB = 2 ** 30
FAN_RATIO = 0.10                  # half of the detector width, divided by the distance from source to detector
NUM_ITERATIONS = 15
INDEX_OF_128_SUBSETS = 7          # position of 128 in the package's list of subset counts
CASES = {
    'padded': ((1601, 3048, 3048), (3048, 3048, 3048)),
    'not padded': ((1601, 2032, 2032), (3048, 3048, 2032)),
}


def model_for(sinogram_shape, recon_shape):
    """Return a cone-beam model whose memory estimate uses the projection functions for a GPU."""
    iso_dist = sinogram_shape[2] / 4 / FAN_RATIO
    angles = np.linspace(0, 2 * np.pi, sinogram_shape[0], endpoint=False)
    model = mbirtorch.ConeBeamModel(sinogram_shape, angles, source_detector_dist=2 * iso_dist, source_iso_dist=iso_dist)
    model.set_params(no_warning=True, verbose=0)
    model.set_params(recon_shape=recon_shape)
    functions = _gpu_projection_functions(model)
    model._view_batch_bodies = lambda: functions
    return model


def largest(phases):
    """Return the largest memory per GPU in GiB, and the name of its phase."""
    return max((max(phase.per_device) / GIB, phase.name) for phase in phases)


def report(name, sinogram_shape, recon_shape, num_gpus):
    """Print the size of the four arrays and the largest steps before and during the iterations."""
    model = model_for(sinogram_shape, recon_shape)
    weights = np.broadcast_to(np.ones(1, np.float32), sinogram_shape)
    devices = [torch.device(f'cuda:{index}') for index in range(num_gpus)]
    arrays = 2 * 4 * (np.prod(sinogram_shape) + np.prod(recon_shape)) / GIB
    print(f'{name}, {num_gpus} GPU(s): four arrays {arrays:.1f} GiB, {arrays / num_gpus:.1f} per GPU')
    fixed = {'partition_sequence': np.full(NUM_ITERATIONS, INDEX_OF_128_SUBSETS)}
    for label, options in (('default schedule', {}), ('128 subsets only', fixed)):
        estimate = model._estimate_memory(devices=devices, workload='recon', kernel_order=None, weights=weights, **options)
        before = [phase for phase in estimate.phases if 'subset' not in phase.name]
        during = [phase for phase in estimate.phases if 'subset' in phase.name]
        print(f'  {label}: before the iterations {largest(before)[0]:.1f}, during the iterations {largest(during)[0]:.1f}')


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    for num_gpus in (4, 1):
        for name, shapes in CASES.items():
            report(name, *shapes, num_gpus)
