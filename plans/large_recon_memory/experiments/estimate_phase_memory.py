"""Estimate the GPU memory of each step of a large cone-beam reconstruction.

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
STEPS = {                         # name of each step, and the phases of the estimate that belong to it
    'FDK': ('direct recon',),
    'scaling and error sinogram': ('initial', 'error sinogram', 'init recon scaling'),
    'Hessian diagonal': ('hessian',),
    'iterations': ('subset',),
    'statistics': ('per-iteration statistics',),
}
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


def largest(phases, prefixes=('',)):
    """Return the largest memory per GPU in GiB over the phases whose names start with one of the prefixes."""
    return max(max(phase.per_device) / GIB for phase in phases if phase.name.startswith(prefixes))


def report(name, sinogram_shape, recon_shape, num_gpus):
    """Print the size of the four arrays and the memory of each step of recon and of recon_fdk."""
    model = model_for(sinogram_shape, recon_shape)
    weights = np.broadcast_to(np.ones(1, np.float32), sinogram_shape)
    devices = [torch.device(f'cuda:{index}') for index in range(num_gpus)]
    arrays = 2 * 4 * (np.prod(sinogram_shape) + np.prod(recon_shape)) / GIB
    print(f'{name}, {num_gpus} GPU(s), GiB per GPU')
    print(f'  {"the four arrays":32s}{arrays / num_gpus:8.1f}')

    def phases(workload='recon', **options):
        return model._estimate_memory(devices=devices, workload=workload, kernel_order=None, **options).phases

    default = phases(weights=weights)
    for step, prefixes in STEPS.items():
        print(f'  {step:32s}{largest(default, prefixes):8.1f}')
    only_128 = phases(weights=weights, partition_sequence=np.full(NUM_ITERATIONS, INDEX_OF_128_SUBSETS))
    print(f'  {"iterations, 128 subsets only":32s}{largest(only_128, STEPS["iterations"]):8.1f}')
    print(f'  {"recon_fdk as a separate call":32s}{largest(phases("direct")):8.1f}')


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    for num_gpus in (4, 1):
        for name, shapes in CASES.items():
            report(name, *shapes, num_gpus)
