"""Estimate the GPU memory of the iterations of ``recon`` for each subset count.

    python estimate_subset_memory.py

The script needs no GPU.  It uses the two examples of ../estimate_phase_memory.py.  See run_starts.md for the results.
"""
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import estimate_phase_memory as examples

POSITIONS = {4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7}     # position of each subset count in the package's list


def main():
    for num_gpus in (4, 1):
        for name, (sinogram_shape, recon_shape) in examples.CASES.items():
            model = examples.model_for(sinogram_shape, recon_shape)
            weights = np.broadcast_to(np.ones(1, np.float32), sinogram_shape)
            devices = [torch.device(f'cuda:{index}') for index in range(num_gpus)]
            print(f'{name}, {num_gpus} GPU(s), GiB per GPU')
            for subsets, position in POSITIONS.items():
                estimate = model._estimate_memory(devices=devices, workload='recon', kernel_order=None, weights=weights,
                                                  partition_sequence=np.full(examples.NUM_ITERATIONS, position))
                print(f'  {subsets:4d} subsets{examples.largest(estimate.phases, examples.STEPS["iterations"]):8.1f}')


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    main()
