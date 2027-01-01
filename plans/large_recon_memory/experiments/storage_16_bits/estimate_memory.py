"""Estimate the GPU memory of one iteration if the large arrays are stored in fewer bits.

The script takes the package's estimate for the examples in Section 1 of plan.md and changes the sizes of the stored arrays.
It needs no GPU.  The results are estimates and not measurements.  See rounding.md.
"""
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import estimate_phase_memory as example

NUM_GPUS = 4
STEPS = ('subset delta forward projection', 'subset update direction')
# Size of each stored array, divided by its size today.  'forward assembly' is a second float32 copy of the projection of the
# update.  A loop over batches of views would not need it.
STORAGE = {
    'today': {},
    '16 bits': {'error sinogram': 1 / 2, 'weights': 1 / 2, 'flat recon': 1 / 2, 'hessian diagonal': 1 / 2,
                'delta sinogram': 1 / 2, 'forward assembly': 0},
    '16 bits, weights in 8 bits, Hessian at half resolution': {
        'error sinogram': 1 / 2, 'weights': 1 / 4, 'flat recon': 1 / 2, 'hessian diagonal': 1 / 16,
        'delta sinogram': 1 / 2, 'forward assembly': 0},
}


def main():
    devices = [torch.device(f'cuda:{index}') for index in range(NUM_GPUS)]
    for name, shapes in example.CASES.items():
        model = example.model_for(*shapes)
        weights = np.broadcast_to(np.ones(1, np.float32), shapes[0])
        phases = model._estimate_memory(devices=devices, workload='recon', kernel_order=None, weights=weights).phases
        for storage, factors in STORAGE.items():
            for phase in phases:
                if phase.name.startswith(STEPS) and ('granularity 4)' in phase.name or 'granularity 128)' in phase.name):
                    total = sum(factors.get(term, 1) * sizes[0] for term, sizes in phase.terms) / example.GIB
                    print(f'{name:12s}{storage:58s}{phase.name:52s}{total:7.1f}')


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    main()
