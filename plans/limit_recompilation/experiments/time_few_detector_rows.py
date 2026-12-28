"""Time the parallel beam back projection on a CPU for few detector rows.

mbirtorch has two functions for this projection.  One is compiled by torch, and the other uses
embedding_bag.  The constant PARALLEL_BACK_CPU_MIN_ROWS is the number of detector rows from which
mbirtorch uses embedding_bag.  This script times both functions for 1 to 32 rows.

Usage: python time_few_detector_rows.py [number of threads]
"""

import sys
import time

import numpy as np
import torch

import mbirtorch
import mbirtorch.parallel_beam as parallel_beam

NUM_VIEWS = 64
# Each case has a number of channels and the part of the pixels that one projection uses.
CASES = ((256, 1), (256, 16), (512, 1))
ROWS = (1, 2, 4, 8, 16, 32)
REPETITIONS = 5
# These values of PARALLEL_BACK_CPU_MIN_ROWS select one of the two functions for all sizes.
MIN_ROWS = {'compiled': 1000, 'embedding_bag': 1}


def time_back_projection(num_rows, num_channels, pixel_step):
    """This function returns the shortest time of one back projection in ms."""
    angles = np.linspace(0, np.pi, NUM_VIEWS, endpoint=False)
    model = mbirtorch.ParallelBeamModel((NUM_VIEWS, num_rows, num_channels), angles)
    model.configure_devices(devices=['cpu'])
    sinogram = torch.rand(NUM_VIEWS, num_rows, num_channels)
    pixels = torch.arange(0, num_channels ** 2, pixel_step)
    model.sparse_back_project(sinogram, pixels)         # The first call may compile.
    times = []
    for _ in range(REPETITIONS):
        start = time.perf_counter()
        model.sparse_back_project(sinogram, pixels)
        times.append(1000 * (time.perf_counter() - start))
    return min(times)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        torch.set_num_threads(int(sys.argv[1]))
    print(f'{torch.get_num_threads()} threads, torch {torch.__version__}')
    for num_channels, pixel_step in CASES:
        for num_rows in ROWS:
            times = {}
            for name, min_rows in MIN_ROWS.items():
                parallel_beam.PARALLEL_BACK_CPU_MIN_ROWS = min_rows
                times[name] = time_back_projection(num_rows, num_channels, pixel_step)
            ratio = 100 * times['embedding_bag'] / times['compiled']
            print(f'channels {num_channels}, 1/{pixel_step} of the pixels, rows {num_rows:2d}: '
                  f'compiled {times["compiled"]:7.1f} ms, '
                  f'embedding_bag {times["embedding_bag"]:7.1f} ms ({ratio:.0f}%)', flush=True)
