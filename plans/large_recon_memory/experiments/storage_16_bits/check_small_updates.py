"""Show that an error sinogram in 16 bits loses small updates, and that random rounding or 24 bits avoid this.

    python check_small_updates.py --folder out --cases float32 error=int16_short error=int16_short_random error=int24_short

The simulated scan is small, and ``recon`` converges quickly on it, so the late updates are much smaller than one step of a 16-bit
integer.  The case ``float32`` is today's ``recon``, and it must come first.  Each case prints its difference from it, for the same
random seed.  A case takes about one minute on two CPU threads.  See rounding.md for the results.
"""
import argparse
import os

import numpy as np
import torch

import run_rounding
from run_rounding import run_baseline, test_scans

SINOGRAM_SHAPE = (64, 32, 64)        # views, rows, channels
SHARPNESS = -2.0                     # a smoother image needs fewer iterations
MASK_ITERATIONS = 6                  # iterations of the image that gives the voxels of the object
COMPARE_AT = (5, 10, 20, 30, 40, 60, 80, 100, 120)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--folder', required=True, help='folder of the images')
    parser.add_argument('--cases', nargs='+', default=[run_rounding.TODAY, 'error=int16_short', 'error=int16_short_random'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.folder, exist_ok=True)
    model, sinogram, weights = test_scans.simulated_scan(SINOGRAM_SHAPE)
    model.configure_devices(num_devices=1)
    model.set_params(no_warning=True, sharpness=SHARPNESS)
    image, _ = model.recon(sinogram, weights=weights, max_iterations=MASK_ITERATIONS, stop_threshold_change_pct=0,
                           rng=np.random.default_rng(0), logfile_path=None, print_logs=False)
    mask = run_baseline.object_mask(image)
    for case in args.cases:
        for seed in args.seeds:
            record = run_rounding.run(model, sinogram, weights, case, seed, args.seeds[0], max(COMPARE_AT), image, mask,
                                      args.folder, COMPARE_AT)
            print(f'{case:28s} seed {seed}, difference after', ', '.join(
                f'{iteration}: {value:.6f}' for iteration, value in record['difference_from_today'].items()), flush=True)


if __name__ == '__main__':
    main()
