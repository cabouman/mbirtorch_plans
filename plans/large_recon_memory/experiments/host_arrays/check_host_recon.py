"""Compare ``recon`` with the prototype of host_recon.py on a small scan with the same random seed.

    python check_host_recon.py

The largest difference between the two images should be a rounding error.  See host_recon.md.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import test_scans
from host_recon import arrays_in_host_memory
import host_recon


def recon(model, sinogram, weights, iterations, host):
    """Return the image of ``recon``, or of the prototype if ``host`` is True, and its statistics."""
    options = dict(weights=weights, max_iterations=iterations, stop_threshold_change_pct=0, logfile_path=None,
                   print_logs=False, rng=np.random.default_rng(0))
    if not host:
        return model.recon(sinogram, **options)
    with arrays_in_host_memory(model):
        return model.recon(sinogram, **options)


def compare(name, result, expected):
    """Print the largest relative difference of two images, and the differences of their statistics."""
    (image, info), (expected_image, expected_info) = result, expected
    difference = np.abs(image - expected_image).max() / np.abs(expected_image).max()
    steps = [np.abs(np.subtract(info['recon_params'][key], expected_info['recon_params'][key])).max()
             for key in ('alpha_values', 'fm_rmse', 'stop_threshold_change_pct')
             if key in info['recon_params']]
    print(f'{name:60s} image {difference:.1e}   statistics {" ".join(f"{step:.1e}" for step in steps)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--size', type=int, default=48)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--devices', nargs='+', default=['cpu'])
    args = parser.parse_args()
    model, sinogram, weights = test_scans.simulated_scan((args.size,) * 3)
    run = lambda w, host: recon(model, sinogram, w, args.iterations, host)

    model.configure_devices(devices=args.devices[:1])
    expected = run(weights, False)
    one = run(weights, True)
    compare('one device, one batch for each subset', one, expected)
    compare('without weights', run(None, True), run(None, False))
    host_recon.SMALLEST_BATCH = 2 * args.size
    compare('several batches for each subset', run(weights, True), expected)
    if len(args.devices) > 1:
        model.configure_devices(devices=args.devices)
        compare('several devices, several batches, against one device', run(weights, True), one)
        host_recon.SMALLEST_BATCH = 8192
        compare('several devices, one batch, against one device', run(weights, True), one)
        compare('recon on several devices, against one device', run(weights, False), expected)


if __name__ == '__main__':
    main()
