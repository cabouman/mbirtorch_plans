"""Run ``recon`` with one or more arrays rounded to a 16-bit format, and compare it with ``recon`` of today.

    python run_rounding.py small --folder out --seeds 0 1 2                                 # recon of today, which comes first
    python run_rounding.py small --folder out --seeds 0 --cases error=float16 recon=int16   # two cases
    python run_rounding.py small --folder out --cases error=int16,recon=int16               # one case with two arrays

``--folder`` must hold the reference that run_baseline.py makes.  For the scan with metal, this script makes the reference with
the option --make-reference.  See rounding.md for the cases and the results.
"""
import argparse
import functools
import json
import os
import sys
import time
from unittest import mock

import numpy as np
import torch

import mbirtorch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import measure
import run_baseline
import test_scans
from rounding import FORMATS, RoundedStorage

TODAY = 'float32'          # the name of the case without rounding
METAL_ATTENUATION = 10     # attenuation of the metal balls, divided by the largest attenuation of the phantom
METAL_RADIUS = 1 / 32      # radius of the balls, divided by the width of the volume
METAL_CENTERS = ((0.40, 0.40), (0.60, 0.55))      # row and column of the balls, divided by the width of the volume


def near_metal(shape, radius):
    """Return the voxels within ``radius`` voxels of the center of a metal ball.  The balls are in the middle slice."""
    grid = np.indices(shape)
    centers = [(row * shape[0], col * shape[1], shape[2] / 2) for row, col in METAL_CENTERS]
    return np.any([sum((axis - c) ** 2 for axis, c in zip(grid, center)) <= radius ** 2 for center in centers], axis=0)


def metal_scan(size):
    """Simulate the scan of test_scans.py with two metal balls in the phantom."""
    make_phantom = mbirtorch.gen_shepp_logan_3d

    def phantom_with_metal(shape, **options):
        phantom = make_phantom(shape, **options)
        phantom[near_metal(shape, METAL_RADIUS * shape[0])] = METAL_ATTENUATION * phantom.max()
        return phantom
    with mock.patch.object(mbirtorch, 'gen_shepp_logan_3d', phantom_with_metal):
        return test_scans.simulated_scan((size,) * 3)


def make_metal_reference(model, sinogram, weights, num_iterations, folder):
    """Write a converged reconstruction of the scan with metal.  Its mask does not hold the metal."""
    run_baseline.make_reference(model, sinogram, weights, num_iterations, folder)
    reference = np.load(os.path.join(folder, 'reference.npy'))
    reference[near_metal(reference.shape, 2 * METAL_RADIUS * reference.shape[0])] = 0
    np.save(os.path.join(folder, 'mask.npy'), run_baseline.object_mask(reference))


def parse_case(text):
    """Return the rounding function of each array from a text such as 'error=int16,hessian=coarse2'."""
    formats = {}
    for part in text.split(',') if text != TODAY else []:
        array, name = part.split('=')
        formats[array] = int(name.removeprefix('coarse')) if name.startswith('coarse') else FORMATS[name]
    return formats


def run(model, sinogram, weights, case, seed, first_seed, num_iterations, reference, mask, folder, compare_at):
    """Run one case with one seed, and return its errors and its differences from ``recon`` of today."""
    errors, differences = [], {}

    def after_iteration(original, error_sinogram, flat_recon, *args):
        result = original(error_sinogram, flat_recon, *args)
        errors.append(measure.relative_error(flat_recon, reference, mask))
        iteration = len(errors)
        if iteration in compare_at:
            path = os.path.join(folder, f'{TODAY}_seed%d_iteration{iteration}.npy')
            if case == TODAY:
                np.save(path % seed, flat_recon.tensors[0].reshape(reference.shape).cpu().numpy())
            # A case is compared with today's recon with the same seed.  Today's recon is compared with its first seed.
            other = path % (seed if case != TODAY else first_seed)
            differences[iteration] = measure.relative_error(flat_recon, np.load(other, mmap_mode='r'), mask)
        return result

    original = model._iteration_stats
    model._iteration_stats = functools.partial(after_iteration, original)
    start = time.perf_counter()
    try:
        with RoundedStorage(model, parse_case(case)) as storage:
            recon, _ = model.recon(sinogram, weights=weights, max_iterations=num_iterations, stop_threshold_change_pct=0,
                                   rng=np.random.default_rng(seed), logfile_path=None, print_logs=False)
    finally:
        del model._iteration_stats
    # Three central slices are kept for a visual check.
    row, col, height = (n // 2 for n in recon.shape)
    np.savez(os.path.join(folder, f'slices_{case}_seed{seed}.npz'),
             row=recon[row], column=recon[:, col], height=recon[:, :, height])
    # The stored error sinogram should equal the sinogram minus the projection of the stored reconstruction.
    exact = np.asarray(sinogram) - model.forward_project(recon)
    drift = np.linalg.norm(storage.error.cpu().numpy() - exact) / np.linalg.norm(exact)
    return {'case': case, 'seed': seed, 'seconds': time.perf_counter() - start, 'error_after_each_iteration': errors,
            'difference_from_today': differences, 'error_sinogram_drift': float(drift)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', help='a scan of test_scans.py, or a size such as 64 or metal64 for a simulated scan')
    parser.add_argument('--folder', required=True, help='folder of the reference')
    parser.add_argument('--results', help='folder of the results (default: the folder of the reference)')
    parser.add_argument('--source', help='file of a measured scan; see test_scans.load')
    parser.add_argument('--cases', nargs='+', default=[TODAY])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--iterations', type=int, default=15)
    parser.add_argument('--compare-at', type=int, nargs='+', default=[5, 15, 40])
    parser.add_argument('--threads', type=int)
    parser.add_argument('--make-reference', type=int, metavar='ITERATIONS', help='only for a scan with metal')
    args = parser.parse_args()
    results = args.results or args.folder
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.scan.startswith('metal'):
        model, sinogram, weights = metal_scan(int(args.scan.removeprefix('metal')))
    elif args.scan.isdigit():
        model, sinogram, weights = test_scans.simulated_scan((int(args.scan),) * 3)
    else:
        model, sinogram, weights = test_scans.load(args.scan, args.source, args.folder)
    model.configure_devices(num_devices=1)
    if args.make_reference:
        make_metal_reference(model, sinogram, weights, args.make_reference, args.folder)
        return
    reference, mask = test_scans.load_reference(args.scan, args.folder)
    for case in args.cases:
        for seed in args.seeds:
            record = run(model, sinogram, weights, case, seed, args.seeds[0], args.iterations, reference, mask, results,
                         args.compare_at)
            record['environment'] = measure.environment()
            # Each run is one line, and processes that run at the same time add to the same file.
            with open(os.path.join(results, 'rounding.jsonl'), 'a') as file:
                file.write(json.dumps(record) + '\n')
            differences = ', '.join(f'{k}: {v:.6f}' for k, v in record['difference_from_today'].items())
            print(f'{case:45s} seed {seed}: {record["seconds"]:6.1f} s, error {record["error_after_each_iteration"][-1]:.5f}, '
                  f'difference {differences}, drift {record["error_sinogram_drift"]:.2e}', flush=True)


if __name__ == '__main__':
    main()
