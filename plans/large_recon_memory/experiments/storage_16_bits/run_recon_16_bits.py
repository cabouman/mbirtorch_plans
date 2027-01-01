"""Run ``recon`` and the prototype of recon_16_bits.py in turn on a test scan, and record the five measurements.

    python run_recon_16_bits.py fuel_nozzle --source scan.hdf5 --folder references --results out
    python run_recon_16_bits.py half --methods int16 --iterations 6 --results out

The method ``recon`` is today's reconstruction.  The other methods are the variants of recon_16_bits.py.  If ``recon`` is the
first method, the script also records how far the image of each other method is from it for the same random seed.
See recon_16_bits.md for the results.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import measure
import test_scans
from mbirtorch import projectors
import recon_16_bits

TODAY = 'recon'
GIB = 2 ** 30


def run(model, sinogram, weights, method, seed, iterations, reference, mask):
    """Run one reconstruction, and return its image and its record."""
    def recon():
        with measure.Recorder(model, reference=reference, mask=mask) as recorder:
            image, _ = model.recon(sinogram, weights=weights, max_iterations=iterations, stop_threshold_change_pct=0,
                                   rng=np.random.default_rng(seed), logfile_path=None, print_logs=False)
        return image, recorder.result()
    if method == TODAY:
        return recon()
    with recon_16_bits.arrays_in_16_bits(model, method):
        image, record = recon()
    return image, {**record, 'stage_seconds': model.stage_seconds}


def report(method, seed, record):
    """Print the main numbers of one run."""
    iterations = [segment['seconds'] for segment in record['segments'] if segment['step'] == 'iteration']
    print(f'{method:18s} seed {seed}: {record["seconds"]:.1f} s, last iteration {iterations[-1]:.2f} s, work '
          f'{record["work"]:.2f}, GPU {record["gpu_allocated_gib"]:.1f} GiB allocated and {record["gpu_reserved_gib"]:.1f} '
          f'reserved, host {record["host_gib"]:.1f} GiB', end='')
    for name in ('error_after_each_iteration', 'difference_from_recon'):
        if record.get(name):
            print(f', {name} {np.ravel(record[name])[-1]:.6f}', end='')
    print(flush=True)
    for step in record['segments']:
        print(f'    {step["step"]:28s} {step["seconds"]:8.2f} s  {max(step["gpu_allocated_gib"], default=0):6.2f} GiB '
              f'allocated  {max(step["gpu_reserved_gib"], default=0):6.2f} GiB reserved')
    if 'stage_seconds' in record:
        print('    stages of the last iteration:', {k: round(v, 3) for k, v in record['stage_seconds'][-1].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', choices=[*test_scans.SIMULATED_SHAPES, *test_scans.MEASURED])
    parser.add_argument('--source', help='file of a measured scan; see test_scans.load')
    parser.add_argument('--folder', help='folder of the reference; without it, no error is recorded')
    parser.add_argument('--results', required=True, help='folder of the results')
    parser.add_argument('--methods', nargs='+', default=[TODAY, 'int16', 'int16_log8_coarse'],
                        choices=[TODAY, *recon_16_bits.VARIANTS])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--iterations', type=int, default=15)
    parser.add_argument('--view-block-gib', type=float, default=recon_16_bits.VIEW_BLOCK_BYTES / GIB,
                        help='largest size of a block of views in float32')
    args = parser.parse_args()

    recon_16_bits.VIEW_BLOCK_BYTES = int(args.view_block_gib * GIB)
    model, sinogram, weights = test_scans.load(args.scan, args.source, args.folder)
    model.configure_devices(num_devices=1)
    reference = mask = None
    if args.folder:
        reference, mask = test_scans.load_reference(args.scan, args.folder)
    environment = measure.environment()
    job = f'{environment["node"]}_{os.environ.get("SLURM_JOB_ID", "local")}'
    os.makedirs(args.results, exist_ok=True)
    records, today = [], os.path.join(args.results, f'today_{args.scan}_{job}.npy')
    for seed in args.seeds:
        for method in args.methods:
            image, record = run(model, sinogram, weights, method, seed, args.iterations, reference, mask)
            # Today's image is kept in a file, because it would otherwise count as host memory of the next runs.
            if method == TODAY:
                np.save(today, image)
            elif args.methods[0] == TODAY:
                everywhere = np.broadcast_to(True, image.shape)
                record['difference_from_recon'] = measure.relative_error(
                    torch.from_numpy(image).reshape(-1, image.shape[2]), np.load(today, mmap_mode='r'),
                    everywhere if mask is None else mask)
            del image
            records.append({'method': method, 'seed': seed, 'view_block_gib': args.view_block_gib, **record})
            report(method, seed, record)
            # The file is written after each run, so a job that ends early keeps its finished runs.
            with open(os.path.join(args.results, f'recon_16_bits_{args.scan}_{job}_{args.view_block_gib:g}gib.json'),
                      'w') as file:
                json.dump({'environment': environment, 'scan': args.scan, 'compile_errors': dict(projectors._COMPILE_ERRORS),
                           'runs': records}, file, indent=1)
    if os.path.exists(today):
        os.remove(today)
    print('functions that torch could not compile:', projectors._COMPILE_ERRORS or 'none')


if __name__ == '__main__':
    main()
