"""Run today's ``recon`` on a test scan with several random seeds, and record the five measurements.

    python run_baseline.py small --make-reference 400 --folder out     # once: a converged reconstruction and its mask
    python run_baseline.py small --seeds 0 1 2 --folder out            # the baseline

See run_baseline.md for the test scans and the results.
"""
import argparse
import json
import os

import numpy as np

import measure
import test_scans

NUM_ITERATIONS = 15
FIRST_PARTITIONS = (2, 4, 6)       # positions of 4, 16, and 64 subsets in the package's list of subset counts
CYCLED_PARTITIONS = (7, 8, 9, 10)  # positions of the four random partitions with 128 subsets
MASK_LEVEL = 0.1                   # a voxel belongs to the object above this fraction of the largest reference value
MASK_EDGE_FRACTION = 0.1           # fraction of the slices at each end that do not count for the error


def reference_partitions(num_iterations):
    """Return a schedule that keeps changing the partitions, so that the reference does not depend on one partition."""
    num_cycles = num_iterations // len(CYCLED_PARTITIONS) + 1
    return list((FIRST_PARTITIONS + CYCLED_PARTITIONS * num_cycles)[:num_iterations])


def object_mask(reference):
    """Return the voxels of the object, without the slices near the two ends of the rotation axis."""
    mask = reference > MASK_LEVEL * reference.max()
    edge = int(MASK_EDGE_FRACTION * reference.shape[2])
    mask[:, :, :edge] = False
    mask[:, :, reference.shape[2] - edge:] = False
    return mask


def make_reference(model, sinogram, weights, num_iterations, folder):
    """Write a converged reconstruction and its mask.  The reference is the mean of two runs with different seeds."""
    model.set_params(no_warning=True, partition_sequence=reference_partitions(num_iterations))
    runs = [model.recon(sinogram, weights=weights, max_iterations=num_iterations, stop_threshold_change_pct=0,
                        rng=np.random.default_rng(1000 + run), logfile_path=None, print_logs=False)[0] for run in range(2)]
    reference = (runs[0] + runs[1]) / 2
    mask = object_mask(reference)
    difference = np.sqrt(np.sum((runs[0] - runs[1])[mask] ** 2) / np.sum(reference[mask] ** 2))
    print(f'The two runs differ by {difference:.5f} inside the mask, which holds {mask.mean():.1%} of the voxels.')
    np.save(os.path.join(folder, 'reference.npy'), reference)
    np.save(os.path.join(folder, 'mask.npy'), mask)


def run(model, sinogram, weights, seed, reference, mask):
    """Run ``recon`` once and return its record."""
    with measure.Recorder(model, reference=reference, mask=mask) as recorder:
        model.recon(sinogram, weights=weights, max_iterations=NUM_ITERATIONS, stop_threshold_change_pct=0,
                    rng=np.random.default_rng(seed), logfile_path=None, print_logs=False)
    return recorder.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', choices=list(test_scans.SHAPES))
    parser.add_argument('--folder', required=True, help='folder of the reference and of the results')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--num-gpus', type=int, help='number of GPUs (default: the package chooses)')
    parser.add_argument('--make-reference', type=int, metavar='ITERATIONS', help='make the reference instead of the baseline')
    parser.add_argument('--no-error', action='store_true', help='record only time, memory, and work')
    args = parser.parse_args()

    os.makedirs(args.folder, exist_ok=True)
    model, sinogram, weights, _ = test_scans.simulated_scan(args.scan)
    if args.num_gpus:
        model.configure_devices(num_devices=args.num_gpus)
    if args.make_reference:
        make_reference(model, sinogram, weights, args.make_reference, args.folder)
        return
    reference = mask = None
    if not args.no_error:
        reference, mask = (np.load(os.path.join(args.folder, name), mmap_mode='r') for name in ('reference.npy', 'mask.npy'))
    records = []
    for seed in args.seeds:
        records.append({'seed': seed, **run(model, sinogram, weights, seed, reference, mask)})
        last = records[-1]
        errors = last['error_after_each_iteration']
        print(f'seed {seed}: {last["seconds"]:.1f} s, work {last["work"]:.2f}, GPU {last["gpu_reserved_gib"]:.1f} GiB, '
              f'host {last["host_gib"]:.1f} GiB' + (f', error {errors[-1]:.4f}' if errors else ''), flush=True)
        # The file is written after each run, so a job that ends early keeps its finished runs.
        name = f'recon_{args.scan}_{measure.environment()["node"]}_{os.environ.get("SLURM_JOB_ID", "local")}.json'
        with open(os.path.join(args.folder, name), 'w') as file:
            json.dump({'environment': measure.environment(), 'scan': args.scan, 'runs': records}, file, indent=1)


if __name__ == '__main__':
    main()
