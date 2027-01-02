"""Run ``recon`` and the prototype of recon_16_bits.py in turn on a test scan, and record the five measurements.

    python run_recon_16_bits.py fuel_nozzle --source scan.hdf5 --folder references --results out
    python run_recon_16_bits.py half --methods int16 --iterations 6 --results out

The method ``recon`` is today's reconstruction.  The other methods are the variants of recon_16_bits.py.  If ``recon`` is the
first method, the script also records how far the image of each other method is from it after the same number of iterations
with the same random seed.  A run of ``recon`` with a later seed is compared with the first seed.  This needs the option --folder.
See recon_16_bits.md for the results.
"""
import argparse
import json
import os
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import measure
import test_scans
from mbirtorch import projectors
import recon_16_bits

TODAY = 'recon'
GIB = 2 ** 30
COPY_PIXELS = 2 ** 16       # number of voxel cylinders that are copied to a file at a time


class ImageFile:
    """Read image rows of a float32 volume from a file.  Memory maps are much slower on the scratch disk of gilbreth."""

    def __init__(self, path, shape):
        self.path, self.shape = path, tuple(shape)

    def __getitem__(self, rows):
        row_size = self.shape[1] * self.shape[2]
        values = np.fromfile(self.path, np.float32, (rows.stop - rows.start) * row_size, offset=4 * rows.start * row_size)
        return values.reshape(-1, *self.shape[1:])


class ImageComparison:
    """Write the images of today's ``recon`` to files, and compare the images of other runs with them.

    Args:
        folder (str): The folder of the files.
        name (str): The start of the names of the files.
        iterations (list of int): The numbers of iterations after which the images are compared.
        first_seed (int): The seed of the run of ``recon`` with which later runs of ``recon`` are compared.
    """

    def __init__(self, folder, name, iterations, first_seed):
        self.folder, self.name, self.iterations, self.first_seed = folder, name, iterations, first_seed
        self.written = []

    def path(self, seed, iteration):
        return os.path.join(self.folder, f'{self.name}_today_seed{seed}_iteration{iteration}.raw')

    def start_run(self, method, seed):
        self.method, self.seed, self.done, self.differences, self.squares = method, seed, 0, {}, {}

    def squared_errors(self, original, flat_recon, reference, mask):
        """Compute the errors as ``measure.squared_errors`` does, and compare the image.  The time of both does not count."""
        self.done += 1
        if self.done in self.iterations:
            volume = measure.tensors_of(flat_recon)[0]
            if self.method == TODAY and self.seed == self.first_seed:
                self._write(volume)
            other = self.path(self.seed if self.method != TODAY else self.first_seed, self.done)
            if os.path.exists(other):
                squares, norms = original(flat_recon, ImageFile(other, reference.shape), mask)
                self.differences[self.done] = float(squares.sum() / norms.sum()) ** 0.5
                self.squares[self.done] = [measure.sums_by_group(values) for values in (squares, norms)]
            self._write_slices(volume, reference.shape)
        return original(flat_recon, reference, mask)

    def _write(self, volume):
        path = self.path(self.seed, self.done)
        self.written.append(path)
        with open(path, 'wb') as file:
            for start in range(0, volume.shape[0], COPY_PIXELS):
                volume[start:start + COPY_PIXELS].cpu().numpy().tofile(file)

    def _write_slices(self, volume, shape):
        """Keep three central slices for a visual check."""
        num_rows, num_cols, num_slices = shape
        row = volume[slice(num_rows // 2 * num_cols, (num_rows // 2 + 1) * num_cols)].cpu().numpy()
        column, height = np.empty((num_rows, num_slices), np.float32), np.empty((num_rows, num_cols), np.float32)
        for index in range(num_rows):
            values = volume[slice(index * num_cols, (index + 1) * num_cols)]
            column[index], height[index] = values[num_cols // 2].cpu().numpy(), values[:, num_slices // 2].cpu().numpy()
        np.savez(os.path.join(self.folder, f'{self.name}_{self.method}_seed{self.seed}_iteration{self.done}_slices.npz'),
                 row=row, column=column, height=height)

    def remove_images(self):
        for path in self.written:
            os.remove(path)


def run(model, sinogram, weights, method, seed, iterations, reference, mask):
    """Run one reconstruction, and return its record."""
    def recon():
        with measure.Recorder(model, reference=reference, mask=mask) as recorder:
            model.recon(sinogram, weights=weights, max_iterations=iterations, stop_threshold_change_pct=0,
                        rng=np.random.default_rng(seed), logfile_path=None, print_logs=False)
        return recorder.result()
    if method == TODAY:
        return recon()
    with recon_16_bits.arrays_in_16_bits(model, method):
        return {**recon(), 'stage_seconds': model.stage_seconds}


def report(method, seed, record):
    """Print the main numbers of one run."""
    iterations = [segment['seconds'] for segment in record['segments'] if segment['step'] == 'iteration']
    print(f'{method:18s} seed {seed}: {record["seconds"]:.1f} s, last iteration {iterations[-1]:.2f} s, work '
          f'{record["work"]:.2f}, GPU {record["gpu_allocated_gib"]:.1f} GiB allocated and {record["gpu_reserved_gib"]:.1f} '
          f'reserved, host {record["host_gib"]:.1f} GiB')
    if record['error_after_each_iteration']:
        print('    error after each iteration:', ' '.join(f'{error:.6f}' for error in record['error_after_each_iteration']))
    if record.get('difference_from_recon'):
        print('    difference from recon:', ', '.join(f'{value:.6f} after {iteration} iterations' for iteration, value in
                                                     record['difference_from_recon'].items()))
    for step in record['segments']:
        print(f'    {step["step"]:28s} {step["seconds"]:8.2f} s  {max(step["gpu_allocated_gib"], default=0):6.2f} GiB '
              f'allocated  {max(step["gpu_reserved_gib"], default=0):6.2f} GiB reserved')
    if 'stage_seconds' in record:
        print('    stages of the last iteration:', {k: round(v, 3) for k, v in record['stage_seconds'][-1].items()}, flush=True)


def report_middle(record):
    """Print the error and the difference in the middle slices of the fuel nozzle."""
    first, last = test_scans.NOZZLE_MIDDLE_SLICES
    groups = slice(first // measure.SLICES_PER_GROUP, last // measure.SLICES_PER_GROUP)
    print(f'    in slices {first} to {last - 1}: error after each iteration',
          ' '.join(f'{error:.6f}' for error in measure.error_in_slices(record, first, last)))
    print('        difference from recon', ', '.join(
        f'{(sum(squares[groups]) / sum(norms[groups])) ** 0.5:.6f} after {iteration} iterations'
        for iteration, (squares, norms) in record['squared_differences_by_slices'].items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', choices=[*test_scans.SIMULATED_SHAPES, *test_scans.MEASURED])
    parser.add_argument('--source', help='file of a measured scan; see test_scans.load')
    parser.add_argument('--folder', help='folder of the reference; without it, no error is recorded')
    parser.add_argument('--results', required=True, help='folder of the results')
    parser.add_argument('--methods', nargs='+', default=[TODAY, 'int16', 'int16_log8_coarse'],
                        choices=[TODAY, *recon_16_bits.VARIANTS])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--more-recon-seeds', type=int, nargs='+', default=[],
                        help='seeds for additional runs of recon at the end')
    parser.add_argument('--iterations', type=int, default=15)
    parser.add_argument('--compare-at', type=int, nargs='+', help='default: after the last iteration')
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
    name = f'recon_16_bits_{args.scan}_{job}_{args.view_block_gib:g}gib'
    comparison = ImageComparison(args.results, name, args.compare_at or [args.iterations], args.seeds[0])
    records = []
    runs = [(method, seed) for seed in args.seeds for method in args.methods]
    for method, seed in runs + [(TODAY, seed) for seed in args.more_recon_seeds]:
        comparison.start_run(method, seed)
        original = measure.squared_errors
        with mock.patch.object(measure, 'squared_errors', lambda *arrays: comparison.squared_errors(original, *arrays)):
            record = run(model, sinogram, weights, method, seed, args.iterations, reference, mask)
        records.append({'method': method, 'seed': seed, 'view_block_gib': args.view_block_gib,
                        'difference_from_recon': comparison.differences, 'squared_differences_by_slices': comparison.squares,
                        **record})
        report(method, seed, records[-1])
        if args.scan == 'fuel_nozzle':
            report_middle(records[-1])
        # The file is written after each run, so a job that ends early keeps its finished runs.
        with open(os.path.join(args.results, name + '.json'), 'w') as file:
            json.dump({'environment': environment, 'scan': args.scan, 'compile_errors': dict(projectors._COMPILE_ERRORS),
                       'runs': records}, file, indent=1)
    comparison.remove_images()
    print('functions that torch could not compile:', projectors._COMPILE_ERRORS or 'none')


if __name__ == '__main__':
    main()
