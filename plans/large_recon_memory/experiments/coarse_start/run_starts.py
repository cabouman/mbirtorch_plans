"""Compare starting images and schedules of subset counts for ``recon`` on a test scan.

    python run_starts.py small --folder out --variants fdk coarse2 --seeds 0
    python run_starts.py fuel_nozzle --source scan.hdf5 --folder references --results out

The folder must already hold the converged reference of the scan, which ../run_baseline.py makes.  See run_starts.md for the
variants and the results.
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

import coarse_recon
import parallel_scan

NUM_ITERATIONS = 15
COARSE42 = {'factors': (4, 2), 'num_iterations': (15, 5)}
LONG_COARSE42 = {'factors': (4, 2), 'sigma_x_factor': 0.5, 'schedule': 'few_subsets'}
VARIANTS = {                       # 'start' holds arguments of coarse_recon.coarse_start; without it, recon starts from FDK
    'fdk': {},
    'fdk_from_16': {'schedule': 'from_16'},
    'fdk_128': {'schedule': 'only_128'},
    'coarse2': {'start': {'factors': (2,)}},
    'coarse2_128': {'start': {'factors': (2,)}, 'schedule': 'only_128'},
    'coarse2_128_scaled': {'start': {'factors': (2,)}, 'schedule': 'only_128', 'scale': True},
    'coarse2_128_nearest': {'start': {'factors': (2,), 'interpolation': 'nearest'}, 'schedule': 'only_128'},
    'coarse4_128': {'start': {'factors': (4,)}, 'schedule': 'only_128'},
    'coarse42_128': {'start': COARSE42, 'schedule': 'only_128'},
    'coarse2_detail_128': {'start': {'factors': (2,), 'detail_from_direct': True}, 'schedule': 'only_128'},
    'coarse42_detail_128': {'start': {**COARSE42, 'detail_from_direct': True}, 'schedule': 'only_128'},
    # Variants of the follow-up.  Each one differs from the one before it in one setting, except where the comment says so.
    'fdk_from_16_long': {'schedule': 'from_16', 'num_iterations': 60},
    'coarse42_sigma_128': {'start': {**COARSE42, 'sigma_x_factor': 0.5}, 'schedule': 'only_128'},     # differs from coarse42_128
    'coarse42_few_128': {'start': {**COARSE42, 'sigma_x_factor': 0.5, 'schedule': 'few_subsets'}, 'schedule': 'only_128'},
    'coarse42_100_128': {'start': {**LONG_COARSE42, 'num_iterations': (100, 5)}, 'schedule': 'only_128'},
    'coarse42_200_128': {'start': {**LONG_COARSE42, 'num_iterations': (200, 5)}, 'schedule': 'only_128'},
    'coarse42_200_from_16': {'start': {**LONG_COARSE42, 'num_iterations': (200, 5)}, 'schedule': 'from_16'},
    'coarse42_200_20_128': {'start': {**LONG_COARSE42, 'num_iterations': (200, 20)}, 'schedule': 'only_128'},
}
MAIN_VARIANTS = ('fdk', 'fdk_from_16', 'fdk_128', 'coarse2', 'coarse2_128')
BLOCK = 8                          # the smooth part of the error is its mean over blocks of this many voxels in each direction


def block_sums(values):
    """Return the sums of a (rows, columns, slices) tensor over blocks of BLOCK x BLOCK x BLOCK voxels."""
    num_cols, num_slices = (coarse_recon.padded_length(n, BLOCK) for n in values.shape[1:])
    num_rows = coarse_recon.padded_length(values.shape[0], BLOCK)
    padded = torch.zeros((num_rows, num_cols, num_slices), dtype=values.dtype, device=values.device)
    padded[:values.shape[0], :values.shape[1], :values.shape[2]] = values
    return padded.reshape(num_rows // BLOCK, BLOCK, num_cols // BLOCK, BLOCK, num_slices // BLOCK, BLOCK).sum((1, 3, 5))


def error_parts(recon, reference, mask, device=None):
    """Return the error of Section 3 of plan.md and the part of it that is smooth.

    The smooth part is the error after the difference from the reference has been averaged over blocks inside the mask.  The
    sums run one layer of blocks at a time on ``device``, which is the device of the reconstruction by default.
    """
    num_rows, num_cols, num_slices = reference.shape
    shards = [shard.reshape(num_rows, num_cols, -1) for shard in measure.tensors_of(recon)]
    device = shards[0].device if device is None else device
    total = smooth = norm = 0.0
    for row in range(0, num_rows, BLOCK):
        rows = slice(row, min(row + BLOCK, num_rows))
        inside = torch.from_numpy(np.array(mask[rows], dtype=np.float32)).to(device)
        expected = torch.from_numpy(np.array(reference[rows], dtype=np.float32)).to(device) * inside
        values = torch.cat([shard[rows].to(device) for shard in shards], dim=2)[:, :, :num_slices] * inside
        norm += float(torch.sum(expected.double() ** 2))
        difference = values.sub_(expected)
        total += float(torch.sum(difference.double() ** 2))
        counts = block_sums(inside).double().clamp(min=1)
        smooth += float(torch.sum(block_sums(difference).double() ** 2 / counts))
    return {'total': (total / norm) ** 0.5, 'smooth': (smooth / norm) ** 0.5}


def error_by_slice(recon, reference, mask):
    """Return the error of an array over each group of BLOCK slices, or None for a group without voxels inside the mask."""
    squares, norms = (np.zeros(reference.shape[2]) for _ in range(2))
    for row in range(reference.shape[0]):
        expected = np.array(reference[row], dtype=np.float32) * np.array(mask[row], dtype=np.float32)
        difference = recon[row] * np.array(mask[row], dtype=np.float32) - expected
        squares += np.sum(difference.astype(np.float64) ** 2, axis=0)
        norms += np.sum(expected.astype(np.float64) ** 2, axis=0)
    squares, norms = (np.add.reduceat(values, np.arange(0, len(values), BLOCK)) for values in (squares, norms))
    return [float((a / b) ** 0.5) if b > 0 else None for a, b in zip(squares, norms)]


class StartRecorder(measure.Recorder):
    """A Recorder that also records the error of the starting image and the smooth part of each error.

    The time for the errors does not count, as in the parent class.  ``error_device`` is the device that computes the errors.
    The default is the device of the reconstruction.
    """

    def __init__(self, model, reference, mask, error_device=None):
        super().__init__(model)
        self.error_arrays = (reference, mask, error_device)

    def run_coarse_start(self, *args, **kwargs):
        """Return coarse_recon.coarse_start(...), and record it as a step."""
        return self.run_as_step('coarse start', coarse_recon.coarse_start, *args, watch=self.watch, **kwargs)

    def run_as_step(self, step, function, *args, **kwargs):
        """Return function(...), and record its time, memory, and work as a step."""
        return self._run_step(step, function, *args, **kwargs)

    def end_iteration(self, recon):
        """End an iteration of a loop that does not call ``_iteration_stats`` of the model, and record the error."""
        self.segments[-1]['step'] = 'iteration'
        self._end_segment()
        self._start_segment('output')
        self.record_error(recon, 'output')

    def record_error(self, recon, step):
        """Record the error of ``recon`` right after a step has ended, and then start the step ``step``."""
        self.segments.pop()
        self.errors.append(error_parts(recon, *self.error_arrays))
        self._start_segment(step)

    def _run_step(self, step, original, *args, **kwargs):
        result = super()._run_step(step, original, *args, **kwargs)
        if original.__name__ == '_initial_error_state':
            self.record_error(result[1], 'preparation')
        return result

    def _run_statistics(self, original, error_sinogram, flat_recon, *args):
        result = super()._run_statistics(original, error_sinogram, flat_recon, *args)
        self.record_error(flat_recon, 'output')
        return result


def scale_the_start(model):
    """Make ``recon`` multiply a supplied starting image by the factor that fits the sinogram best, as it does for FDK."""
    original = model._initial_error_state

    def _initial_error_state(sinogram, init_recon, weights, constant_weights, scale_recon_to_sinogram, **order):
        return original(sinogram, init_recon, weights, constant_weights, True, **order)
    model._initial_error_state = _initial_error_state


def run(model, sinogram, weights, seed, reference, mask, start=None, schedule='default', scale=False,
        num_iterations=NUM_ITERATIONS):
    """Run one variant, and return its record and its image."""
    model.set_params(no_warning=True, partition_sequence=coarse_recon.partition_sequence(schedule, num_iterations))
    if scale:
        scale_the_start(model)        # the recorder removes this change when it ends
    with StartRecorder(model, reference, mask) as recorder:
        image = None if start is None else recorder.run_coarse_start(model, sinogram, weights, seed=seed, **start)
        image, _ = model.recon(sinogram, weights=weights, init_recon=image, max_iterations=num_iterations,
                               stop_threshold_change_pct=0, rng=np.random.default_rng(seed), logfile_path=None,
                               print_logs=False)
    return recorder.result(), image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', choices=[*test_scans.SIMULATED_SHAPES, *test_scans.MEASURED, *parallel_scan.SCANS])
    parser.add_argument('--source', help='file of a measured scan; see test_scans.load and parallel_scan.load')
    parser.add_argument('--folder', required=True, help='folder of the reference')
    parser.add_argument('--results', help='folder of the results (default: the folder of the reference)')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=MAIN_VARIANTS)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--iterations', type=int, default=NUM_ITERATIONS,
                        help='iterations on the full grid, for the variants that do not set their own number')
    args = parser.parse_args()

    results = args.results or args.folder
    os.makedirs(results, exist_ok=True)
    scans = parallel_scan if args.scan in parallel_scan.SCANS else test_scans
    model, sinogram, weights = scans.load(args.scan, args.source, args.folder)
    model.auto_set_regularization_params(sinogram, weights=weights)
    model.configure_devices(num_devices=1)
    reference, mask = (np.asarray(array) for array in scans.load_reference(args.scan, args.folder))
    records = []
    first_image = None             # the image of the first run, which is that of today's recon with the default variants
    for seed in args.seeds:
        for name in args.variants:
            record, image = run(model, sinogram, weights, seed, reference, mask,
                                **{'num_iterations': args.iterations, **VARIANTS[name]})
            first_image = image if first_image is None else first_image
            difference = error_parts(torch.from_numpy(image), first_image, mask)
            records.append({'variant': name, 'settings': VARIANTS[name], 'seed': seed, **record,
                            'difference_from_first_run': difference,
                            'error_by_slice': error_by_slice(image, reference, mask)})
            errors = [f'{error["total"]:.4f}' for error in record['error_after_each_iteration']]
            print(f'{name}, seed {seed}: {record["seconds"]:.1f} s, work {record["work"]:.2f}, '
                  f'GPU {record["gpu_allocated_gib"]:.1f} GiB, difference from the first run {difference["total"]:.4f}, '
                  f'errors {" ".join(errors)}', flush=True)
            # The file is written after each run, so a job that ends early keeps its finished runs.
            file_name = f'starts_{args.scan}_{os.environ.get("SLURM_JOB_ID", "local")}.json'
            with open(os.path.join(results, file_name), 'w') as file:
                json.dump({'environment': measure.environment(), 'scan': args.scan, 'runs': records}, file, indent=1)


if __name__ == '__main__':
    main()
