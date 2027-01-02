"""Compare starting images for the slab sweep on a test scan.

    python run_sweep.py small --folder out --slabs 1 16 --starts fdk coarse2 --iterations 40 \\
        --sweep-code mbirtorch/experiments/stream_to_disk

The slab sweep is in the mbirtorch branch claude/stream-to-disk.  This script uses its functions for one slab and keeps the four
large arrays in host memory.  With one slab, the sweep does the same updates as ``recon``.  See run_starts.md.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

import coarse_recon
import run_starts              # it also adds the folder of the two shared modules to the search path
import measure
import test_scans

SEED = 0
STARTS = ('fdk', 'coarse2', 'coarse42', 'coarse2_detail', 'coarse42_200')
START_SETTINGS = {name: run_starts.VARIANTS[f'{name}_128'].get('start') for name in STARTS}


class ArraySource:
    """The part of the interface of SinogramSource that the sweep needs, for an array in host memory."""

    def __init__(self, array):
        self.array, self.shape = array, array.shape

    def read_rows(self, row_lo, row_hi):
        return np.array(self.array[:, row_lo:row_hi], dtype=np.float32)


def run(sweep, cone, model, sinogram, weights, num_slabs, start, schedule, num_iterations, reference, mask):
    """Run the slab sweep once, and return its record.  ``sweep`` and ``cone`` are the two modules of the branch."""
    plan = cone.slab_plan(model, num_slabs)
    parts = [cone.part_model(model, *part) for part in plan]
    for part in parts:
        part.set_params(auto_regularize_flag=False, verbose=0, no_warning=True)
        part.setup_logger(logfile_path=None, print_logs=False)
    recon_shape = tuple(int(n) for n in model.get_params('recon_shape'))
    store = sweep.SlabStore(plan, recon_shape, sinogram.shape, True)
    rng = np.random.default_rng(SEED)
    partitions = sweep.vcd_utils.gen_set_of_pixel_partitions(recon_shape, model.get_params('granularity'),
                                                             device=model.torch_device, rng=rng)
    sequence = coarse_recon.partition_sequence(schedule, num_iterations)
    with run_starts.StartRecorder(model, reference, mask, model.torch_device) as recorder:
        for part in parts:
            recorder.watch(part)
        if start is not None:
            image = recorder.run_coarse_start(model, sinogram, weights, seed=SEED, **start)
            for part, (slice_lo, slice_hi, _, _) in zip(parts, plan):
                part.recon_direct = lambda band, lo=slice_lo, hi=slice_hi: image[:, :, lo:hi]
        sources = [ArraySource(array) for array in (sinogram, weights)]
        recorder.run_as_step('start of the sweep', sweep.initialize, store, plan, parts, sources[0], 'array', sources[1], None)
        volume = torch.from_numpy(store.arrays['x'].transpose(1, 2, 0))
        recorder.record_error(volume, 'iteration')
        for iteration in range(num_iterations):
            for k, part in enumerate(parts):
                result = sweep.visit(part, store.read_slab(k), partitions, sequence[iteration], rng,
                                     order=sweep.visit_order(part, {'weights': 'supplied'}))
                store.write_slab(k, result['x'], result['e'])
            recorder.end_iteration(volume)
    return recorder.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', choices=[*test_scans.SIMULATED_SHAPES, *test_scans.MEASURED])
    parser.add_argument('--source', help='file of a measured scan; see test_scans.load')
    parser.add_argument('--folder', required=True, help='folder of the reference')
    parser.add_argument('--results', help='folder of the results (default: the folder of the reference)')
    parser.add_argument('--sweep-code', required=True, help='folder experiments/stream_to_disk of the branch claude/stream-to-disk')
    parser.add_argument('--slabs', type=int, nargs='+', required=True, help='numbers of slabs')
    parser.add_argument('--starts', nargs='+', choices=STARTS, default=['fdk', 'coarse2'])
    parser.add_argument('--schedule', choices=coarse_recon.SCHEDULES, default='default')
    parser.add_argument('--iterations', type=int, default=run_starts.NUM_ITERATIONS)
    parser.add_argument('--no-compile', action='store_true', help='do not compile; this is faster for a small scan on a CPU')
    args = parser.parse_args()

    sys.path.insert(0, args.sweep_code)
    import on_disk_sweep
    import recon_direct_on_disk_cone
    results = args.results or args.folder
    os.makedirs(results, exist_ok=True)
    model, sinogram, weights = test_scans.load(args.scan, args.source, args.folder)
    model.auto_set_regularization_params(sinogram, weights=weights)
    model.configure_devices(num_devices=1)
    if args.no_compile:
        model.compile_mode = 'off'
    reference, mask = (np.asarray(array) for array in test_scans.load_reference(args.scan, args.folder))
    records = []
    for num_slabs in args.slabs:
        for name in args.starts:
            record = run(on_disk_sweep, recon_direct_on_disk_cone, model, sinogram, weights, num_slabs, START_SETTINGS[name],
                         args.schedule, args.iterations, reference, mask)
            records.append({'slabs': num_slabs, 'start': name, 'schedule': args.schedule, 'seed': SEED, **record})
            errors = [f'{error["total"]:.4f}' for error in record['error_after_each_iteration']]
            print(f'{num_slabs} slabs, {name}: {record["seconds"]:.1f} s, work {record["work"]:.2f}, '
                  f'GPU {record["gpu_allocated_gib"]:.1f} GiB, errors {" ".join(errors)}', flush=True)
            name = f'sweep_{args.scan}_{args.schedule}_{os.environ.get("SLURM_JOB_ID", "local")}.json'
            with open(os.path.join(results, name), 'w') as file:
                json.dump({'environment': measure.environment(), 'scan': args.scan, 'runs': records}, file, indent=1)


if __name__ == '__main__':
    main()
