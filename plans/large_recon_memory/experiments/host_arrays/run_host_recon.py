"""Run ``recon`` and the prototype of host_recon.py in turn on a test scan, and record the five measurements.

    python run_host_recon.py fuel_nozzle --source scan.hdf5 --folder references --results out
    python run_host_recon.py half --methods host --num-gpus 1 --results out

See host_recon.md for the options and the results.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import measure
import test_scans
from host_recon import arrays_in_host_memory
import mbirtorch
from mbirtorch import projectors

LARGE_SINOGRAM = (1601, 2032, 2032)      # the large example of plan.md without padding
LARGE_RECON = (3048, 3048, 2032)
MEMORY_FOLDER = '/dev/shm'               # files in this folder are in host memory
METHODS = {                              # options of arrays_in_host_memory; None stands for today's recon
    'recon': None,
    'host': {},
    'gpu_reads': {'gpu_reads': True},
    'two_sinograms': {'gpu_reads': True, 'two_sinograms': True},
}


def load(name, source, folder):
    """Return the model, the sinogram, and the weights of a scan of test_scans.py, or of the large example.

    The scan ``large`` is simulated without padding.  The scan ``padded`` reads the sinogram from the .npy file ``source``,
    because its phantom is too large for the GPUs.
    """
    if name == 'large':
        model, sinogram, weights = test_scans.simulated_scan(LARGE_SINOGRAM)
        model.set_params(no_warning=True, recon_shape=LARGE_RECON)
        return model, sinogram, weights
    if name == 'padded':
        sinogram = np.load(source)
        num_views, _, num_channels = sinogram.shape
        distance = num_channels / 2 / test_scans.FAN_RATIO      # the geometry is that of test_scans.simulated_scan
        model = mbirtorch.ConeBeamModel(sinogram.shape, np.linspace(0, 2 * np.pi, num_views, endpoint=False),
                                        source_detector_dist=distance, source_iso_dist=distance / 2)
        model.set_params(no_warning=True, verbose=0)
        return model, sinogram, mbirtorch.gen_weights(sinogram, test_scans.WEIGHT_TYPE)
    return test_scans.load(name, source, folder)


def run(model, sinogram, weights, method, seed, iterations, reference, mask):
    """Run one reconstruction, and return its image and its record."""
    def recon():
        with measure.Recorder(model, reference=reference, mask=mask) as recorder:
            image, _ = model.recon(sinogram, weights=weights, max_iterations=iterations, stop_threshold_change_pct=0,
                                   rng=np.random.default_rng(seed), logfile_path=None, print_logs=False)
        return image, recorder.result()
    if METHODS[method] is None:
        return recon()
    with arrays_in_host_memory(model, **METHODS[method]):
        image, record = recon()
        # step_errors has, for each subset, the estimated quadratic term of the line search divided by the measured one.
        return image, {**record, 'stage_seconds': model.stage_seconds, 'step_errors': model.step_errors}


def difference_of_images(image, first):
    """Return the RMS difference of two images divided by the RMS of ``first``, and the two sums for each group of slices."""
    everywhere = np.broadcast_to(np.True_, first.shape)
    squares, norms = measure.squared_errors(torch.from_numpy(image).reshape(-1, image.shape[2]), first, everywhere)
    return {'difference': float(squares.sum() / norms.sum()) ** 0.5,
            'squared_differences_by_slices': measure.sums_by_group(squares),
            'squared_image_by_slices': measure.sums_by_group(norms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', choices=[*test_scans.SIMULATED_SHAPES, *test_scans.MEASURED, 'large', 'padded'])
    parser.add_argument('--source', help='file or folder of a measured scan, or the file of the padded scan')
    parser.add_argument('--folder', help='folder of the reference; without it, no error is recorded')
    parser.add_argument('--results', required=True, help='folder of the results')
    parser.add_argument('--methods', nargs='+', default=['recon', 'host'], choices=list(METHODS),
                        help='see host_recon.md')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--iterations', type=int, default=15)
    parser.add_argument('--num-gpus', type=int, default=1)
    args = parser.parse_args()

    model, sinogram, weights = load(args.scan, args.source, args.folder)
    if torch.cuda.is_available():
        model.configure_devices(num_devices=args.num_gpus)
    reference = mask = None
    if args.folder:
        reference, mask = test_scans.load_reference(args.scan, args.folder)
    environment = measure.environment()
    name = f'host_{args.scan}_{args.num_gpus}gpu_{environment["node"]}_{os.environ.get("SLURM_JOB_ID", "local")}.json'
    os.makedirs(args.results, exist_ok=True)
    records = []
    for seed in args.seeds:
        # The image of the first method is kept outside the memory of this process, so that it does not count as host memory
        # of the other methods.  A file on the scratch disk of gilbreth would take many minutes to read.
        file = tempfile.TemporaryFile(dir=MEMORY_FOLDER)
        for method in args.methods:
            image, record = run(model, sinogram, weights, method, seed, args.iterations, reference, mask)
            if method == args.methods[0]:
                if len(args.methods) > 1:
                    try:
                        image.tofile(file)
                        file.flush()
                    except OSError as error:      # without room for the image, the other methods still run
                        print(f'The images are not compared: {error}')
                        file = None
            elif file is not None:
                # The map ends with this statement, because its pages would count as memory of this process.
                record[f'difference_from_{args.methods[0]}'] = difference_of_images(
                    image, np.memmap(file, dtype=np.float32, mode='r', shape=image.shape))
                print(f'    relative RMS difference from the image of {args.methods[0]}: '
                      f'{record[f"difference_from_{args.methods[0]}"]["difference"]:.2e}')
            del image
            records.append({'method': method, 'seed': seed, **record})
            iterations = [s['seconds'] for s in record['segments'] if s['step'] == 'iteration']
            errors = record['error_after_each_iteration']
            print(f'{method:9s} seed {seed}: {record["seconds"]:.1f} s, last iteration {iterations[-1]:.2f} s, '
                  f'work {record["work"]:.2f}, GPU {record["gpu_reserved_gib"]:.1f} GiB reserved and '
                  f'{record["gpu_allocated_gib"]:.1f} allocated, host {record["host_gib"]:.1f} GiB'
                  + (f', error {errors[-1]:.5f}' if errors else '')
                  + (f', in the middle slices {measure.error_in_slices(record, *test_scans.NOZZLE_MIDDLE_SLICES)[-1]:.5f}'
                     if errors and args.scan == 'fuel_nozzle' else ''), flush=True)
            for step in record['segments']:
                print(f'    {step["step"]:28s} {step["seconds"]:8.2f} s  {max(step["gpu_allocated_gib"], default=0):6.2f} GiB '
                      f'allocated  {max(step["gpu_reserved_gib"], default=0):6.2f} GiB reserved')
            if method != 'recon':
                print('    stages of the last iteration:', {k: round(v, 3) for k, v in record['stage_seconds'][-1].items()})
            # The file is written after each run, so a job that ends early keeps its finished runs.
            with open(os.path.join(args.results, name), 'w') as output:
                json.dump({'environment': environment, 'scan': args.scan, 'num_gpus': args.num_gpus,
                           'compile_errors': dict(projectors._COMPILE_ERRORS), 'runs': records}, output, indent=1)
    print('functions that torch could not compile:', projectors._COMPILE_ERRORS or 'none')


if __name__ == '__main__':
    main()
