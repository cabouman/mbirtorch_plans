"""This script reconstructs a measured scan with today's version of mbirtorch and with the last versions of the branch.

Usage: python measured_scan.py <geometry> <mbirtorch clone> <scan file> <output folder>

The geometry is cone or parallel.  Each reconstruction runs in its own process on one GPU.  It uses transmission root
weights, 15 iterations, and mbirtorch's default partitions.  Today's version runs first and last.  The difference
between its two volumes shows how much two runs of the same version differ.  time_final_version.md describes the
experiment.
"""
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

from time_kernels import MB, environment, source_folder

RUNS = ('today', 'branch', 'new_kernels', 'today')
ITERATIONS = 15
WARM_UP_ITERATIONS = 4          # The default partitions have 128 subsets from iteration 4 on.
SEED = 7
BLOCK = 64                      # The script compares this many indices of the first axis of the volumes at a time.
SCAN_ATTRIBUTES = ('sharpness', 'det_channel_offset', 'ror_scale')


def load_cone(path):
    """This function reads a cone beam scan of ORNL.  It returns the sinogram, the weights, and the model."""
    import mbirtorch
    sino, model = mbirtorch.preprocess.pymbir.get_sino_and_model(path)
    return sino, mbirtorch.gen_weights(sino, weight_type='transmission_root'), model


def load_parallel(path):
    """This function reads a parallel beam scan.  It returns the sinogram, the weights, and the model.

    The file is an HDF5 file with the arrays sino, weights, and angles.  Its attributes give three model parameters.
    """
    import h5py
    import mbirtorch
    with h5py.File(path, 'r') as f:
        sino, weights = (np.asarray(f[name], dtype=np.float32) for name in ('sino', 'weights'))
        angles, attributes = np.asarray(f['angles']), {name: float(f.attrs[name]) for name in SCAN_ATTRIBUTES}
    model = mbirtorch.ParallelBeamModel(sino.shape, angles)
    model.set_params(sharpness=attributes['sharpness'], det_channel_offset=attributes['det_channel_offset'])
    model.resize_recon_fov(row_scale=attributes['ror_scale'], col_scale=attributes['ror_scale'])
    return sino, weights, model


LOADERS = {'cone': load_cone, 'parallel': load_parallel}


def reconstruct(geometry, scan, folder, label):
    """This function reconstructs the scan in the current process, and it writes the volume and a JSON file."""
    import torch
    import mbirtorch

    assert torch.cuda.is_available(), 'NOT ON GPU'
    assert mbirtorch.__file__.startswith(os.environ['PYTHONPATH']), f'wrong mbirtorch: {mbirtorch.__file__}'
    print('library under test:', mbirtorch.__file__, flush=True)
    sino, weights, model = LOADERS[geometry](scan)
    model.set_params(no_warning=True, verbose=0)
    model.configure_devices(num_devices=1)

    def recon(iterations):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        volume, _ = model.recon(sino, weights=weights, max_iterations=iterations, stop_threshold_change_pct=0,
                                rng=np.random.default_rng(SEED))
        return volume, time.perf_counter() - start

    warm_up_seconds = recon(WARM_UP_ITERATIONS)[1]              # This run compiles the kernels.
    volume, seconds = recon(ITERATIONS)
    record = {'version': label.split('_', 1)[1], 'seconds': seconds, 'warm_up_seconds': warm_up_seconds,
              'peak_mb': torch.cuda.max_memory_allocated() / MB,
              'sinogram_shape': ' '.join(map(str, sino.shape)), 'recon_shape': ' '.join(map(str, volume.shape))}
    np.save(os.path.join(folder, f'volume_{label}.npy'), np.asarray(volume))
    with open(os.path.join(folder, f'record_{label}.json'), 'w') as f:
        json.dump(record, f)


def differences(path, reference_path):
    """This function compares two volumes.

    It returns the largest difference relative to the largest value, and the root mean square of the difference
    relative to the root mean square of the reference.
    """
    volume, reference = np.load(path, mmap_mode='r'), np.load(reference_path, mmap_mode='r')
    largest = largest_value = squares = reference_squares = 0.0
    for start in range(0, len(reference), BLOCK):
        block = np.asarray(reference[start:start + BLOCK], dtype=np.float64)
        difference = np.asarray(volume[start:start + BLOCK], dtype=np.float64) - block
        largest = max(largest, np.abs(difference).max())
        largest_value = max(largest_value, np.abs(block).max())
        squares += np.square(difference).sum()
        reference_squares += np.square(block).sum()
    return largest / largest_value, (squares / reference_squares) ** 0.5


def main(geometry, clone, scan, folder):
    folder = os.path.abspath(folder)
    os.makedirs(folder)
    with open(os.path.join(folder, 'environment.txt'), 'w') as f:
        f.write(environment(clone))
    labels = [f'{position}_{version}' for position, version in enumerate(RUNS)]
    for version, label in zip(RUNS, labels):
        subprocess.run([sys.executable, '-u', os.path.abspath(__file__), 'one_run', geometry, scan, folder, label],
                       check=True, env={**os.environ, 'PYTHONPATH': source_folder(version, clone, folder)})
    records, reference = [], os.path.join(folder, f'volume_{labels[0]}.npy')
    for label in labels:
        with open(os.path.join(folder, f'record_{label}.json')) as f:
            record = json.load(f)
        largest, root_mean_square = differences(os.path.join(folder, f'volume_{label}.npy'), reference)
        records.append({**record, 'largest_difference': largest, 'rms_difference': root_mean_square})
    for label in labels:
        os.remove(os.path.join(folder, f'volume_{label}.npy'))
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with open(os.path.join(folder, 'environment.txt')) as f:
        print(f.read())


if __name__ == '__main__':
    if sys.argv[1] == 'one_run':
        reconstruct(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
