"""This script times a series of scans in one process, to show the cost of compiling again for new parameter values.

Usage:
    python time_new_scans.py prepare <case> <data folder>
    python time_new_scans.py time <case> <data folder> <label>

``prepare`` makes the data of a case once.  ``time`` runs the scans with the version of mbirtorch on PYTHONPATH.  It
prints one line of JSON for each scan and saves the first volume as <case>_<label>.npy in the data folder.

Each of the first three scans has different data, a different detector offset, and a different distance given as an
int, as with three measured scans.  The last three scans repeat the third scan exactly, so nothing compiles.  They
show the speed of the compiled code.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

import mbirtorch
from mbirtorch import projectors

# Each case gives the size of the sinogram (views, rows, channels) and the number of iterations.
CASES = {'cone': ((512, 512, 512), 10),
         'cone_large': ((1024, 1008, 992), 3),
         'translation': ((49, 512, 512), 10),
         'denoise': ((512, 512, 512), 10),
         'tiny_cone': ((16, 16, 16), 2),
         'tiny_translation': ((9, 32, 32), 2),
         'tiny_denoise': ((16, 16, 16), 2)}
NEW_SCANS, REPEATED_SCANS = 3, 3
NOISE = 0.01                # The standard deviation of the noise, relative to the largest value of the data.
TRANSLATION_STEP = 0.125    # The distance between two scan positions, relative to the width of the detector.


def make_model(case, scan):
    """This function returns the model of one scan.  ``scan`` changes the detector offset and the distances."""
    shape, _ = CASES[case]
    channels = shape[2]
    if case.endswith('denoise'):
        model = mbirtorch.QGGMRFDenoiser(shape)
        model.set_params(verbose=0)
        return model
    distances = dict(source_detector_dist=4 * channels + scan, source_iso_dist=2 * channels)
    if case.endswith('translation'):
        side = int(round(shape[0] ** 0.5))
        positions = (np.arange(side) - (side - 1) / 2) * TRANSLATION_STEP * channels
        vectors = np.array([[x, 0.0, z] for z in positions for x in positions], dtype=np.float32)
        model = mbirtorch.TranslationModel(shape, vectors, **distances)
    else:
        model = mbirtorch.ConeBeamModel(shape, np.linspace(0, 2 * np.pi, shape[0], endpoint=False), **distances)
        model.set_params(no_warning=True, recon_shape=(channels, channels, shape[1]))
    if scan > 0:
        # The automatic volume size can change with the distance, and a new size always compiles.
        model.set_params(no_warning=True, recon_shape=make_model(case, 0).get_params('recon_shape'))
    model.set_params(no_warning=True, verbose=0, det_channel_offset=0.1 * scan)
    return model


def prepare(case, folder):
    """This function saves the data of a case: the projections of blocks with noise, or blocks with noise."""
    model = make_model(case, 0)
    shape = model.get_params('sinogram_shape' if case.endswith('denoise') else 'recon_shape')
    volume = np.zeros(shape, dtype=np.float32)
    rng = np.random.default_rng(0)
    for _ in range(20):
        start = [rng.integers(n // 6, max(n // 6 + 1, n // 2)) for n in shape]
        volume[tuple(slice(a, a + max(1, n // 4)) for a, n in zip(start, shape))] += 1.0
    data = volume if case.endswith('denoise') else np.asarray(model.forward_project(volume))
    data = data + NOISE * data.max() * rng.standard_normal(data.shape, dtype=np.float32)
    np.save(os.path.join(folder, f'{case}_data.npy'), data.astype(np.float32))
    print(f'{case}: volume {shape}, data {data.shape}', flush=True)


def run_scan(case, data, scan):
    """This function reconstructs or denoises one scan.  It returns the volume and the new value of sigma_x."""
    options = dict(max_iterations=CASES[case][1], stop_threshold_change_pct=0.0, print_logs=False, logfile_path=None)
    np.random.seed(0)
    model = make_model(case, scan)
    result = (model.denoise if case.endswith('denoise') else model.recon)(data, **options)
    volume = result[0] if isinstance(result, tuple) else result
    return np.asarray(volume), float(model.get_params('sigma_x')), model


def count_versions():
    """This function returns the number of compiled versions that torch holds of each function."""
    functions = {key[0] if isinstance(key, tuple) else key for key in projectors._COMPILE_CACHE}
    return {fn.__name__: len(_debug_get_cache_entry_list(fn.__code__)) for fn in functions}


def time_scans(case, folder, label):
    data = np.load(os.path.join(folder, f'{case}_data.npy'))
    if torch.cuda.is_available():
        torch.cuda.init()       # Torch cannot reset the memory statistics before this call.
    for number in range(NEW_SCANS + REPEATED_SCANS):
        scan = min(number, NEW_SCANS - 1)
        scan_data = data * np.float32(1.0 + 0.05 * scan)
        gpus = range(torch.cuda.device_count())
        for gpu in gpus:
            torch.cuda.reset_peak_memory_stats(gpu)
        start = time.perf_counter()
        volume, sigma_x, model = run_scan(case, scan_data, scan)
        seconds = time.perf_counter() - start
        radii = None if case.endswith('denoise') else [int(r) for r in model._get_psf_radii()]
        print(json.dumps(dict(
            case=case, label=label, number=number + 1, new=number < NEW_SCANS, seconds=round(seconds, 3),
            peak_gib=round(max([torch.cuda.max_memory_allocated(g) for g in gpus], default=0) / 2 ** 30, 3),
            versions=sum(count_versions().values()), sigma_x=sigma_x, radii=radii,
            mean=float(volume.mean(dtype=np.float64)))), flush=True)
        if number == 0:
            np.save(os.path.join(folder, f'{case}_{label}.npy'), volume)
    print(json.dumps(dict(case=case, label=label, each_function=count_versions(),
                          errors=[str(e)[:200] for e in getattr(projectors, '_COMPILE_ERRORS', {})])), flush=True)


def compare(case, folder, label, reference):
    """This function prints the relative difference of the first volumes of two runs."""
    a, b = (np.load(os.path.join(folder, f'{case}_{name}.npy')) for name in (label, reference))
    print(f'{case}: relative difference of {label} from {reference}: '
          f'{np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel()):.2e}', flush=True)


if __name__ == '__main__':
    dict(prepare=prepare, time=time_scans, compare=compare)[sys.argv[1]](*sys.argv[2:])
