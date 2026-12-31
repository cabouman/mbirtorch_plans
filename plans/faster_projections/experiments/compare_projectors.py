"""This script compares the projections of two versions of mbirtorch for random values and several geometry settings.

Usage: python compare_projectors.py <checkout of 0.2.1> <checkout of the new version> [options]

    --device cpu|mps|cuda       The device of the projections.  The default is cpu.
    --size VIEWS ROWS CHANNELS  The size of the sinograms.
    --geometry parallel cone    The geometries.  The default is all four.
    --setting default offsets   The settings, by their names in SETTINGS.  The default is all settings.
    --jobs N                    The number of processes that run at the same time.
    --time-limit SECONDS        Stop a process after this time.  The script reports its setting as not finished.
    --functions torch triton    The functions that run on a CUDA or AMD GPU.  The default is both.
    --kernels-on-cpu            Also run the Triton kernels of the new version on the CPU, in Triton's interpreter.
    --double-precision          Compare the new version with double-precision projections of the older version, on the
                                CPU.  Give the checkout of 0.2.1 twice to get the rounding errors of 0.2.1.
    --times N                   Also time N more runs of each projection, and print the smallest times.  Use one job.

Most settings change one part of the geometry, and the setting "all" changes everything at once.  For each setting,
the script projects random voxel values and a random sinogram.  It uses half of the pixels, in random order.  It also
runs the back projection with squared weights, which mbirtorch uses for the diagonal of the Hessian.

On a CUDA or AMD GPU, the script runs the Triton kernels and the torch functions of both versions.  The interpreter
cannot run the kernels of 0.2.1.  The option --kernels-on-cpu therefore compares the new kernels with the torch
functions of 0.2.1.
"""
import argparse
import concurrent.futures
import faulthandler
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

SEED = 1
RESULT_MARK = 'RESULT '
SIZE = (8, 24, 32)
NUM_RECON_ROWS, NUM_RECON_COLS = 30, 26
MAX_ELEVATION = 0.6             # The largest elevation of multi-axis parallel beam, in radians.

OFFSETS = {'det_channel_offset': 3.7, 'det_row_offset': -2.3}
PITCHES = {'delta_det_channel': 0.6, 'delta_det_row': 1.7}
ASPECTS = {'voxel_row_aspect': 1.6, 'voxel_slice_aspect': 2.5}
LARGE_VOXELS, SMALL_VOXELS = {'delta_voxel': 2.6}, {'delta_voxel': 0.4}
SLICE_OFFSET = {'recon_slice_offset': 4.3}

# The key 'rows' changes the number of detector rows.  The keys 'curved', 'helical', 'wide', and 'steep' are arguments
# of the function make_model.  All other keys are parameters of the model.
SETTINGS = {
    'parallel': {
        'default': {},
        'channel offset': {'det_channel_offset': 3.7},
        'channel pitch': {'delta_det_channel': 0.6},
        'row aspect': {'voxel_row_aspect': 1.6},
        'large voxels': LARGE_VOXELS,
        'small voxels': SMALL_VOXELS,
        'few rows': {'rows': 5},
        'all': {'det_channel_offset': 3.7, 'delta_det_channel': 0.6, 'voxel_row_aspect': 1.6, 'delta_voxel': 1.3}},
    'cone': {
        'default': {},
        'offsets': OFFSETS,
        'pitches': PITCHES,
        'aspects': ASPECTS,
        'large voxels': LARGE_VOXELS,
        'small voxels': SMALL_VOXELS,
        'slice offset': SLICE_OFFSET,
        'curved detector': {'curved': True},
        'helical': {'helical': True},
        'wide cone': {'wide': True},
        'few rows': {'rows': 5},
        'all but wide cone': {**OFFSETS, **PITCHES, **ASPECTS, **SLICE_OFFSET, 'delta_voxel': 0.7, 'curved': True,
                              'helical': True},
        'all': {**OFFSETS, **PITCHES, **ASPECTS, **SLICE_OFFSET, 'delta_voxel': 0.7, 'curved': True, 'helical': True,
                'wide': True}},
    'multiaxis': {
        'default': {},
        'offsets': OFFSETS,
        'pitches': PITCHES,
        'aspects': ASPECTS,
        'large voxels': LARGE_VOXELS,
        'small voxels': SMALL_VOXELS,
        'slice offset': SLICE_OFFSET,
        'steep': {'steep': True},
        'few rows': {'rows': 5},
        'all': {**OFFSETS, **PITCHES, **ASPECTS, **SLICE_OFFSET, 'delta_voxel': 0.7, 'steep': True}},
    'translation': {
        'default': {},
        'offsets': OFFSETS,
        'pitches': PITCHES,
        'aspects': ASPECTS,
        'large voxels': LARGE_VOXELS,
        'small voxels': SMALL_VOXELS,
        'wide cone': {'wide': True},
        'few rows': {'rows': 5},
        'all': {**OFFSETS, **PITCHES, **ASPECTS, 'delta_voxel': 0.7, 'wide': True}},
}
# In this setting, the footprint of a pixel covers about 1000 detector pixels.  Triton needs more than 4 minutes to
# compile one back kernel for it, in both versions, and the interpreter also takes too long.
TOO_SLOW_FOR_KERNELS = ('cone', 'all')


def settings_of(geometry, functions, chosen):
    """This function returns the names of the settings that run with these functions.  If the list ``chosen`` is not
    empty, only its settings run."""
    return [name for name in chosen or SETTINGS[geometry]
            if functions in ('torch', 'double') or (geometry, name) != TOO_SLOW_FOR_KERNELS]


def make_model(geometry, size, device, rows=None, curved=False, helical=False, wide=False, steep=False, **params):
    """This function returns a model with random view angles or random translations."""
    import mbirtorch
    random = np.random.default_rng(SEED)
    views, rows, channels = size[0], rows or size[1], size[2]
    shape = (views, rows, channels)
    angles = random.uniform(0, 2 * np.pi, views)
    # The wide cone has a full angle of 53 degrees along the detector channels.
    source_detector_dist = (1 if wide else 4) * channels
    if geometry == 'parallel':
        model = mbirtorch.ParallelBeamModel(shape, angles)
    elif geometry == 'cone':
        shifts = random.uniform(-0.3 * rows, 0.3 * rows, views) if helical else None
        model = mbirtorch.ConeBeamModel(shape, angles, source_detector_dist=source_detector_dist,
                                        source_iso_dist=0.6 * source_detector_dist, helical_z_shifts=shifts,
                                        use_curved_detector=curved)
    elif geometry == 'multiaxis':
        largest = 2 * MAX_ELEVATION if steep else MAX_ELEVATION
        elevations = random.uniform(-largest, largest, views)
        model = mbirtorch.MultiAxisParallelModel(shape, np.column_stack([angles, elevations]))
    else:
        translations = random.uniform(-0.2, 0.2, (views, 3)) * [channels, 0, rows]
        model = mbirtorch.TranslationModel(shape, translations, source_detector_dist=source_detector_dist,
                                           source_iso_dist=0.6 * source_detector_dist)
    # Without these values, the model can choose others, such as long voxels in translation CT.
    for name in ('delta_voxel', 'delta_det_channel', 'voxel_row_aspect', 'voxel_slice_aspect'):
        params.setdefault(name, 1.0)
    # The translation model has few rows of voxels, because they lie between the source and the detector.
    num_recon_rows = NUM_RECON_ROWS * channels // SIZE[2] // (4 if geometry == 'translation' else 1)
    params['recon_shape'] = (num_recon_rows, NUM_RECON_COLS * channels // SIZE[2], rows)
    model.set_params(no_warning=True, verbose=0, **params)
    model.configure_devices(devices=[device])
    return model


def adjoint_error(values, projection, sinogram, back):
    """This function returns |<Ax, y> - <x, A'y>|, divided by the product of the norms of Ax and y."""
    values, projection, sinogram, back = (array.astype(np.float64) for array in (values, projection, sinogram, back))
    difference = np.sum(projection * sinogram) - np.sum(values * back)
    return float(abs(difference) / (np.linalg.norm(projection) * np.linalg.norm(sinogram)))


def time_of(project, device):
    """This function returns the time of one projection in ms."""
    import torch
    synchronize = {'mps': torch.mps.synchronize, 'cuda': torch.cuda.synchronize}.get(device, lambda: None)
    synchronize()
    start = time.perf_counter()
    project()
    synchronize()
    return 1000 * (time.perf_counter() - start)


def run_worker(args):
    """This function computes the projections of one setting with one version, and it writes them into one file."""
    if args.time_limit:
        # If the process is still running at the time limit, this call prints the function in which it waits.
        faulthandler.dump_traceback_later(0.95 * args.time_limit, file=sys.stdout)
    if args.worker == 'interpreter':
        use_the_interpreter()
    import torch
    import mbirtorch
    from mbirtorch import projectors
    torch.set_num_threads(1)
    model = make_model(args.geometry, args.size, args.device, **SETTINGS[args.geometry][args.setting])
    recon_shape, shape = (tuple(model.get_params(key)) for key in ('recon_shape', 'sinogram_shape'))
    random = np.random.default_rng(SEED)
    num_pixels = recon_shape[0] * recon_shape[1]
    pixels = random.permutation(num_pixels)[:num_pixels // 2]
    sinogram = random.standard_normal(shape, dtype=np.float32)
    values = random.standard_normal((len(pixels), recon_shape[2]), dtype=np.float32)
    indices, sinogram_on_device, values_on_device = (
        torch.as_tensor(array, device=args.device) for array in (pixels, sinogram, values))
    projections = {
        'forward': lambda: model.sparse_forward_project(values_on_device, indices),
        'back': lambda: model.sparse_back_project(sinogram_on_device, indices),
        'squared back': lambda: model.sparse_back_project(sinogram_on_device, indices, coeff_power=2)}
    if args.worker == 'double':
        projections = double_projections(model, values_on_device, sinogram_on_device, indices)
    arrays, times = {}, {}
    for name, project in projections.items():
        arrays[name] = project().detach().cpu().numpy()
        times[name] = [time_of(project, args.device) for _ in range(args.times)]
    np.savez(args.worker_output, **arrays)
    print(RESULT_MARK + json.dumps({
        'adjoint': adjoint_error(values, arrays['forward'], sinogram, arrays['back']),
        'functions': [function.__name__ for function in model._view_batch_bodies()],
        'compile_errors': dict(getattr(projectors, '_COMPILE_ERRORS', {})), 'times': times,
        'torch': torch.__version__, 'package': os.path.dirname(mbirtorch.__file__)}), flush=True)


def double_projections(model, values, sinogram, indices):
    """This function returns projections that compute with double precision and without compilation."""
    import torch
    torch.set_default_dtype(torch.float64)
    for name, module in list(sys.modules.items()):
        if name.startswith('mbirtorch') and hasattr(module, '_F32'):
            module._F32 = torch.float64
    forward, back = model._view_batch_bodies()
    view_params = torch.as_tensor(np.asarray(model.get_params(model.get_params('view_params_name'))),
                                  dtype=torch.float64)
    geometry = model._view_batch_args()
    return {'forward': lambda: forward(values.double(), indices, view_params, **geometry),
            'back': lambda: back(sinogram.double(), indices, view_params, coeff_power=1, **geometry),
            'squared back': lambda: back(sinogram.double(), indices, view_params, coeff_power=2, **geometry)}


def use_the_interpreter():
    """This function lets the Triton kernels of mbirtorch run on the CPU."""
    import builtins
    import contextlib
    import types
    os.environ['TRITON_INTERPRET'] = '1'
    import torch
    import triton
    import triton.language as tl
    from mbirtorch import kernel_availability, triton_cone, triton_multiaxis, triton_parallel

    target = types.SimpleNamespace(warp_size=32, backend='cuda', type='cuda', arch='90')
    triton.runtime.driver.set_active(types.SimpleNamespace(get_current_target=lambda: target))
    torch.cuda.device = lambda device: contextlib.nullcontext()

    class LoopIndex(int):
        """In the interpreter, a loop index of a kernel is an int, but the kernels also call its method ``to``."""

        def to(self, dtype):
            return tl.full([], int(self), dtype)

    def loop(*args):
        return (LoopIndex(i) for i in builtins.range(*args))

    # The modules look these functions up when they are imported, before the interpreter replaces them.
    for module in (triton_cone, triton_multiaxis, triton_parallel):
        module.range = loop
        for name, function in (('_tap_range', loop), ('_tl_abs', lambda x: tl.abs(x)),
                               ('_tl_floor', lambda x: tl.math.floor(x)), ('_tl_sqrt', lambda x: tl.math.sqrt(x))):
            if hasattr(module, name):
                setattr(module, name, function)
    for name in dir(kernel_availability):
        if name.endswith('_kernel_usable') and not name.startswith('_'):
            setattr(kernel_availability, name, lambda model: (True, 'interpreter'))


def start_worker(args, folder, checkout, functions, geometry, setting):
    """This function runs one worker process and returns the path of its arrays and its other results."""
    version = 'old' if checkout == args.old else 'new'
    output = os.path.join(folder, f'{version}_{functions}_{geometry}_{setting.replace(" ", "_")}.npz')
    environment = dict(os.environ, PYTHONPATH=os.path.realpath(checkout), OMP_NUM_THREADS='1')
    environment['MBIRTORCH_DISABLE_TRITON'] = '1' if functions == 'torch' else '0'
    command = [sys.executable, os.path.abspath(__file__), checkout, checkout, '--worker', functions,
               '--worker-output', output, '--geometry', geometry, '--setting', setting, '--device', args.device,
               '--size', *map(str, args.size), '--times', str(args.times)]
    if args.time_limit:
        command += ['--time-limit', str(args.time_limit)]
    name = f'{functions} functions, {geometry}, {setting}, {checkout}'
    try:
        # The current directory must not contain a folder named mbirtorch.
        done = subprocess.run(command, env=environment, cwd=folder, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=args.time_limit)
    except subprocess.TimeoutExpired as error:
        printed = (error.stdout or b'').decode(errors='replace')
        # The first lines name the innermost functions.
        waits_in = printed[printed.find('Timeout ('):][:1500]
        raise RuntimeError(f'{name}: stopped after {args.time_limit} s\n{waits_in}')
    lines = [line for line in done.stdout.splitlines() if line.startswith(RESULT_MARK)]
    if done.returncode or not lines:
        raise RuntimeError(f'{name}:\n{done.stdout[-3000:]}')
    result = json.loads(lines[-1][len(RESULT_MARK):])
    assert result['package'].startswith(os.path.realpath(checkout)), result['package']
    return output, result


def print_comparison(title, results):
    """This function prints one line for each setting.  A difference is the largest one, relative to the largest value
    of the older version."""
    functions = [sorted({name for pair in results.values() for name in pair[i][1]['functions']}) for i in (0, 1)]
    print(f'\n{title}\n  older version: {", ".join(functions[0])}\n  new version: {", ".join(functions[1])}')
    print(f'  {"setting":18s}{"forward":>10s}{"back":>10s}{"squared":>10s}{"adjoint, old":>14s}{"new":>10s}')
    rows, compile_errors = [], []
    for setting, ((old_path, old_result), (new_path, new_result)) in results.items():
        row = []
        with np.load(old_path) as old_arrays, np.load(new_path) as new_arrays:
            for key in old_arrays:
                old, new = (arrays[key].astype(np.float64) for arrays in (old_arrays, new_arrays))
                assert old.shape == new.shape and np.isfinite(old).all() and np.isfinite(new).all(), (setting, key)
                assert np.abs(old).max() > 0, (setting, key)
                row.append(np.abs(old - new).max() / np.abs(old).max())
        rows.append(row + [old_result['adjoint'], new_result['adjoint']])
        for version, result in (('older', old_result), ('new', new_result)):
            compile_errors += [f'{setting}, {version} version, {function}: {" ".join(error.split())}'
                               for function, error in result['compile_errors'].items()]
        torch_version = new_result['torch']
    for setting, row in zip([*results, 'largest'], rows + [np.max(rows, axis=0)]):
        print(f'  {setting:18s}{row[0]:10.1e}{row[1]:10.1e}{row[2]:10.1e}{row[3]:14.1e}{row[4]:10.1e}')
    print(f'  torch {torch_version}; compile errors: {len(compile_errors) or "none"}')
    print(''.join(f'    {error}\n' for error in compile_errors), end='')
    if any(result['times']['forward'] for _, result in next(iter(results.values()))):
        print(f'  {"smallest time in ms":22s}{"forward":>9s}{"new":>9s}{"back":>16s}{"new":>9s}')
        for setting, ((_, old), (_, new)) in results.items():
            line = ''
            for name in ('forward', 'back'):
                old_ms, new_ms = min(old['times'][name]), min(new['times'][name])
                line += f'{old_ms:9.1f}{new_ms:9.1f} {100 * new_ms / old_ms:4.0f}%  '
            print(f'  {setting:22s}{line}')
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('old')
    parser.add_argument('new')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--size', type=int, nargs=3, default=list(SIZE))
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--times', type=int, default=0)
    parser.add_argument('--functions', nargs='+', choices=['torch', 'triton'], default=['torch', 'triton'])
    parser.add_argument('--kernels-on-cpu', action='store_true')
    parser.add_argument('--double-precision', action='store_true')
    parser.add_argument('--time-limit', type=float)
    parser.add_argument('--geometry', nargs='+', choices=list(SETTINGS), default=list(SETTINGS))
    parser.add_argument('--setting', nargs='+')
    parser.add_argument('--worker')
    parser.add_argument('--worker-output')
    args = parser.parse_args()
    if args.worker:
        args.geometry, = args.geometry
        args.setting, = args.setting
        run_worker(args)
        return

    with_kernels = [name for name in args.geometry if name != 'translation']
    # Each comparison consists of a title, a geometry, and the functions of the older and of the newer version.
    comparisons = []
    if args.device.startswith('cuda') and 'triton' in args.functions:
        comparisons += [('Triton kernels', name, 'triton', 'triton') for name in with_kernels]
    if 'torch' in args.functions:
        comparisons += [('torch functions', name, 'torch', 'torch') for name in args.geometry]
    if args.double_precision:
        comparisons = [('double precision and torch functions', name, 'double', 'torch') for name in args.geometry]
    if args.kernels_on_cpu:
        comparisons += [('torch functions of the older version and Triton kernels of the new one', name, 'torch',
                         'interpreter') for name in with_kernels]
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        workers = {}
        for _, geometry, *functions in comparisons:
            for setting in settings_of(geometry, functions[1], args.setting):
                for checkout, name in zip((args.old, args.new), functions):
                    key = checkout, name, geometry, setting
                    if key not in workers:
                        workers[key] = pool.submit(start_worker, args, folder, *key)
        failures = []
        for title, geometry, old_functions, new_functions in comparisons:
            results = {}
            for setting in settings_of(geometry, new_functions, args.setting):
                pair = (workers[args.old, old_functions, geometry, setting],
                        workers[args.new, new_functions, geometry, setting])
                errors = [str(worker.exception()) for worker in pair if worker.exception()]
                failures += errors
                if not errors:
                    results[setting] = tuple(worker.result() for worker in pair)
            if results:
                print_comparison(f'{geometry}, {title}, {args.device}, {"x".join(map(str, args.size))}', results)
    if failures:
        sys.exit('\n'.join(['These settings failed:', *failures]))


if __name__ == '__main__':
    main()
