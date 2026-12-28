"""Time the projections of mbirtorch 0.2.1 and of greg_dev on a Mac, on the CPU and on the GPU (MPS).

Usage: python time_projections_on_mac.py <empty folder for temporary files> [--devices cpu mps]
           [--variants 0.2.1 tensors floats bag final] [--groups projections recons others final]

The script compares these variants:
  0.2.1     mbirtorch at BASE_COMMIT.
  tensors   greg_dev at NEW_COMMIT.  Its compiled functions get the geometry values as tensors.
  floats    The same greg_dev, but the parallel back projection gets these values as floats.
  bag       The same greg_dev, but the parallel back projection uses torch's embedding_bag.  It
            is not compiled.
  final     greg_dev at FINAL_COMMIT.  The group 'final' compares it with 0.2.1.

Each run of a variant is its own process.  The processes run one after another.  Every round
runs the variants in another order, so a slow period of the computer affects all of them.
"""
import argparse
import json
import os
import subprocess
import sys
import time

REPOSITORY = 'https://github.com/cabouman/mbirtorch.git'
BASE_COMMIT = 'ae82c8f'
NEW_COMMIT = '5826e4b'
FINAL_COMMIT = '6491004'
VARIANTS = {'0.2.1': BASE_COMMIT, 'tensors': NEW_COMMIT, 'floats': NEW_COMMIT, 'bag': NEW_COMMIT,
            'final': FINAL_COMMIT}

SMALL, LARGE = (128, 112, 96), (200, 208, 160)      # views x rows x channels
# Each case is (geometry, operation, size, number of timed calls).  The nightly tests use a pixel
# size of 1 and no detector offset.  The geometry 'parallel_scan' uses PIXEL_SIZE and OFFSET, and
# 'cone_scan' uses OFFSET.  The size of the 'denoiser' is the shape of its volume.
CASES = {
    'projections': [('parallel', 'back', SMALL, 10), ('parallel', 'back', LARGE, 6),
                    ('parallel_scan', 'back', SMALL, 10), ('parallel_scan', 'back', LARGE, 6),
                    ('parallel', 'forward', SMALL, 6)],
    # A 'recon' repeats the same scan.  Each 'new scan' has a new detector offset and pixel size.
    # For the denoiser, it has a new noise level.
    'recons': [('parallel_scan', 'recon', SMALL, 3), ('parallel_scan', 'new scan', SMALL, 3)],
    # These cases compare 0.2.1 with greg_dev on MPS, where no nightly test runs.
    'others': [(geometry, op, size, 5)
               for geometry, size in (('cone', SMALL), ('multiaxis', SMALL),
                                      ('translation', (15, 257, 257)))
               for op in ('forward', 'back')],
    'final': [(geometry, op, size, 4)
              for geometry, size in (('parallel', SMALL), ('parallel', LARGE), ('cone', SMALL),
                                     ('cone', LARGE), ('multiaxis', SMALL), ('multiaxis', LARGE),
                                     ('translation', (15, 257, 257)))
              for op in ('forward', 'back')]
             + [(geometry, op, size, 3)
                for geometry in ('parallel_scan', 'cone_scan', 'denoiser')
                for size in (SMALL, LARGE) for op in ('recon', 'new scan')]}
PIXEL_SIZE, OFFSET = 0.8, 1.3
RECON_ITERATIONS = 3
NOISE_LEVEL, DENOISER_ITERATIONS = 0.1, 10
RESULT_MARK = 'RESULT '


def make_model(geometry, size, pixel_size=PIXEL_SIZE, offset=OFFSET):
    """This function builds the same model as the nightly test of that geometry."""
    import mbirtorch
    import numpy as np
    views, rows, channels = size
    angles = np.linspace(0, np.pi, views, endpoint=False)
    if geometry in ('parallel', 'parallel_scan'):
        model = mbirtorch.ParallelBeamModel(size, angles)
        if geometry == 'parallel_scan':
            model.set_params(delta_det_channel=pixel_size, delta_det_row=pixel_size,
                             delta_voxel=pixel_size, det_channel_offset=offset,
                             recon_shape=(channels, channels, rows), no_warning=True)
        return model
    if geometry in ('cone', 'cone_scan'):
        distance = 4.0 * channels
        model = mbirtorch.ConeBeamModel(size, angles, source_detector_dist=distance,
                                        source_iso_dist=distance / 2)
        model.set_params(recon_shape=(channels, channels, rows), no_warning=True)
        if geometry == 'cone_scan':
            model.set_params(det_channel_offset=offset, no_warning=True)
        return model
    if geometry == 'multiaxis':
        elevation = np.full(views, np.deg2rad(25.0))
        model = mbirtorch.MultiAxisParallelModel(size, np.column_stack([angles, elevation]))
        model.set_params(recon_shape=(channels, channels, rows), no_warning=True)
        return model
    source_detector_dist, source_iso_dist, pitch = 190000.0, 70000.0, 75.0
    voxel = pitch * source_iso_dist / source_detector_dist
    vectors = mbirtorch.gen_translation_vectors(5, 3, channels * voxel / 4, rows * voxel / 2)
    model = mbirtorch.TranslationModel((len(vectors), rows, channels), vectors,
                                       source_detector_dist=source_detector_dist,
                                       source_iso_dist=source_iso_dist)
    model.set_params(delta_det_channel=pitch, delta_det_row=pitch, delta_voxel=voxel,
                     voxel_row_aspect=1.0, voxel_slice_aspect=1.0,
                     recon_shape=(40, channels, rows), no_warning=True)
    return model


def use_floats_in_parallel_back():
    """This function gives the parallel back projection its geometry values as floats."""
    from mbirtorch import parallel_beam, projectors
    parallel_beam._parallel_back_view_batch._mbirtorch_float_geometry = True
    pad = projectors.back_at_min_pixel_width

    def pad_and_keep_attribute(compiled, min_width):
        wrapped = pad(compiled, min_width)
        wrapped._mbirtorch_float_geometry = getattr(compiled, '_mbirtorch_float_geometry', False)
        return wrapped

    projectors.back_at_min_pixel_width = pad_and_keep_attribute


def back_project_with_embedding_bag(
        sino_batch, pixel_indices, view_params_batch, num_rows, num_cols, num_channels,
        delta_det_channel, det_channel_offset, delta_voxel, delta_voxel_row, det_channel_radius,
        det_row_radius, vox_slice_radius, coeff_power=1, slice_start=0, band_slices=None,
        plan=None):
    """This function computes the parallel back projection of one batch of views.

    The function gives the same result as ``_parallel_back_view_batch`` of mbirtorch.  Each pixel
    of the result is a weighted sum of detector channels, and embedding_bag computes these sums.
    """
    import torch
    from mbirtorch.horizontal_fan import tap_weights
    from mbirtorch.parallel_beam import _parallel_hfan_math
    n_p, centers, W_p_c, weight_scale = _parallel_hfan_math(
        pixel_indices, view_params_batch, num_rows, num_cols, num_channels, delta_det_channel,
        det_channel_offset, delta_voxel, delta_voxel_row)
    centers = centers.to(torch.int64)
    num_views, num_pixels = n_p.shape
    # Row v * num_channels + n of this array holds channel n of view v.
    channels = sino_batch.permute(0, 2, 1).reshape(num_views * num_channels, -1)
    first = torch.arange(num_views, device=n_p.device)[:, None] * num_channels
    taps = [tap_weights(n_p, centers + offset, W_p_c, weight_scale, num_channels)
            for offset in range(-det_channel_radius, det_channel_radius + 1)]
    weights = torch.stack([A for A, _ in taps], dim=-1).transpose(0, 1).reshape(num_pixels, -1)
    indices = torch.stack([first + n for _, n in taps], dim=-1).transpose(0, 1)
    return torch.nn.functional.embedding_bag(
        indices.reshape(num_pixels, -1), channels, per_sample_weights=weights ** coeff_power,
        mode='sum')


def use_embedding_bag_in_parallel_back():
    """This function replaces the parallel back projection of mbirtorch."""
    from mbirtorch import parallel_beam
    back_project_with_embedding_bag._mbirtorch_no_compile = True
    parallel_beam._parallel_back_view_batch = back_project_with_embedding_bag


def steps_of_new_scans(round_number):
    """This function returns the changes of the parameter values of the new scans.  The compiled
    code of each round stays on the disk, so every round needs other values."""
    return (0.001 * number for number in range(100 * round_number, 100 * round_number + 100))


def prepare_denoiser(op, size, device, round_number):
    """This function returns a function that denoises a random volume once."""
    import mbirtorch
    import numpy as np
    image = np.random.default_rng(0).random(size, dtype=np.float32)
    denoiser = mbirtorch.QGGMRFDenoiser(size)
    denoiser.set_params(verbose=0, no_warning=True)
    denoiser.configure_devices(devices=[device])
    steps = steps_of_new_scans(round_number)

    def denoise():
        np.random.seed(0)
        sigma = NOISE_LEVEL + (next(steps) if op == 'new scan' else 0)
        return denoiser.denoise(image, sigma_noise=sigma, max_iterations=DENOISER_ITERATIONS,
                                stop_threshold_change_pct=0.0, print_logs=False,
                                logfile_path=None)[0]
    return denoise


def prepare(geometry, op, size, device, round_number):
    """This function returns a function that runs the operation once."""
    import mbirtorch
    import numpy as np

    def make(**scan):
        model = make_model(geometry, size, **scan)
        model.set_params(verbose=0, no_warning=True)
        model.configure_devices(devices=[device])
        return model

    def recon(model):
        np.random.seed(0)
        return model.recon(sinogram, weights=weights, max_iterations=RECON_ITERATIONS,
                           stop_threshold_change_pct=0.0, print_logs=False, logfile_path=None)[0]

    if geometry == 'denoiser':
        return prepare_denoiser(op, size, device, round_number)
    model = make()
    recon_shape = tuple(int(n) for n in model.get_params('recon_shape'))
    sinogram_shape = tuple(int(n) for n in model.get_params('sinogram_shape'))
    random = np.random.default_rng(0)
    sinogram = random.random(sinogram_shape, dtype=np.float32)
    weights = random.uniform(0.5, 1.5, size=sinogram_shape).astype(np.float32)
    pixels = mbirtorch.gen_full_indices(recon_shape, use_ror_mask=model.get_params('use_ror_mask'))
    if op == 'forward':
        voxels = model._shard_recon(
            random.standard_normal((len(pixels), recon_shape[2]), dtype=np.float32))
        return lambda: model.sparse_forward_project(voxels, pixels)
    if op == 'back':
        views = model._shard_sinogram(sinogram)
        return lambda: model.sparse_back_project(views, pixels)
    if op == 'recon':
        return lambda: recon(model)

    steps = steps_of_new_scans(round_number)

    def new_scan():
        step = next(steps)
        return recon(make(pixel_size=PIXEL_SIZE + step, offset=OFFSET + step))
    return new_scan


def run_worker(checkout, variant, device, cases, output, round_number):
    """This function times the cases with one variant and prints one line per case."""
    import numpy as np
    import torch
    import mbirtorch
    from mbirtorch import projectors
    assert os.path.realpath(mbirtorch.__file__).startswith(os.path.realpath(checkout))
    if variant == 'floats':
        use_floats_in_parallel_back()
    if variant == 'bag':
        use_embedding_bag_in_parallel_back()

    def timed(run):
        if device == 'mps':
            torch.mps.synchronize()
        start = time.perf_counter()
        result = run()
        if device == 'mps':
            torch.mps.synchronize()
        return 1000 * (time.perf_counter() - start), result

    for number, (geometry, op, size, calls) in enumerate(cases):
        # Torch compiles a float as a constant when it first sees it.  After a second value, it
        # compiles other code, in which the float is an input.  A usual process has one geometry,
        # so each case starts without compiled code.
        torch.compiler.reset()
        projectors._COMPILE_CACHE.clear()
        run = prepare(geometry, op, size, device, round_number)
        first, result = timed(run)
        if output and op != 'new scan':
            values = result.detach().cpu().numpy() if hasattr(result, 'detach') else result
            np.save(f'{output}_{number}.npy', np.asarray(values))
        times = [timed(run)[0] for _ in range(calls)]
        print(RESULT_MARK + json.dumps({
            'case': f'{geometry} {op} ' + 'x'.join(str(n) for n in size), 'number': number,
            'first_ms': first, 'times_ms': times, 'load': os.getloadavg()[0],
            'torch': torch.__version__, 'compile_errors': list(projectors._COMPILE_ERRORS)}),
            flush=True)


def run_variant(folder, variant, device, cases_name, round_number):
    """This function runs one variant in a new process and returns its results."""
    checkout = os.path.join(folder, VARIANTS[variant])
    environment = dict(os.environ, PYTHONPATH=checkout, PYTHONUNBUFFERED='1',
                       TORCHINDUCTOR_CACHE_DIR=os.path.join(folder, 'cache_' + variant))
    output = os.path.join(folder, f'{variant}_{device}_{cases_name}') if round_number == 0 else ''
    command = [sys.executable, os.path.abspath(__file__), folder, '--worker', checkout,
               '--worker-variant', variant, '--worker-device', device,
               '--worker-cases', cases_name, '--worker-output', output,
               '--worker-round', str(round_number)]
    # The current directory must not contain a folder named mbirtorch.
    done = subprocess.run(command, env=environment, cwd=folder, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = [line for line in done.stdout.splitlines() if line.startswith(RESULT_MARK)]
    if done.returncode or not lines:
        print(f'{variant} on {device} failed:\n{done.stdout[-3000:]}')
    return [json.loads(line[len(RESULT_MARK):]) for line in lines]


def largest_difference(folder, variant, device, cases_name, number):
    """This function returns the largest difference from the output of 0.2.1, divided by the
    largest value of 0.2.1."""
    import numpy as np
    paths = [os.path.join(folder, f'{name}_{device}_{cases_name}_{number}.npy')
             for name in (variant, '0.2.1')]
    if not all(os.path.exists(path) for path in paths):
        return float('nan')
    new, old = (np.load(path).astype(np.float64) for path in paths)
    return float(np.abs(new - old).max() / np.abs(old).max())


def print_table(folder, results, device, cases_name, variants):
    """This function prints the times of all variants, one line per case and variant."""
    names = {row['number']: row['case'] for rows in results.values() for row in rows}
    print(f'\n{device}, {cases_name}: smallest time of each round in ms, then the smallest of all '
          'rounds, its ratio to 0.2.1, and the largest difference of the output from 0.2.1')
    for number, name in sorted(names.items()):
        smallest_old = None
        for variant in variants:
            rounds = [min(row['times_ms']) for (v, _), rows in sorted(results.items())
                      for row in rows if v == variant and row['number'] == number]
            if not rounds:
                continue
            smallest_old = smallest_old or min(rounds)
            difference = largest_difference(folder, variant, device, cases_name, number)
            print(f'  {name:32s} {variant:8s} ' + ' '.join(f'{t:8.1f}' for t in rounds)
                  + f' | {min(rounds):8.1f}  {min(rounds) / smallest_old:5.2f}  {difference:.1e}')
    errors = {error for rows in results.values() for row in rows for error in row['compile_errors']}
    loads = [row['load'] for rows in results.values() for row in rows]
    print(f'  compile errors: {sorted(errors) or "none"};  load average {min(loads):.1f} to '
          f'{max(loads):.1f};  torch {next(r["torch"] for rows in results.values() for r in rows)}',
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--devices', nargs='+', default=['cpu', 'mps'])
    parser.add_argument('--variants', nargs='+', default=['0.2.1', 'tensors', 'floats'])
    parser.add_argument('--groups', nargs='+', default=list(CASES), choices=list(CASES))
    parser.add_argument('--worker')
    parser.add_argument('--worker-variant')
    parser.add_argument('--worker-device')
    parser.add_argument('--worker-cases')
    parser.add_argument('--worker-output', default='')
    parser.add_argument('--worker-round', type=int, default=0)
    args = parser.parse_args()
    folder = os.path.abspath(args.folder)
    if args.worker:
        run_worker(args.worker, args.worker_variant, args.worker_device,
                   CASES[args.worker_cases], args.worker_output, args.worker_round)
        return

    plans = [(device, 'projections', args.variants, 3) for device in args.devices]
    plans += [(device, 'recons', args.variants, 2) for device in args.devices]
    if 'mps' in args.devices:
        plans.append(('mps', 'others', ['0.2.1', 'tensors'], 2))
        plans.append(('mps', 'final', ['0.2.1', 'final'], 2))
    plans = [plan for plan in plans if plan[1] in args.groups]

    clone = os.path.join(folder, 'clone')
    if not os.path.exists(clone):
        subprocess.run(['git', 'clone', '--quiet', '--no-checkout', REPOSITORY, clone], check=True)
    for commit in dict.fromkeys(VARIANTS[variant] for plan in plans for variant in plan[2]):
        if not os.path.exists(os.path.join(folder, commit)):
            subprocess.run(['git', '-C', clone, 'worktree', 'add', '--quiet', '--detach',
                            os.path.join(folder, commit), commit], check=True)

    start = time.time()
    for device, cases_name, variants, rounds in plans:
        results = {}
        for round_number in range(rounds):
            shift = round_number % len(variants)
            for variant in variants[shift:] + variants[:shift]:
                results[variant, round_number] = run_variant(folder, variant, device, cases_name,
                                                             round_number)
        if any(results.values()):
            print_table(folder, results, device, cases_name, variants)
    print(f'\ntotal time {time.time() - start:.0f} s')


if __name__ == '__main__':
    main()
