"""This script tests two options of the cone beam kernels on an AMD GPU.

mbirtorch uses the options only on the MI200 series.  The script shows if they also help on another AMD GPU, for example
an MI300.  The options are:

- "center": the back kernel reads the center channel again instead of a channel with a footprint weight of zero.
- "3 waves": the back kernel uses the Triton option waves_per_eu=3, which gives each thread more registers.

The script measures the back projection of one VCD subset for two voxel sizes, and then a reconstruction.  It also
compares two forms of the addition in the forward kernel: Triton's atomic addition, and the assembly instruction that
mbirtorch uses on the MI200 series.

Usage: python time_amd_options.py [--size VIEWS ROWS CHANNELS] [--repeats N] [--iterations N]

The installed mbirtorch must contain the code of the branch greg_dev.  With the default size, the script needs one GPU
with at least 32 GB of memory, and it takes about 15 minutes on an MI210.
"""
import argparse
import time

import numpy as np
import torch

import mbirtorch
from mbirtorch import triton_cone

# Each variant has a value for REUSE_CENTER and a value for waves_per_eu.
VARIANTS = {'neither': (False, None), 'center': (True, None), '3 waves': (False, 3), 'both': (True, 3)}
NUM_SUBSETS = 128
SEED = 1


class TimedKernel:
    """This class replaces the options of a kernel, and it can measure the time of the launches."""

    def __init__(self, kernel, change_options):
        self.kernel, self.change_options = kernel, change_options
        self.measure, self.seconds = False, 0.0

    def __getitem__(self, grid):
        def launch(*args, **options):
            self.change_options(options)
            if not self.measure:
                return self.kernel[grid](*args, **options)
            torch.cuda.synchronize()
            start = time.perf_counter()
            self.kernel[grid](*args, **options)
            torch.cuda.synchronize()
            self.seconds += time.perf_counter() - start
        return launch


def back_options(variant):
    """This function returns a function that sets the two options of the back kernel."""
    reuse_center, waves = VARIANTS[variant]

    def change(options):
        options['REUSE_CENTER'] = reuse_center
        options.pop('waves_per_eu', None)
        if waves and options['GROUPS'] >= triton_cone.CONE_BACK_MI200_MIN_GROUPS:
            options['waves_per_eu'] = waves
    return change


def forward_options(assembly):
    """This function returns a function that selects the form of the addition in the forward kernel."""
    def change(options):
        options['ADD_ASSEMBLY'] = assembly
    return change


def make_model(size, voxel_scale):
    """This function returns the cone beam model of the nightly, with voxels that are larger by the given factor."""
    views, _, channels = size
    model = mbirtorch.ConeBeamModel(size, np.linspace(0, 2 * np.pi, views, endpoint=False),
                                    source_detector_dist=4 * channels, source_iso_dist=2 * channels)
    if voxel_scale != 1:
        shape = [max(1, int(n / voxel_scale)) for n in model.get_params('recon_shape')]
        model.set_params(no_warning=True, delta_voxel=voxel_scale * model.get_params('delta_voxel'), recon_shape=shape)
    model.set_params(no_warning=True, verbose=0)
    model.configure_devices(devices=[args.device])
    return model


def print_rows(title, unit, times, arrays):
    """This function prints the smallest time of each variant, relative to the first variant, and the largest
    difference from the array of the first variant."""
    print(f'\n{title}')
    first = next(iter(times))
    for name, values in times.items():
        difference = float((arrays[name] - arrays[first]).abs().max() / arrays[first].abs().max())
        print(f'  {name:18s}{min(values):9.3f} {unit}  {100 * min(values) / min(times[first]):4.0f}%   '
              f'all: {" ".join(f"{value:.3f}" for value in values)}   difference {difference:.1e}', flush=True)


def time_kernel(title, name, variants, project):
    """This function measures all launches of one kernel in a projection, for several variants of its options."""
    kernel = getattr(triton_cone, name)
    timed = {variant: TimedKernel(kernel, change) for variant, change in variants.items()}
    times, arrays = {variant: [] for variant in variants}, {}
    for repeat in range(args.repeats + 1):
        for variant, replacement in timed.items():
            setattr(triton_cone, name, replacement)
            # The first projection compiles the kernel, so its time does not count.
            replacement.measure, replacement.seconds = repeat > 0, 0.0
            result = project()
            if repeat == 0:
                arrays[variant] = result.detach().clone()
            else:
                times[variant].append(1000 * replacement.seconds)
    setattr(triton_cone, name, kernel)
    print_rows(title, 'ms', times, arrays)


def time_reconstructions(model, sinogram):
    """This function measures the time of a reconstruction for the variants of the back kernel."""
    kernel = triton_cone._cone_back_kernel
    times, arrays = {variant: [] for variant in VARIANTS}, {}
    # The first round compiles the code, so its times do not count.  The last round has the opposite order, so a slow
    # change of the clock rate affects all variants alike.
    for number, order in enumerate((list(VARIANTS), list(VARIANTS), list(VARIANTS)[::-1])):
        for variant in order:
            triton_cone._cone_back_kernel = TimedKernel(kernel, back_options(variant))
            np.random.seed(SEED)
            torch.cuda.synchronize()
            start = time.perf_counter()
            recon, _ = model.recon(sinogram, max_iterations=args.iterations, stop_threshold_change_pct=0)
            torch.cuda.synchronize()
            if number:
                times[variant].append(time.perf_counter() - start)
            arrays[variant] = torch.as_tensor(recon)
    triton_cone._cone_back_kernel = kernel
    print_rows(f'Reconstruction, {args.iterations} iterations', 's', times, arrays)


def main():
    device = args.device
    target = triton_cone.triton.runtime.driver.active.get_current_target()
    print(f'GPU {target.arch}, torch {torch.__version__}, triton {triton_cone.triton.__version__}, '
          f'mbirtorch {mbirtorch.__file__}')
    size = tuple(args.size)
    random = torch.Generator(device).manual_seed(SEED)
    sinogram = torch.rand(size, generator=random, device=device)
    for voxel_scale in (1, 2):
        model = make_model(size, voxel_scale)
        recon_shape = model.get_params('recon_shape')
        num_pixels = recon_shape[0] * recon_shape[1]
        pixels = torch.randperm(num_pixels, generator=random, device=device)[:max(1, num_pixels // NUM_SUBSETS)]
        pixels = pixels.sort().values
        values = torch.rand((len(pixels), recon_shape[2]), generator=random, device=device)
        voxels = f'{len(pixels)} pixels, voxels with {voxel_scale} times the default size'
        time_kernel(f'Back kernel, {voxels}', '_cone_back_kernel', {name: back_options(name) for name in VARIANTS},
                    lambda: model.sparse_back_project(sinogram, pixels))
        time_kernel(f'Forward kernel, {voxels}', '_cone_forward_kernel',
                    {'atomic addition': forward_options(False), 'assembly': forward_options(True)},
                    lambda: model.sparse_forward_project(values, pixels))
    if args.iterations:
        time_reconstructions(make_model(size, 1), sinogram)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, nargs=3, default=[1024, 1008, 992])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    main()
