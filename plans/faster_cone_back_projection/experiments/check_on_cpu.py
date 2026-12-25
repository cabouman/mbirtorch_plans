"""This script compares the test back kernels with mbirtorch's torch back projection on small scans on the CPU.

The Triton kernels run in Triton's interpreter.  The shared-memory kernel runs in a CPU build of its source.
Everything else is the code that runs on the GPU, including the batches of views and the sums over batches.
Usage: python check_on_cpu.py        (needs torch, triton, mbirtorch, and g++)
"""
import ctypes
import functools
import os
import subprocess
import tempfile

os.environ['TRITON_INTERPRET'] = '1'
import numpy as np
import torch

import back_kernels
import mbirtorch
from back_kernels import CUDA_SOURCE, KERNELS, GpuTimer, use_kernel
from mbirtorch.cone_beam import _cone_back_view_batch

# The torch back projection itself differs from a float64 evaluation by up to 1.2e-5 for scans with 270 rows.
TOLERANCE = 3e-5
BUILD_DIR = tempfile.mkdtemp()
C_TYPES = {torch.float32: ctypes.POINTER(ctypes.c_float), torch.int32: ctypes.POINTER(ctypes.c_int)}


@functools.lru_cache(maxsize=None)
def build_for_cpu(tile):
    """This function replaces compile_shared_memory_kernel.  It returns a function that runs the CPU build."""
    library = os.path.join(BUILD_DIR, '_'.join(str(value) for _, value in tile) + '.so')
    subprocess.run(['g++', '-O2', '-std=c++17', '-shared', '-fPIC', '-mfma', '-Wall', '-Wno-unknown-pragmas',
                    *(f'-D{name}={value}' for name, value in tile), '-x', 'c++', CUDA_SOURCE, '-o', library],
                   check=True)
    kernel = ctypes.CDLL(library).shared_memory_back_cpu

    def run(grid, block, args):
        sizes = dict(tile)
        assert block == (sizes['BLOCK_P'] * back_kernels.THREADS_PER_PIXEL, 1, 1)
        kernel(*(ctypes.cast(x.data_ptr(), C_TYPES[x.dtype]) if torch.is_tensor(x)
                 else ctypes.c_double(x) if isinstance(x, float) else ctypes.c_int(x) for x in args))
    return run


def small_model(shape, curved, helical):
    """This function returns a cone beam model with the proportions of the nightly case."""
    views, _, channels = shape
    shifts = np.linspace(-0.15, 0.15, views).astype(np.float32) * channels if helical else None
    model = mbirtorch.ConeBeamModel(shape, np.linspace(0, 2 * np.pi, views, endpoint=False) + 0.3,
                                    source_detector_dist=4.0 * channels, source_iso_dist=2.0 * channels,
                                    helical_z_shifts=shifts, use_curved_detector=curved, compile_mode='off')
    model.set_params(no_warning=True, verbose=0)
    model.configure_devices(devices=['cpu'])
    model.view_batch_size = 2           # The scans have 5 views, so each projection adds three batches.
    return model


def relative_difference(a, b):
    return float((a - b).abs().max() / b.abs().max())


def report(what, difference):
    verdict = 'pass' if difference <= TOLERANCE else 'FAIL'          # NaN also fails.
    print(f'{what}: largest relative difference {difference:.1e}, {verdict}', flush=True)


def check(shape, names):
    """This function prints the largest difference of each kernel over four kinds of scan."""
    worst = {name: 0.0 for name in names}
    for curved in (False, True):
        for helical in (False, True):
            model = small_model(shape, curved, helical)
            sino = torch.rand(shape, generator=torch.Generator().manual_seed(0))
            pixels = mbirtorch.gen_full_indices(model.get_params('recon_shape'))
            subset = np.sort(np.random.default_rng(0).permutation(pixels)[:len(pixels) // 3])
            reference = {len(p): _cone_back_view_batch(
                sino, torch.as_tensor(p, dtype=torch.int64),
                torch.as_tensor(model.get_params('view_params_array'), dtype=torch.float32),
                **model._view_batch_args()) for p in (pixels, subset)}
            for name in names:
                use_kernel(model, name, GpuTimer())
                for p in (pixels, subset):
                    result = model.sparse_back_project(sino, p)
                    worst[name] = max(worst[name], relative_difference(result, reference[len(p)]))
    for name, value in worst.items():
        report(f'{name}, scans of size {shape}', value)


def trapezoid(width, distance):
    """This function returns the footprint weight of a detector cell at ``distance`` from the center."""
    return np.clip((width + 1) / 2 - np.abs(distance), 0, np.minimum(width, 1))


def check_half_rows(names):
    """This function checks voxels that project exactly between two detector rows, and voxels outside the detector.

    Float rounding can change the center row of such a voxel, so these voxels test the range of stored rows.  The
    geometry arrays are made by hand for one view, and the reference is a float64 evaluation of the weights.
    """
    rows, channels, slices, columns = 144, 16, 128, 64
    rng = np.random.default_rng(0)
    channel, channel_width = rng.uniform(3, channels - 4, columns).astype(np.float32), 1.25
    first_row, row_width = 0.5 * rng.integers(-80, 80, columns), rng.choice([0.5, 0.875, 1.0, 1.125], columns)
    center = np.round(channel).astype(int)
    sino = torch.rand((1, rows, channels), generator=torch.Generator().manual_seed(0))

    y = sino[0].double().numpy()
    row_values = sum(trapezoid(channel_width, channel - (center + tap)) * y[:, center + tap] for tap in (-1, 0, 1))
    position = first_row + row_width * np.arange(slices)[:, None]                          # (slices, columns)
    reference = 0.0
    for tap in (-1, 0, 1):
        row = np.floor(position + 0.5).astype(int) + tap
        values = np.take_along_axis(row_values, np.clip(row, 0, rows - 1), 0) * ((row >= 0) & (row < rows))
        reference = reference + trapezoid(row_width, position - row) * values
    reference = torch.as_tensor(reference.T)

    ones = np.ones(columns)
    arrays = [torch.as_tensor(np.asarray(x, dtype=np.float32))[None] for x in
              (channel, center, channel_width * ones, ones, first_row, row_width, 0 * ones)]
    arrays[1] = arrays[1].int()
    original = back_kernels._geometry_arrays
    back_kernels._geometry_arrays = lambda *_: [*arrays, torch.zeros(1)]
    for name in names:
        result = back_kernels._back_function(name, GpuTimer())(
            sino, torch.arange(columns), torch.zeros(1, 2), num_rows_r=rows, num_channels=channels, num_slices=slices,
            delta_voxel_slice=1.0, source_detector_dist=100.0, det_channel_radius=1, det_row_radius=1)
        report(f'{name}, voxels between two rows', relative_difference(result, reference))
    back_kernels._geometry_arrays = original


if __name__ == '__main__':
    back_kernels.compile_shared_memory_kernel = build_for_cpu
    shared = [name for name in KERNELS if name.startswith('shared')]
    check_half_rows([name for name in KERNELS if name != 'today'])
    check((5, 100, 96), shared)
    check((5, 270, 128), shared)
    check((5, 144, 16), ['short_formulas', 'buffer'])
