"""This script compares the test kernels with mbirtorch's torch projections on small scans on the CPU.

The Triton kernels run in Triton's interpreter.  The CUDA C++ kernels run in CPU builds of their sources.
Everything else is the code that runs on the GPU, including the batches of views and the sums over batches.
Usage: python check_on_cpu.py        (needs torch, triton, mbirtorch, and g++)
"""
import ctypes
import functools
import itertools
import os
import subprocess
import tempfile

os.environ['TRITON_INTERPRET'] = '1'
import numpy as np
import torch

import mbirtorch
import test_kernels
from mbirtorch.cone_beam import _cone_back_view_batch, _cone_forward_view_batch
from test_kernels import BACK_KERNELS, FOLDER, FORWARD_KERNELS, GpuTimer, use_kernel

# The torch back projection itself differs from a float64 evaluation by up to 1.2e-5 for scans with 270 rows.
TOLERANCE = 3e-5
BUILD_DIR = tempfile.mkdtemp()
C_TYPES = {torch.float32: ctypes.POINTER(ctypes.c_float), torch.int32: ctypes.POINTER(ctypes.c_int)}


@functools.lru_cache(maxsize=None)
def build_for_cpu(name, tile):
    """This function replaces compile_shared_memory_kernel.  It returns a function that runs the CPU build."""
    library = os.path.join(BUILD_DIR, '_'.join([name, *(str(value) for _, value in tile)]) + '.so')
    subprocess.run(['g++', '-O2', '-std=c++17', '-shared', '-fPIC', '-mfma', '-Wall', '-Wno-unknown-pragmas',
                    f'-I{FOLDER}', *(f'-D{key}={value}' for key, value in tile), '-x', 'c++',
                    test_kernels.cuda_source_path(name), '-o', library], check=True)
    kernel = getattr(ctypes.CDLL(library), f'{name}_cpu')

    def run(grid, block, args):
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
    """This function prints the largest difference of each kernel over four kinds of scan.

    All kernels in ``names`` project in the same direction.  They project all pixels and then a third of the pixels.
    """
    back = names[0] in BACK_KERNELS
    worst = {name: 0.0 for name in names}
    for curved, helical in itertools.product((False, True), repeat=2):
        model = small_model(shape, curved, helical)
        view_params = torch.as_tensor(model.get_params('view_params_array'), dtype=torch.float32)
        recon_shape = model.get_params('recon_shape')
        pixels = mbirtorch.gen_full_indices(recon_shape)
        subset = np.sort(np.random.default_rng(0).permutation(pixels)[:len(pixels) // 3])
        for p in (pixels, subset):
            values = torch.rand(shape if back else (len(p), recon_shape[2]), generator=torch.Generator().manual_seed(0))
            reference = (_cone_back_view_batch if back else _cone_forward_view_batch)(
                values, torch.as_tensor(p, dtype=torch.int64), view_params, **model._view_batch_args())
            for name in names:
                use_kernel(model, name, GpuTimer())
                result = (model.sparse_back_project if back else model.sparse_forward_project)(values, p)
                worst[name] = max(worst[name], relative_difference(result, reference))
    for name, value in worst.items():
        report(f'{name}, scans of size {shape}', value)


def trapezoid(width, distance):
    """This function returns the footprint weight of a detector cell at ``distance`` from the center."""
    return torch.clamp((width + 1) / 2 - distance.abs(), torch.zeros(()), torch.clamp(width, max=1.0))


def check_half_rows(names):
    """This function checks voxels that project exactly between two detector rows, and voxels outside the detector.

    Float rounding can change the center row of such a voxel, or the center slice of such a row.  These voxels therefore
    test the range of values that a block stores.  The geometry arrays are made by hand for one view, and the reference
    is a float64 evaluation of the weights.
    """
    rows, channels, slices, columns = 144, 16, 128, 64
    rng = np.random.default_rng(0)
    channel, channel_width = rng.uniform(3, channels - 4, columns).astype(np.float32), np.full(columns, 1.25)
    first_row, row_width = 0.5 * rng.integers(-80, 80, columns), rng.choice([0.5, 0.875, 1.0, 1.125], columns)
    ones = np.ones(columns)
    arrays = [torch.as_tensor(np.asarray(x, dtype=np.float32))[None] for x in
              (channel, np.round(channel), channel_width, ones, first_row, row_width, 0 * ones)]
    arrays[1] = arrays[1].int()

    channel, channel_width, first_row, row_width = (
        torch.as_tensor(x, dtype=torch.float64)[:, None] for x in (channel, channel_width, first_row, row_width))
    channel_weights = trapezoid(channel_width, channel - torch.arange(channels))                # (columns, channels)
    position = first_row + row_width * torch.arange(slices)                                     # (columns, slices)
    row_weights = trapezoid(row_width[:, None], position[:, None] - torch.arange(rows)[:, None])
    generator = torch.Generator().manual_seed(0)
    sino = torch.rand((1, rows, channels), generator=generator)
    voxels = torch.rand((columns, slices), generator=generator)
    references = {'back': torch.einsum('prs,pc,rc->ps', row_weights, channel_weights, sino[0].double()),
                  'forward': torch.einsum('prs,pc,ps->rc', row_weights, channel_weights, voxels.double())}
    original = test_kernels._geometry_arrays
    test_kernels._geometry_arrays = lambda *_: [*arrays, torch.zeros(1)]
    for name in names:
        direction, make, values = (('back', test_kernels._back_function, sino) if name in BACK_KERNELS
                                   else ('forward', test_kernels._forward_function, voxels))
        result = make(name, GpuTimer())(
            values, torch.arange(columns), torch.zeros(1, 2), num_rows_r=rows, num_channels=channels, num_slices=slices,
            delta_voxel_slice=1.0, source_detector_dist=100.0, det_channel_radius=1, det_row_radius=1,
            vox_slice_radius=1)
        report(f'{name}, voxels between two rows',
               relative_difference(result.reshape(references[direction].shape), references[direction]))
    test_kernels._geometry_arrays = original


def main():
    test_kernels.compile_shared_memory_kernel = build_for_cpu
    back, forward = ([name for name in kernels if name != 'today'] for kernels in (BACK_KERNELS, FORWARD_KERNELS))
    check_half_rows(back + forward)
    for names in (back, forward):
        in_triton = [name for name in names if not name.startswith(('shared', 'cuda'))]
        in_cuda = [name for name in names if name not in in_triton]
        check((5, 100, 96), in_cuda)
        check((5, 270, 128), in_cuda)
        check((5, 144, 16), in_triton)


if __name__ == '__main__':
    main()
