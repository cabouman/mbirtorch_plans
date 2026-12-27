"""This script checks the test kernels on the CPU.

It compares them with mbirtorch's torch projections on small scans, and with a float64 evaluation of the projections.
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
from mbirtorch.parallel_beam import _parallel_back_view_batch, _parallel_forward_view_batch
from mbirtorch.triton_parallel import _parallel_kernel_order
from nightly_case import CHANNELS, ROWS, SLICES, nightly_model, vcd_subsets
from test_kernels import (BACK_KERNELS, FOLDER, FORWARD_KERNELS, PARALLEL_BACK_KERNELS, PARALLEL_FORWARD_KERNELS,
                          GpuTimer, use_kernel)

# The torch back projection itself differs from a float64 evaluation by up to 1.2e-5 for scans with 270 rows.
TOLERANCE = 3e-5
# The check at the size of the nightly case projects this many pixel columns of a VCD subset in these views.
NIGHTLY_COLUMNS, NIGHTLY_VIEWS = 512, [100, 1000]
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


def report(what, difference, tolerance=TOLERANCE):
    verdict = 'pass' if difference <= tolerance else 'FAIL'          # NaN also fails.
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


def check_parallel(shape, names):
    """This function prints the largest difference of each kernel in ``names`` for ordinary parallel beam.

    The scans have two sizes of a voxel and two positions of the detector.  Each kernel first projects a third of the
    pixels.  It then adds a projection of all pixels to an output that is not zero.  This second projection uses the
    order in which VCD stores the sinogram.  The sinogram then has rows outside the detector, which must not change.
    """
    views, rows, channels = shape
    worst = {name: 0.0 for name in names}
    generator = torch.Generator().manual_seed(0)
    for delta_voxel, offset in itertools.product((1.0, 1.25), (0.0, 0.3 * channels)):
        model = mbirtorch.ParallelBeamModel(shape, np.linspace(0, np.pi, views, endpoint=False) + 0.3,
                                            compile_mode='off')
        model.set_params(no_warning=True, verbose=0, delta_voxel=delta_voxel, det_channel_offset=offset)
        model.configure_devices(devices=['cpu'])
        angles = torch.as_tensor(model.get_params('angles'), dtype=torch.float32)
        a = model._view_batch_args()
        pixels = torch.as_tensor(mbirtorch.gen_full_indices(model.get_params('recon_shape')), dtype=torch.int64)
        subset = pixels[torch.randperm(len(pixels), generator=generator)[:len(pixels) // 3]]
        voxels, sino = torch.rand((len(pixels), rows), generator=generator), torch.rand(shape, generator=generator)
        order = _parallel_kernel_order(rows, channels, a['det_row_radius'])
        stored = torch.rand((views, channels, order.stored_rows), generator=generator)
        for name in names:
            use_kernel(model, name, GpuTimer())
            forward, back = model._view_batch_bodies()
            if name in PARALLEL_BACK_KERNELS:
                result = model.sparse_back_project(sino, subset)
                reference = _parallel_back_view_batch(sino, subset, angles, **a)
                out = back(order.stored_copy(sino), pixels, angles, accumulate_into=voxels.clone(), kernel_order=order,
                           **a)
                all_pixels = voxels + _parallel_back_view_batch(sino, pixels, angles, **a)
            else:
                result = model.sparse_forward_project(voxels[:len(subset)], subset)
                reference = _parallel_forward_view_batch(voxels[:len(subset)], subset, angles, **a)
                out = forward(voxels, pixels, angles, accumulate_into=stored.clone(), kernel_order=order, **a)
                all_pixels = stored.clone()
                detector_rows = order.usual_view(all_pixels)
                if name.startswith('stores'):   # These kernels replace the values of the output.
                    detector_rows.zero_()
                detector_rows.add_(_parallel_forward_view_batch(voxels, pixels, angles, **a))
                assert torch.equal(out[:, :, rows:], stored[:, :, rows:]), 'A row outside the detector has changed.'
            worst[name] = max(worst[name], relative_difference(result, reference), relative_difference(out, all_pixels))
    for name, value in worst.items():
        report(f'{name}, scans of size {shape}', value)


def trapezoid(width, distance):
    """This function returns the footprint weight of a detector cell at ``distance`` from the center."""
    return torch.clamp((width + 1) / 2 - distance.abs(), torch.zeros(()), torch.clamp(width, max=1.0))


def project_in_float64(back, values, geometry, rows, channels, a):
    """This function evaluates a projection in float64 from the geometry arrays, which have float32 values.

    It computes the weight of every slice for every detector row, so it is slow.  ``values`` is the sinogram for a back
    projection and the pixel columns for a forward projection.  ``a`` holds the arguments of mbirtorch's projections.
    """
    views, columns = geometry[0].shape
    k = torch.arange(a['num_slices'], dtype=torch.float64)
    z = a['delta_voxel_slice'] * (k - (len(k) - 1) / 2)
    out = torch.zeros((columns, len(k)) if back else (views, rows, channels), dtype=torch.float64)
    for view, part in itertools.product(range(views), torch.arange(columns).split(64)):
        channel, _, channel_width, scale, first_row, row_width, elevation = (
            x[view, part].double()[:, None] for x in geometry[:7])
        channel_weights = scale * trapezoid(channel_width, channel - torch.arange(channels))  # (columns, channels)
        distances = (first_row + row_width * k)[:, None] - torch.arange(rows)[:, None]
        row_weights = trapezoid(row_width[:, None], distances)                              # (columns, rows, slices)
        factor = torch.sqrt(1 + (elevation * (z + float(geometry[7][view])) / a['source_detector_dist']) ** 2)
        if back:
            row_values = channel_weights @ values[view].double().T                            # (columns, rows)
            out[part] += factor * torch.einsum('prs,pr->ps', row_weights, row_values)
        else:
            row_values = torch.einsum('prs,ps->pr', row_weights, factor * values[part].double())
            out[view] += row_values.T @ channel_weights
    return out


def projections(names):
    """This function returns a dictionary with the projection function of each test kernel in ``names``."""
    return {name: (test_kernels._back_function if name in BACK_KERNELS else test_kernels._forward_function)(
        name, GpuTimer()) for name in names}


def check_half_rows(names):
    """This function checks voxels that project exactly between two detector rows, and voxels outside the detector.

    Float rounding can change the center row of such a voxel, or the center slice of such a row.  These voxels therefore
    test the range of values that a block stores.  The geometry arrays are made by hand for one view, and the reference
    is a float64 evaluation.
    """
    rows, channels, columns = 144, 16, 64
    a = dict(num_rows_r=rows, num_channels=channels, num_slices=128, delta_voxel_slice=1.0, source_detector_dist=100.0,
             det_channel_radius=1, det_row_radius=1, vox_slice_radius=1)
    rng = np.random.default_rng(0)
    channel, first_row = rng.uniform(3, channels - 4, columns).astype(np.float32), 0.5 * rng.integers(-80, 80, columns)
    ones, row_width = np.ones(columns), rng.choice([0.5, 0.875, 1.0, 1.125], columns)
    geometry = [torch.as_tensor(np.asarray(x, dtype=np.float32))[None] for x in
                (channel, np.round(channel), 1.25 * ones, ones, first_row, row_width, 0 * ones)]
    geometry = [geometry[0], geometry[1].int(), *geometry[2:], torch.zeros(1)]
    generator = torch.Generator().manual_seed(0)
    values = {True: torch.rand((1, rows, channels), generator=generator),
              False: torch.rand((columns, a['num_slices']), generator=generator)}
    references = {back: project_in_float64(back, values[back], geometry, rows, channels, a) for back in (True, False)}
    original = test_kernels._geometry_arrays
    test_kernels._geometry_arrays = lambda *_: geometry
    for name, function in projections(names).items():
        back = name in BACK_KERNELS
        result = function(values[back], torch.arange(columns), torch.zeros(1, 2), **a)
        report(f'{name}, voxels between two rows', relative_difference(result, references[back]))
    test_kernels._geometry_arrays = original


def check_rounding(back, functions):
    """This function compares projections with a float64 evaluation at the size of the nightly case.

    ``functions`` is a dictionary with functions that project one batch of views.  A position on a longer detector has
    a larger rounding error.  mbirtorch's torch code has this error too, so a function passes if its largest error is at
    most 1.5 times the error of the torch code.
    """
    model, pixels = nightly_model(), vcd_subsets()[0][:NIGHTLY_COLUMNS]
    a = model._view_batch_args()
    view_params = torch.as_tensor(model.get_params('view_params_array'), dtype=torch.float32)[NIGHTLY_VIEWS]
    shape = (len(NIGHTLY_VIEWS), ROWS, CHANNELS) if back else (len(pixels), SLICES)
    values = torch.rand(shape, generator=torch.Generator().manual_seed(0))
    geometry = test_kernels._geometry_arrays(pixels, view_params, a)
    reference = project_in_float64(back, values, geometry, ROWS, CHANNELS, a)
    torch_code = _cone_back_view_batch if back else _cone_forward_view_batch
    error = relative_difference(torch_code(values, pixels, view_params, **a), reference)
    print(f"mbirtorch's torch code, size of the nightly case: largest relative error {error:.1e}")
    for name, function in functions.items():
        report(f'{name}, size of the nightly case',
               relative_difference(function(values, pixels, view_params, **a), reference), 1.5 * error)


def main():
    test_kernels.compile_shared_memory_kernel = build_for_cpu
    parallel = [*PARALLEL_BACK_KERNELS, *PARALLEL_FORWARD_KERNELS]
    check_parallel((5, 100, 96), [name for name in parallel if '_cuda_' in name])
    check_parallel((5, 270, 128), [name for name in parallel if '_cuda_' in name])
    # In this check, the smaller projection uses the first kernel of these two entries, and the larger one the second.
    for name in ('stores_or_sums_triton', 'stores_or_sums_cuda'):
        PARALLEL_FORWARD_KERNELS[name]['MOST_COLUMNS'] = 100
    # The number of warps makes no difference in the interpreter.
    check_parallel((5, 24, 16), [name for name in parallel if '_cuda_' not in name and not name.endswith('warps')])
    # The interpreter is slow for the last two kernels, which differ from triton_4_views only in the number of views.
    left_out = ('today', 'triton_8_views', 'triton_16_views')
    back, forward = ([name for name in kernels if name not in left_out] for kernels in (BACK_KERNELS, FORWARD_KERNELS))
    check_half_rows(back + forward)
    for names in (back, forward):
        check_rounding(names is back, projections(names))
        in_triton = [name for name in names if not name.startswith(('shared', 'cuda'))]
        in_cuda = [name for name in names if name not in in_triton]
        check((5, 100, 96), in_cuda)
        check((5, 270, 128), in_cuda)
        check((5, 144, 16), in_triton)


if __name__ == '__main__':
    main()
