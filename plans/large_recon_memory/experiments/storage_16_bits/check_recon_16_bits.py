"""Check the prototype of recon_16_bits.py on a small scan.

    python check_recon_16_bits.py
    python check_recon_16_bits.py --kernel-order      # on a CPU, store the sinograms in the order of the GPU kernels

The script first checks the formats.  The compiled functions must give the values of the functions that are not compiled.
The format log8 computes logarithms, which a compiled function can round differently, so small differences are normal there.
The script then runs the reconstructions with the same random seed.  With float32 storage, the prototype must give the image of
``recon`` up to rounding.  With 16-bit storage, its image must be close to that of the rounding test in rounding.py.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import test_scans
from mbirtorch import projectors
import recon_16_bits
import rounding
import stored_arrays

LARGEST_TEST_EXPONENT = 20       # the test values cover the factors of 2 from minus this exponent to this exponent


def use_kernel_order(model):
    """Make a model on the CPU store its sinograms in the order of the GPU kernels.

    The projection functions of the CPU accept only the usual order.  This function wraps them, so that a computer without a
    GPU can check the code that depends on the order.
    """
    forward, back = model._view_batch_bodies()

    def forward_stored(*args, accumulate_into=None, kernel_order=None, **kwargs):
        block = forward(*args, **kwargs)
        return block if kernel_order is None else kernel_order.usual_view(accumulate_into).add_(block)

    def back_stored(sinogram, *args, kernel_order=None, **kwargs):
        if kernel_order is not None:
            if any(rows.any() for rows in kernel_order.rows_of_zeros(sinogram)):
                raise ValueError('The rows that the order of the kernels adds must be zero.')
            sinogram = kernel_order.usual_view(sinogram)
        return back(sinogram, *args, **kwargs)

    def order(num_rows, num_channels, det_row_radius):
        return projectors.KernelOrder(num_rows, num_channels, row_margin=2 * int(det_row_radius) + 1)
    forward_stored._kernel_order = back_stored._kernel_order = order
    projectors.Projectors.MAX_ADDED_ROWS = float('inf')      # a small scan needs many added rows
    model.compile_mode = 'off'
    model._view_batch_bodies = lambda: (forward_stored, back_stored)


def check_formats(device):
    """Print the largest error of each format relative to the largest value of a block, and compare with compiled functions."""
    generator = torch.Generator(device).manual_seed(0)
    exponents = torch.randint(-LARGEST_TEST_EXPONENT, LARGEST_TEST_EXPONENT, (1000, 50, 1), generator=generator, device=device)
    values = torch.randn((1000, 50, 100), generator=generator, device=device) * torch.exp2(exponents.float())
    values[::7] = 0
    for name in ('int16', 'int24', 'log8'):
        encode, decode = stored_arrays.FORMATS[name][:2]
        original = values.abs() if name == 'log8' else values
        stored = encode(original)
        result = decode(*stored)
        largest = stored_arrays.in_blocks(original).abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        error = (stored_arrays.in_blocks(result - stored_arrays.with_full_blocks(original)).abs() / largest).max()
        compiled = projectors.maybe_compile(encode, True)(original)
        codes, others = ((a.int() - b.int()).abs().max() for a, b in zip(stored, compiled))
        differences = (projectors.maybe_compile(decode, True)(*stored) - result).abs()
        print(f'{name}: largest error {error:.2e} of the largest value of a block; largest difference between compiled and '
              f'other functions: {codes} in the codes, {others} in the second array, and relative '
              f'{(differences / result.abs().clamp(min=1e-30)).max():.1e} in the values', flush=True)


def relative_difference(image, expected):
    """Return the RMS difference of two images divided by the RMS of the second one."""
    return float(np.linalg.norm(image - expected) / np.linalg.norm(expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--size', type=int, default=48)
    parser.add_argument('--iterations', type=int, default=6)
    parser.add_argument('--kernel-order', action='store_true')
    parser.add_argument('--threads', type=int)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    model, sinogram, weights = test_scans.simulated_scan((args.size,) * 3)
    if args.kernel_order:
        use_kernel_order(model)
    model.configure_devices(num_devices=1)
    recon_16_bits.VIEW_BLOCK_BYTES = sinogram.nbytes // 3       # the small scan must also have several blocks of views
    check_formats(model.torch_device)
    print('order of the sinograms:', 'usual' if model.projector_functions.kernel_order() is None else 'kernels')

    def recon():
        image, info = model.recon(sinogram, weights=weights, max_iterations=args.iterations, stop_threshold_change_pct=0,
                                  rng=np.random.default_rng(0), logfile_path=None, print_logs=False)
        return image, info['recon_params']
    today, today_info = recon()
    short = rounding.FORMATS['int16_short']
    for variant, formats in (
            ('float32', {}),
            ('int16', dict.fromkeys(('error', 'weights', 'projected_update', 'recon', 'hessian'), short)),
            ('int16_coarse', {**dict.fromkeys(('error', 'weights', 'projected_update', 'recon'), short), 'hessian': 2}),
            ('int16_log8_coarse', {'error': short, 'projected_update': short, 'recon': short,
                                   'weights': rounding.FORMATS['log8'], 'hessian': 2})):
        with recon_16_bits.arrays_in_16_bits(model, variant):
            image, info = recon()
        with rounding.RoundedStorage(model, formats):
            rounded, _ = recon()
        steps = [np.abs(np.subtract(info[key], today_info[key])).max() for key in ('alpha_values', 'fm_rmse')]
        print(f'{variant:20s} difference from today {relative_difference(image, today):.2e}, from the rounding test '
              f'{relative_difference(image, rounded):.2e}; rounding test from today {relative_difference(rounded, today):.2e}; '
              f'largest difference of the step size {steps[0]:.1e} and of the loss {steps[1]:.1e}', flush=True)
    print('functions that torch could not compile:', projectors._COMPILE_ERRORS or 'none')


if __name__ == '__main__':
    main()
