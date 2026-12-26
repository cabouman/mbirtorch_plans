"""Count the compilations that new noise levels cause in denoise and denoise_stack.

The checks follow the test of scale equivariance of greg_dev's commit b0b1879 (pull request
#15).  The same image is denoised at the scales 1, 2^10 and 2^-10, so each call has a new
sigma_noise and a new sigma_x.  The case 'automatic' estimates both.  The case 'pinned' passes
sigma_noise and fixes sigma_x.  The case 'stack' runs denoise_stack with sigma_noise given.
For each case, the script prints the number of compiled versions that the second and third
calls add, where 0 means that nothing compiled again.  It also prints the largest relative
difference of the rescaled outputs from the output at scale 1.

Run from any folder except one that holds a folder named mbirtorch, with PYTHONPATH set to
the root of an mbirtorch checkout:
    PYTHONPATH=<checkout> python recompile_check.py
"""
import inspect
import sys

import numpy as np
import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

import mbirtorch
from mbirtorch import projectors

SHAPE = (32, 32, 8)
SCALES = (1.0, 2.0 ** 10, 2.0 ** -10)
ITERATIONS = 5


def compiled_versions():
    functions = {key[0] if isinstance(key, tuple) else key for key in projectors._COMPILE_CACHE}
    return {fn.__name__: len(_debug_get_cache_entry_list(fn.__code__)) for fn in functions}


def stop_option(method):
    """Run exactly ITERATIONS iterations under either stopping rule."""
    names = inspect.signature(method).parameters
    return {'stop_threshold': 0.0} if 'stop_threshold' in names else {
        'stop_threshold_change_pct': 0.0}


def noisy_image():
    clean = np.zeros(SHAPE, dtype=np.float32)
    clean[8:-8, 8:-8, 2:-2] = 1.0
    return clean + 0.1 * np.random.RandomState(2).randn(*SHAPE).astype(np.float32)


def denoise_scaled(case, scale):
    noisy = noisy_image()
    denoiser = mbirtorch.QGGMRFDenoiser(SHAPE)
    denoiser.configure_devices(devices=['cpu'])
    denoiser.set_params(no_warning=True, verbose=0)
    np.random.seed(0)
    if case == 'stack':
        stack = np.stack([scale * noisy, scale * noisy[::-1]])
        out, _ = denoiser.denoise_stack(stack, sigma_noise=0.1 * scale,
                                        max_iterations=ITERATIONS,
                                        **stop_option(denoiser.denoise_stack))
        return np.asarray(out, dtype=np.float64) / scale
    sigma_noise = None
    if case == 'pinned':
        denoiser.set_params(no_warning=True, sigma_x=0.05 * scale, auto_regularize_flag=False)
        sigma_noise = 0.1 * scale
    out, _ = denoiser.denoise(scale * noisy, sigma_noise=sigma_noise, max_iterations=ITERATIONS,
                              logfile_path=None, print_logs=False,
                              **stop_option(denoiser.denoise))
    return np.asarray(out, dtype=np.float64) / scale


def main():
    print(f'mbirtorch from {mbirtorch.__file__}, torch {torch.__version__}')
    for case in ('automatic', 'pinned', 'stack'):
        torch.compiler.reset()
        reference = denoise_scaled(case, SCALES[0])
        before = compiled_versions()
        differences = [float(np.max(np.abs(denoise_scaled(case, s) - reference))
                             / np.max(np.abs(reference))) for s in SCALES[1:]]
        after = compiled_versions()
        added = {name: after[name] - before.get(name, 0) for name in after
                 if after[name] != before.get(name, 0)}
        print(f'{case:9s}: versions after the first call {sum(before.values())}, '
              f'added by the next two calls {sum(added.values())} {added}, '
              f'largest relative difference {max(differences):.1e}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
