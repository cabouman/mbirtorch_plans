"""This script shows how much rounding differences grow during VCD.  It uses a small cone beam case on the CPU.

Usage: python growth_of_rounding.py

The first test runs the same reconstruction twice.  In the second run, each sinogram value is the next larger or the
next smaller float32 number.  After each iteration, the script prints the largest difference between the two volumes,
relative to the largest value.  mbirtorch chooses the regularization from the size of the case.  The script makes this
test with the regularization of the small case, and then with the regularization of the nightly case.  time_stages.md
describes the result.

The second test adds small random numbers to the results of all forward projections or of all back projections.  They
are as large as the differences between two kernels.  This test uses the regularization of the nightly case.
time_on_amd.md describes the result.
"""
import functools

import numpy as np
import torch

import mbirtorch
import nightly_case

SIZE = 48                       # The number of views, detector rows, detector channels, and voxels in each direction.
# With 8 subsets, about as many pixel columns of a subset project to one detector channel as in the nightly case with
# 128 subsets.
ITERATIONS_WITH_8_SUBSETS = 7 * [8]
# The nightly's VCD test has 4, 16, and 64 subsets.  In the small case, 1 and 4 subsets correspond to 16 and 64 subsets.
VCD_TEST = [1, 1, 4]
# These are the largest differences between the results of the test kernels in CUDA C++ and those of the Triton kernels
# for one VCD subset, relative to the largest value (time_back_kernels.md and time_forward_kernels.md).
FORWARD_CHANGE, BACK_CHANGE = 1.8e-5, 2.4e-6


def volumes(size_of_regularization, subsets, change_sinogram=False, changes=None):
    """This function runs one reconstruction from a volume of zeros.  It returns the volume after each iteration.

    The reconstruction uses the regularization that mbirtorch would choose for a case of size
    ``size_of_regularization``.  ``subsets`` lists the number of subsets of each iteration.

    ``changes`` is a dictionary.  Each key is the name of a projection method, and the function adds random numbers to
    all results of this method.  The value is the largest of these numbers, relative to the largest value of a result.
    """
    model = mbirtorch.ConeBeamModel((SIZE, SIZE, SIZE), np.linspace(0, np.pi, SIZE, endpoint=False),
                                    source_detector_dist=4.0 * SIZE, source_iso_dist=2.0 * SIZE)
    model.set_params(recon_shape=(SIZE, SIZE, SIZE), verbose=0, no_warning=True)
    model.configure_devices(devices=['cpu'])
    sino = np.random.default_rng(nightly_case.SEED).random((SIZE, SIZE, SIZE), dtype=np.float32)
    weights = np.random.default_rng(nightly_case.WEIGHT_SEED).uniform(0.5, 1.5, size=sino.shape).astype(np.float32)
    np.random.seed(nightly_case.VCD_SEED)
    partitions = model.initialize_recon(sino, weights=weights)[3]

    # mbirtorch chooses sigma_x in inverse proportion to the size.  The Hessian of the forward model is proportional to
    # the number of views, and a smaller sigma_y has the same effect as more views.
    factor = size_of_regularization / SIZE
    model.set_params(no_warning=True, sigma_x=model.get_params('sigma_x') / factor,
                     sigma_y=model.get_params('sigma_y') / factor ** 0.5)
    if change_sinogram:
        direction = np.random.default_rng(1).choice([-np.inf, np.inf], size=sino.shape).astype(np.float32)
        sino = np.nextafter(sino, direction)
    for name, size in (changes or {}).items():
        setattr(model, name, with_random_changes(getattr(model, name), size))

    iterate, results = model.vcd_partition_iterator, []

    # mbirtorch then recognizes that this function calls the original method.
    @functools.wraps(iterate)
    def recording_iterate(*args, **kwargs):
        output = iterate(*args, **kwargs)
        results.append(output[0].tensors[0].numpy().copy())
        return output

    model.vcd_partition_iterator = recording_iterate
    sequence = np.array([model.get_params('granularity').index(number) for number in subsets])
    model._vcd_recon(sino, partitions, sequence, stop_threshold_change_pct=0.0, weights=weights, init_recon=0)
    return results


def with_random_changes(project, size):
    """This function returns a projection method that adds random numbers to each result of ``project``."""
    generator = torch.Generator().manual_seed(1)

    @functools.wraps(project)
    def changed_project(*args, **kwargs):
        output = project(*args, **kwargs)
        for tensor in getattr(output, 'tensors', None) or [output]:
            noise = torch.randn(tensor.shape, generator=generator)
            tensor += noise * (size * tensor.abs().max() / noise.abs().max())
        return output
    return changed_project


def print_differences(first, second, label):
    """This function prints the differences between two volumes, relative to the largest value of the first one."""
    difference = np.abs(first - second) / np.abs(first).max()
    print(f'  {label}: largest difference {difference.max():.1e}, '
          f'root mean square {np.sqrt((difference ** 2).mean()):.1e}', flush=True)


if __name__ == '__main__':
    for size, name in ((SIZE, 'the small case'), (nightly_case.CHANNELS, 'the nightly case')):
        print(f'Next float32 numbers in the sinogram, regularization of {name}:')
        runs = [volumes(size, ITERATIONS_WITH_8_SUBSETS, change_sinogram=change) for change in (False, True)]
        for i, (first, second) in enumerate(zip(*runs), 1):
            print_differences(first, second, f'iteration {i}')
    print('Random numbers in the projections, regularization of the nightly case:')
    reference = volumes(nightly_case.CHANNELS, VCD_TEST)[-1]
    for name, size, label in (('sparse_forward_project', FORWARD_CHANGE, 'forward projections'),
                              ('sparse_back_project', BACK_CHANGE, 'back projections')):
        print_differences(reference, volumes(nightly_case.CHANNELS, VCD_TEST, changes={name: size})[-1], label)
