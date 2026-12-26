"""This script shows how much a rounding difference grows during VCD.  It uses a small cone beam case on the CPU.

Usage: python growth_of_rounding.py

The script runs the same reconstruction twice.  In the second run, each sinogram value is the next larger or the next
smaller float32 number.  After each iteration, the script prints the largest difference between the two volumes,
relative to the largest value.

mbirtorch chooses the regularization from the size of the case.  The script makes the check with the regularization of
the small case, and then with the regularization of the nightly case.  time_stages.md describes the result.
"""
import functools

import numpy as np

import mbirtorch
import nightly_case

SIZE = 48                       # The number of views, detector rows, detector channels, and voxels in each direction.
# With 8 subsets, about as many pixel columns of a subset project to one detector channel as in the nightly case with
# 128 subsets.
SUBSETS, ITERATIONS = 8, 7


def volumes(size_of_regularization, change_sinogram):
    """This function runs one reconstruction from a volume of zeros.  It returns the volume after each iteration.

    The reconstruction uses the regularization that mbirtorch would choose for a case of size
    ``size_of_regularization``.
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

    iterate, results = model.vcd_partition_iterator, []

    # mbirtorch then recognizes that this function calls the original method.
    @functools.wraps(iterate)
    def recording_iterate(*args, **kwargs):
        output = iterate(*args, **kwargs)
        results.append(output[0].tensors[0].numpy().copy())
        return output

    model.vcd_partition_iterator = recording_iterate
    sequence = np.full(ITERATIONS, model.get_params('granularity').index(SUBSETS))
    model._vcd_recon(sino, partitions, sequence, stop_threshold_change_pct=0.0, weights=weights, init_recon=0)
    return results


if __name__ == '__main__':
    for size, name in ((SIZE, 'the small case'), (nightly_case.CHANNELS, 'the nightly case')):
        print(f'Regularization of {name}:')
        for i, (first, second) in enumerate(zip(volumes(size, False), volumes(size, True)), 1):
            difference = np.abs(first - second) / np.abs(first).max()
            print(f'  iteration {i}: largest difference {difference.max():.1e}, '
                  f'root mean square {np.sqrt((difference ** 2).mean()):.1e}')
