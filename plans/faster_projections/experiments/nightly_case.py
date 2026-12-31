"""This module defines the case of the experiments in this folder.

It is the largest case of the nightly in the mbirtorch_metrics repository.  The parameters are the ones that
tooling/scaling_tests/performance_tracking.py uses there.  Most experiments use cone beam.  The two parallel beam
geometries have a case of the same size.  Call ``use_size`` to use another size, and ``use_voxels`` to use larger
voxels.
"""
import functools

import numpy as np
import torch

import mbirtorch

ELEVATION_DEG = 25.0            # The elevation of every view in multi-axis parallel beam.
# VCD's default partitions have 128 subsets from iteration 4 on.
VCD_SUBSETS = 128
SEED = 0
# The nightly's VCD test uses these numbers.
VCD_ITERATIONS, WEIGHT_SEED, VCD_SEED = 3, 13, 7


def use_size(views, rows, channels):
    """This function sets the size of the sinogram.  The volume and the distances follow from it, as in the nightly."""
    global VIEWS, ROWS, CHANNELS, SOURCE_DETECTOR_DIST, SOURCE_ISO_DIST
    VIEWS, ROWS, CHANNELS = views, rows, channels
    SOURCE_DETECTOR_DIST = 4.0 * CHANNELS
    SOURCE_ISO_DIST = SOURCE_DETECTOR_DIST / 2.0
    use_voxels(1.0, 1.0)


def use_voxels(size, thickness):
    """This function sets the size of the voxels.  The volume covers the same region as with the default voxels.

    A voxel is ``size`` times as wide as the default.  A slice is ``thickness`` times as thick as a voxel is wide.  In
    ordinary parallel beam, the slices must stay as thick as a detector row, so only the default size works there.
    """
    global VOXEL_SIZE, SLICE_THICKNESS, SLICES, RECON_SHAPE
    VOXEL_SIZE, SLICE_THICKNESS = size, thickness
    SLICES = round(ROWS / (size * thickness))
    RECON_SHAPE = (round(CHANNELS / size), round(CHANNELS / size), SLICES)


use_size(1024, 1008, 992)


def nightly_model(geometry='cone'):
    """This function returns the model of the case.

    ``geometry`` is 'cone', 'parallel', or 'multiaxis_parallel'.  The nightly uses the same names.
    """
    sinogram_shape, angles = (VIEWS, ROWS, CHANNELS), np.linspace(0, np.pi, VIEWS, endpoint=False)
    if geometry == 'cone':
        model = mbirtorch.ConeBeamModel(sinogram_shape, angles, source_detector_dist=SOURCE_DETECTOR_DIST,
                                        source_iso_dist=SOURCE_ISO_DIST)
    elif geometry == 'parallel':
        model = mbirtorch.ParallelBeamModel(sinogram_shape, angles)
    elif geometry == 'multiaxis_parallel':
        elevations = np.full(VIEWS, np.deg2rad(ELEVATION_DEG))
        model = mbirtorch.MultiAxisParallelModel(sinogram_shape, np.column_stack([angles, elevations]))
    else:
        raise ValueError(f'unknown geometry: {geometry}')
    model.set_params(recon_shape=RECON_SHAPE, delta_voxel=VOXEL_SIZE * model.get_params('delta_voxel'),
                     voxel_slice_aspect=SLICE_THICKNESS, verbose=0, no_warning=True)
    return model


def all_pixels():
    """This function returns the index of every pixel column in the region of reconstruction."""
    return mbirtorch.gen_full_indices(RECON_SHAPE, use_ror_mask=True)


def vcd_subsets(device=None, num_subsets=VCD_SUBSETS):
    """This function returns one partition of the pixel columns, as VCD makes it, with one subset in each row."""
    partition = mbirtorch.gen_pixel_partition(RECON_SHAPE, num_subsets, rng=np.random.default_rng(SEED))
    return torch.as_tensor(partition, dtype=torch.int64, device=device)


def workload(model, name):
    """This function prepares the input of one workload.  It returns a function that runs the workload once.

    The workloads are:
        back_all, forward_all    one projection with every pixel column, as in the nightly
        back_vcd, forward_vcd    128 projections, one for each subset of a VCD partition; together the subsets
                                 contain every pixel column
        back_16, forward_16      the same with a partition of 16 subsets; the name can hold any number of subsets
        back_single, forward_single    one projection with every pixel column, in batches of one view
        recon                    the nightly's VCD test: three iterations with weights that are not constant
        recon_unweighted         the same test without weights
        recon_of_next_float      recon, but each sinogram value is the next larger or the next smaller float32 number
        recon_in_batches_of_13   recon, but each batch has at most 13 views, so the values are added in another order
        iteration                one VCD iteration with 128 subsets and with weights that are not constant
    The returned function returns the output of the last projection, or the reconstruction.
    """
    if name == 'recon_in_batches_of_13':
        model.view_batch_size = 13
    if name.startswith('recon'):
        return _reconstruction(model, name != 'recon_unweighted', next_float=name == 'recon_of_next_float')
    if name == 'iteration':
        return _iteration(model)
    direction, pixel_set = name.split('_')
    if pixel_set in ('all', 'single'):
        pixel_lists = [all_pixels()]
    else:
        pixel_lists = list(vcd_subsets('cuda', VCD_SUBSETS if pixel_set == 'vcd' else int(pixel_set)))
    if pixel_set == 'single':
        model.view_batch_size = 1
    generator = torch.Generator('cuda').manual_seed(SEED)
    if direction == 'back':
        values, project = torch.rand((VIEWS, ROWS, CHANNELS), generator=generator, device='cuda'), 'sparse_back_project'
    else:
        values = torch.rand((len(pixel_lists[0]), SLICES), generator=generator, device='cuda')
        project = 'sparse_forward_project'

    def run():
        output = None
        for pixels in pixel_lists:
            output = None                       # The last output is released before the next one is made.
            output = getattr(model, project)(values, pixels)
        return output
    return run


def _sinogram_and_weights():
    """This function returns the sinogram and the weights of the nightly's VCD test, in host memory."""
    sino = np.random.default_rng(SEED).random((VIEWS, ROWS, CHANNELS), dtype=np.float32)
    return sino, np.random.default_rng(WEIGHT_SEED).uniform(0.5, 1.5, size=sino.shape).astype(np.float32)


def _iteration(model):
    """This function returns a function that runs one more VCD iteration with 128 subsets each time it is called.

    It first runs a reconstruction with one such iteration, which starts from a volume of zeros.  It keeps the arrays of
    this reconstruction on the GPU, and the returned function continues from there.
    """
    sino, weights = _sinogram_and_weights()
    np.random.seed(VCD_SEED)
    partitions = model.initialize_recon(sino, weights=weights)[3]
    sequence = np.array([model.get_params('granularity').index(VCD_SUBSETS)])
    iterate, arguments = model.vcd_partition_iterator, []

    # mbirtorch then recognizes that this function calls the original method.
    @functools.wraps(iterate)
    def recording_iterate(*args, **kwargs):
        arguments[:] = args, kwargs
        return iterate(*args, **kwargs)

    model.vcd_partition_iterator = recording_iterate
    model._vcd_recon(sino, partitions, sequence, stop_threshold_change_pct=0.0, weights=weights, init_recon=0)
    model.vcd_partition_iterator = iterate

    def run():
        np.random.seed(VCD_SEED)
        args, kwargs = arguments
        return iterate(*args, **kwargs)[0]
    return run


def _reconstruction(model, weighted, next_float):
    """This function returns a function that runs the nightly's VCD test, from arrays in host memory."""
    sino, weights = _sinogram_and_weights()
    weights = weights if weighted else None
    if next_float:
        direction = np.random.default_rng(1).choice([-np.inf, np.inf], size=sino.shape).astype(np.float32)
        sino = np.nextafter(sino, direction)
    np.random.seed(VCD_SEED)
    partitions, sequence = model.initialize_recon(sino, weights=weights, max_iterations=VCD_ITERATIONS)[3:5]

    def run():
        np.random.seed(VCD_SEED)
        return model._vcd_recon(sino, partitions, sequence, stop_threshold_change_pct=0.0, weights=weights,
                                init_recon=None)[0]
    return run
