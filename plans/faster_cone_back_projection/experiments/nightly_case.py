"""This module defines the case of the experiments in this folder.

It is the largest cone beam case of the nightly in the mbirtorch_metrics repository.  The parameters are
the ones that tooling/scaling_tests/performance_tracking.py uses there.
"""
import numpy as np
import torch

import mbirtorch

VIEWS, ROWS, CHANNELS, SLICES = 1024, 1008, 992, 1008
RECON_SHAPE = (992, 992, SLICES)
SOURCE_DETECTOR_DIST = 4.0 * CHANNELS
SOURCE_ISO_DIST = SOURCE_DETECTOR_DIST / 2.0
# VCD's default partitions have 128 subsets from iteration 4 on.
VCD_SUBSETS = 128
SEED = 0


def nightly_model():
    """This function returns the ConeBeamModel of the case."""
    angles = np.linspace(0, np.pi, VIEWS, endpoint=False)
    model = mbirtorch.ConeBeamModel((VIEWS, ROWS, CHANNELS), angles,
                                    source_detector_dist=SOURCE_DETECTOR_DIST, source_iso_dist=SOURCE_ISO_DIST)
    model.set_params(recon_shape=RECON_SHAPE, verbose=0, no_warning=True)
    return model


def all_pixels():
    """This function returns the index of every pixel column in the region of reconstruction."""
    return mbirtorch.gen_full_indices(RECON_SHAPE, use_ror_mask=True)


def vcd_subsets(device=None):
    """This function returns one partition of the pixel columns, as VCD makes it, with one subset in each row."""
    partition = mbirtorch.gen_pixel_partition(RECON_SHAPE, VCD_SUBSETS, rng=np.random.default_rng(SEED))
    return torch.as_tensor(partition, dtype=torch.int64, device=device)
