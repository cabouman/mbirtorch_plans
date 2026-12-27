"""This script counts the atomic additions of the forward kernels for ordinary parallel beam.  It needs no GPU.

It counts them for partitions of the nightly case with several numbers of subsets.  The kernel on the branch projects a
tile of 16 pixel columns onto one view.  For each detector row, it makes one addition for each channel that the tile
covers.  The new kernels keep the sums of three channels for each view.  They add a sum to the sinogram when a pixel
column needs another channel, and at the end of a block.  The script applies these rules to a sample of views and pixel
columns.  time_parallel_kernels.md lists the results.

Usage: PYTHONPATH=<mbirtorch clone> python count_parallel_additions.py
"""
import numpy as np
import torch

import mbirtorch
import nightly_case
import test_kernels
from mbirtorch.triton_parallel import PARALLEL_SORTED_BLOCK_P

SUBSETS = (128, 64, 16, 4, 1)           # A partition with one subset holds all pixel columns.
VIEW_GROUPS = (1, 2, 4)
SAMPLE_BATCHES, BATCH_VIEWS = 4, 16
SAMPLE_BLOCKS = 200                     # The sample has at most this many blocks of pixel columns in each batch.
SMALLEST_WEIGHT = 1e-6                  # A weight below this value is a zero with a rounding error.


def sample_of_blocks(ordered, block, rng):
    """This function returns blocks of successive pixel columns with the shape (views, blocks, ``block``)."""
    count = ordered.shape[1] // block
    chosen = np.sort(rng.choice(count, min(count, SAMPLE_BLOCKS), replace=False))
    return ordered[:, :count * block].reshape(len(ordered), count, block)[:, chosen]


def additions_on_the_branch(positions, rng):
    """This function returns the atomic additions of the branch's kernel for each voxel and view.

    ``positions`` has the shape (views, pixel columns), and it holds the position of each pixel column in units of
    channels.
    """
    tiles = torch.round(sample_of_blocks(torch.sort(positions, dim=1).values, PARALLEL_SORTED_BLOCK_P, rng))
    covered_channels = tiles.amax(2) - tiles.amin(2) + 3
    return float(covered_channels.mean()) / PARALLEL_SORTED_BLOCK_P


def additions_of_sums(positions, widths, views, block, rng):
    """This function returns the same number for a new kernel with groups of ``views`` views.

    ``widths`` holds the width of a pixel column in each view in units of channels.
    """
    orders = test_kernels.pixel_orders(positions, views, nightly_case.CHANNELS).long()
    blocks = sample_of_blocks(torch.gather(positions, 1, orders.repeat_interleave(views, dim=0)), block, rng)
    held, additions = torch.full((*blocks.shape[:2], 3), -1.0), 0
    for column in blocks.unbind(2):
        for tap in (-1, 0, 1):
            channel = torch.round(column) + tap
            weight = (widths[:, None] + 1) / 2 - (column - channel).abs()
            slot = torch.remainder(channel, 3).long()[..., None]
            changes = (weight > SMALLEST_WEIGHT) & (held.gather(2, slot)[..., 0] != channel)
            additions += int(changes.sum())
            held.scatter_(2, slot, torch.where(changes, channel, held.gather(2, slot)[..., 0])[..., None])
    return additions / blocks.numel()


def main():
    """This function prints one table with the numbers of all kernels."""
    model = nightly_case.nightly_model('parallel')
    angles, a = torch.as_tensor(model.get_params('angles'), dtype=torch.float32), model._view_batch_args()
    block = test_kernels.SUMS_CUDA['BLOCK_P']
    print('| Subsets | The branch | ' + ' | '.join(f'Groups of {views}' for views in VIEW_GROUPS) + ' |')
    print('|---' * (2 + len(VIEW_GROUPS)) + '|')
    for subsets in SUBSETS:
        rng, numbers = np.random.default_rng(nightly_case.SEED), []
        pixels = torch.as_tensor(nightly_case.all_pixels()) if subsets == 1 else \
            nightly_case.vcd_subsets(num_subsets=subsets)[0]
        for first in np.sort(rng.choice(len(angles) // BATCH_VIEWS, SAMPLE_BATCHES, replace=False)) * BATCH_VIEWS:
            positions, _, widths, _ = test_kernels._parallel_geometry(pixels, angles[first:first + BATCH_VIEWS], a)
            numbers.append([additions_on_the_branch(positions, rng),
                            *(additions_of_sums(positions, widths.reshape(-1), views, block, rng)
                              for views in VIEW_GROUPS)])
        print(f'| {subsets} | ' + ' | '.join(f'{number:.2f}' for number in np.mean(numbers, axis=0)) + ' |', flush=True)


if __name__ == '__main__':
    main()
