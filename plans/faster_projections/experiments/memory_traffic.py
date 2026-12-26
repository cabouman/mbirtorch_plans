"""This script estimates the traffic of the back kernels in the L1 cache, the shared memory, and the L2 cache.  It also
counts the atomic additions of the forward kernels.

For the back kernels, it follows the order in which the threads of each compiled kernel read memory.  It does this for a
random sample of blocks and views of the nightly case.  It needs no GPU.  predicted_times.md describes the method and
lists the results.

Usage: python memory_traffic.py
"""
import math

import numpy as np
import torch

from count_instructions import CLOCK_HZ, SMS, THREADS_PER_WARP
from nightly_case import CHANNELS, ROWS, SEED, SLICES, VIEWS, all_pixels, nightly_model, vcd_subsets
from test_kernels import BACK_KERNELS, FORWARD_KERNELS, ROWS_PER_LOAD, THREADS_PER_PIXEL, _geometry_arrays

LINE_ROWS = 32                          # A cache line of 128 bytes holds this many detector rows.
SECTOR_ROWS = 8                         # The L2 cache sends sectors of 32 bytes, which hold this many rows.
BYTES = 4                               # the size of one float32
MEMORY_BANKS = 32                       # Shared memory serves one value of each bank per clock.
L2_BYTES_PER_SECOND = 5.5e12            # a measured read rate of an H100; predicted_times.md names the source
SAMPLED_VIEWS = range(5, VIEWS, 64)
BLOCKS_PER_VIEW = 40
PIXEL_ARRAYS = 7                        # Seven geometry arrays have one value for each pixel column.
# This is the number of cache lines that one warp reads from the geometry arrays, from the compiled kernels.
GEOMETRY_LINES = {'today': 15, 'buffer': 31, 'shared': 8}
TAPS = (-1, 0, 1)


def distinct(values):
    """This function returns the number of distinct values in each row of a 2D array."""
    ordered = np.sort(values, axis=1)
    return 1 + (np.diff(ordered, axis=1) != 0).sum(axis=1)


def by_warp(values):
    """This function groups an array of (pixel columns, slices) by the read instructions of the Triton kernels.

    One read instruction serves 32 threads.  They read 16 slices, spaced by 4, in each of 2 neighboring pixel columns.
    """
    columns, slices = values.shape
    grouped = values.reshape(columns // 2, 2, slices // 64, 16, 4)
    return grouped.transpose(0, 2, 4, 1, 3).reshape(-1, THREADS_PER_WARP)


def today_block(g, tile, l_first):
    """This function returns the clocks and the L2 bytes of one block of today's kernel in one view."""
    slices = l_first + np.arange(tile['BLOCK_L'])
    rows = np.floor(g['m0'][:, None] + g['w_p_r'][:, None] * slices + 0.5)
    clocks, sectors = GEOMETRY_LINES['today'] * 4, set()
    for channel_tap in TAPS:
        channels = np.clip(g['centers'] + channel_tap, 0, CHANNELS - 1)[:, None]
        for row_tap in TAPS:
            index = channels * ROWS + np.clip(rows + row_tap, 0, ROWS - 1)
            clocks += distinct(by_warp(index // LINE_ROWS)).sum()
            sectors.update((index // SECTOR_ROWS).ravel())
    return clocks, len(sectors)


def buffer_block(g, tile, l_first):
    """This function returns the clocks and the L2 bytes of one block of the buffer kernel in one view."""
    slices = l_first + np.arange(tile['BLOCK_L'])
    rows = np.floor(g['m0'][:, None] + g['w_p_r'][:, None] * slices + 0.5)
    row0 = first_row(g, tile, l_first)[:, None]
    lines = tile['BLOCK_W'] // LINE_ROWS
    stride = tile['ROW_ALIGN'] * math.ceil(ROWS / tile['ROW_ALIGN'])
    # Pass 1 reads all stored rows in three channels and writes them once.
    clocks, sectors = GEOMETRY_LINES['buffer'] * 4 + (len(TAPS) + 1) * lines * tile['BLOCK_P'], set()
    stored_rows = np.clip(row0 + np.arange(0, tile['BLOCK_W'], SECTOR_ROWS), 0, stride - 1)
    column = np.arange(tile['BLOCK_P'])[:, None] * lines
    for tap in TAPS:
        channels = np.clip(g['centers'] + tap, 0, CHANNELS - 1)[:, None]
        sectors.update(((channels * stride + stored_rows) // SECTOR_ROWS).ravel())
        clocks += distinct(by_warp(column + (rows - row0 + tap) // LINE_ROWS)).sum()
    return clocks, len(sectors)


def shared_block(g, tile, l_first):
    """This function returns the clocks and the L2 bytes of one block of the shared-memory kernel in one view."""
    block_p, block_l, width = tile['BLOCK_P'], tile['BLOCK_L'], tile['BLOCK_W']
    columns_per_warp = THREADS_PER_WARP // THREADS_PER_PIXEL
    stride = ROWS_PER_LOAD * math.ceil(ROWS / ROWS_PER_LOAD)
    row0 = first_row(g, tile, l_first)
    # Each thread reads ROWS_PER_LOAD rows at once.  These are the first rows of all reads of one pixel column.
    rows = row0[:, None] + np.arange(0, width, ROWS_PER_LOAD)
    inside = (rows >= 0) & (rows < stride)
    warps = block_p // columns_per_warp
    loads = width // LINE_ROWS
    clocks, sectors = GEOMETRY_LINES['shared'] * warps, set()
    for tap in TAPS:
        channels = g['centers'] + tap
        used = (g['w_p_c'] + 1) / 2 - np.abs(g['n_p'] - channels) > 0
        used &= (channels >= 0) & (channels < CHANNELS)
        index = channels[:, None] * stride + rows
        index = np.where(inside & used[:, None], index, np.nan)
        for warp in index.reshape(warps, columns_per_warp, loads, -1).transpose(0, 2, 1, 3).reshape(warps * loads, -1):
            warp = warp[~np.isnan(warp)]
            # A read takes at least one clock for each cache line and one clock for each 128 bytes.
            clocks += max(len(set(warp // LINE_ROWS)), len(warp) * ROWS_PER_LOAD / LINE_ROWS)
        sectors.update(index[~np.isnan(index)] // SECTOR_ROWS)
    clocks += warps * loads * ROWS_PER_LOAD                     # the writes of the row values
    slices = l_first + np.arange(block_l)
    offsets = np.floor(g['m0'][:, None] + g['w_p_r'][:, None] * slices + 0.5) - row0[:, None]
    assert offsets.max() + 1 < width, 'The block needs more rows than it stores.'
    offsets += np.arange(block_p)[:, None] * (width + 8)
    threads = offsets.reshape(warps, columns_per_warp, -1, THREADS_PER_PIXEL).transpose(0, 2, 1, 3)
    for warp in threads.reshape(-1, THREADS_PER_WARP):
        for tap in TAPS:
            values = np.unique(warp + tap).astype(int)
            clocks += np.bincount(values % MEMORY_BANKS).max()
    return clocks, len(sectors)


def first_row(g, tile, l_first):
    """This function returns the first stored row of each pixel column of a block, as the test kernels choose it."""
    return np.floor((np.rint(g['m0'] + g['w_p_r'] * l_first) - 2) / tile['ROW_ALIGN']) * tile['ROW_ALIGN']


def average_block(model, pixels, block, tile):
    """This function returns the average clocks and L2 bytes of one block and view over a random sample."""
    rng = np.random.default_rng(SEED)
    params = torch.as_tensor(model.get_params('view_params_array'), dtype=torch.float32)
    names = ('n_p', 'centers', 'w_p_c', 'weight_scale', 'm0', 'w_p_r')
    totals = []
    for v in SAMPLED_VIEWS:
        arrays = _geometry_arrays(pixels, params[v:v + 1], model._view_batch_args())
        arrays = {name: array[0].double().numpy() for name, array in zip(names, arrays)}
        for b in rng.integers(0, len(pixels) // tile['BLOCK_P'], BLOCKS_PER_VIEW):
            columns = slice(b * tile['BLOCK_P'], (b + 1) * tile['BLOCK_P'])
            # The last block of slices is left out, because it can be shorter than the others.
            l_first = tile['BLOCK_L'] * rng.integers(0, SLICES // tile['BLOCK_L'])
            totals.append(block({name: array[columns] for name, array in arrays.items()}, tile, l_first))
    clocks, sectors = np.mean(totals, axis=0)
    return clocks, sectors * SECTOR_ROWS * BYTES + PIXEL_ARRAYS * BYTES * tile['BLOCK_P']


def channel_footprints(model, pixels):
    """This function returns the arrays n_p, centers, and w_p_c of the pixel columns for each sampled view."""
    params = torch.as_tensor(model.get_params('view_params_array'), dtype=torch.float32)
    return [[array[0].numpy() for array in _geometry_arrays(pixels, params[v:v + 1], model._view_batch_args())[:3]]
            for v in SAMPLED_VIEWS]


def atomic_additions(footprints, name):
    """This function returns how often the forward kernel ``name`` adds to each row of the sinogram.

    ``footprints`` is the output of channel_footprints.  The result is the average number of atomic additions for one
    pixel, one row, and one view.
    """
    tile = FORWARD_KERNELS[name]
    total = 0
    for n_p, centers, w_p_c in footprints:
        if tile.get('SORTED'):
            order = np.argsort(centers, kind='stable')
            n_p, centers, w_p_c = n_p[order], centers[order], w_p_c[order]
        channels = centers[:, None] + np.array(TAPS)                            # (pixel columns, channels)
        used = (channels >= 0) & (channels < CHANNELS)
        if name != 'today':                                     # The test kernels skip channels with zero weight.
            used &= (w_p_c[:, None] + 1) / 2 - np.abs(n_p[:, None] - channels) > 0
        if not tile.get('KEEP_SUMS'):
            total += used.sum()
            continue
        # A thread keeps one sum for each value of channel % 3.  It adds the sum to the sinogram when the next pixel
        # column needs another channel, and at the end of its block.
        blocks = np.arange(len(centers))[:, None] // tile['BLOCK_P'] * np.ones(len(TAPS), dtype=int)
        for slot in range(len(TAPS)):
            chosen = used & (channels % len(TAPS) == slot)
            keys = np.stack([blocks[chosen], channels[chosen]])
            total += 1 + (np.diff(keys, axis=1) != 0).any(axis=0).sum()
    return total / sum(len(centers) for _, centers, _ in footprints)


def print_atomic_additions(model, subset):
    """This function prints a table of the atomic additions of the forward kernels."""
    print('| Kernel | Atomic additions for all pixels | For a VCD subset |\n|---|---|---|')
    footprints = [channel_footprints(model, torch.as_tensor(pixels)) for pixels in (all_pixels(), subset)]
    for name in FORWARD_KERNELS:
        print(f'| `{name}` | ' + ' | '.join(f'{atomic_additions(each, name):.2f}' for each in footprints) + ' |',
              flush=True)


def main():
    model = nightly_model()
    subsets = vcd_subsets()
    print_atomic_additions(model, subsets[0])
    print()
    print('| Kernel | Pixels | L1 cache and shared memory | Reads from the L2 cache |\n|---|---|---|---|')
    for name, tile in BACK_KERNELS.items():
        # The short-formula kernel reads the same values as today's kernel.  The kernels with an own THREADS_PER_PIXEL
        # are for AMD GPUs.
        if name == 'short_formulas' or 'THREADS_PER_PIXEL' in tile:
            continue
        block = {'today': today_block, 'buffer': buffer_block}.get(name, shared_block)
        for label, pixels, calls in (('all', all_pixels(), 1), ('vcd', subsets[0], len(subsets))):
            clocks, l2_bytes = average_block(model, torch.as_tensor(pixels), block, tile)
            blocks = calls * math.ceil(len(pixels) / tile['BLOCK_P']) * math.ceil(SLICES / tile['BLOCK_L']) * VIEWS
            print(f'| `{name}` | `{label}` | {clocks * blocks / (SMS * CLOCK_HZ):.2f} s '
                  f'| {l2_bytes * blocks / 1e12:.1f} TB, {l2_bytes * blocks / L2_BYTES_PER_SECOND:.2f} s |', flush=True)


if __name__ == '__main__':
    main()
