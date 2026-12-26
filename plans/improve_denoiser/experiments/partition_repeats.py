"""Count the seeds for which vcd_utils.gen_pixel_partition puts one pixel twice in a subset.

The partitions have 128 subsets, the number that the default partitions of recon use after
their first three iterations.  The three regions are 64 by 64 pixels with the inscribed-circle
mask, 63 by 63 pixels without a mask, and 200 by 200 pixels with the mask.  The last region has
more than 16,000 pixels, so its partitions should hold no pixel twice in one subset.

Run with PYTHONPATH set to the root of an mbirtorch checkout:
    PYTHONPATH=<checkout> python partition_repeats.py
"""
import numpy as np

from mbirtorch import vcd_utils

NUM_SUBSETS = 128
NUM_SEEDS = 2000
REGIONS = (((64, 64, 1), True), ((63, 63, 1), False), ((200, 200, 1), True))

for shape, mask in REGIONS:
    repeats = 0
    for seed in range(NUM_SEEDS):
        partition = vcd_utils.gen_pixel_partition(shape, NUM_SUBSETS, use_ror_mask=mask,
                                                  rng=np.random.default_rng(seed))
        if any(len(np.unique(subset)) < len(subset) for subset in partition):
            repeats += 1
    print(f'{shape[0]} by {shape[1]} pixels, mask {mask}: {repeats} of {NUM_SEEDS} seeds give '
          f'a subset with a repeated pixel')
