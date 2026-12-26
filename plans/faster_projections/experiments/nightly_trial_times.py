"""This script shows how much the time of a projection varies in the nightly while the kernel stays the same.

Usage: python nightly_trial_times.py <mbirtorch_metrics clone>

The nightly runs each projection three times in one process.  Its result files hold the shortest time, the mean, and the
standard deviation.  The script calculates the two longer times from these three numbers.  It then prints how much
longer they are than the shortest time.  It uses the projections of all geometries on one GPU at the nightly's two
middle sizes.  time_stages.md describes the result.
"""
import glob
import math
import os
import statistics
import sys

import yaml

SIZES = ('512x448x384', '513x449x385')
# The script counts the runs between each pair of successive limits.  The limits are in milliseconds.
LIMITS_MS = (0, 3.5, 7, 12, math.inf)


def longer_times(cell):
    """This function returns the two longer times of ``cell``, which holds the nightly's result for three runs."""
    total = 3 * cell['mean_ms'] - cell['min_ms']
    squares = 3 * (cell['std_ms']**2 + cell['mean_ms']**2) - cell['min_ms']**2
    difference = math.sqrt(max(0, 2 * squares - total**2))
    return (total - difference) / 2, (total + difference) / 2


def main(metrics):
    paths = glob.glob(os.path.join(metrics, 'results', 'gpu', '*', 'regression_gpu_*.yaml'))
    additional_ms, used_paths = [], set()
    for path in paths:
        with open(path) as f:
            cells = yaml.load(f, yaml.CSafeLoader).get('cells', [])
        for cell in cells:
            if (cell['op'] in ('forward', 'back') and cell['size'] in SIZES and cell['n_devices'] == 1
                    and cell.get('trials') == 3 and cell.get('min_ms')):
                additional_ms += [time - cell['min_ms'] for time in longer_times(cell)]
                used_paths.add(path)
    print(f'{len(additional_ms)} runs from {len(used_paths)} files')
    for low, high in zip(LIMITS_MS, LIMITS_MS[1:]):
        inside = [time for time in additional_ms if low <= time < high]
        if inside:
            print(f'{low} to {high} ms longer than the shortest run: {len(inside) / len(additional_ms):.1%} of the '
                  f'runs, median {statistics.median(inside):.1f} ms')


if __name__ == '__main__':
    main(*sys.argv[1:])
