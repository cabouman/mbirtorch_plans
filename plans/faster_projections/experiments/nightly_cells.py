"""This script measures the nightly's cells of one geometry with two versions of mbirtorch and compares them.

Usage: python nightly_cells.py <mbirtorch clone> <mbirtorch_metrics clone> <output folder> <version> <geometry>

A cell is one operation at one scan size on one number of GPUs.  The script uses the nightly's own measurement code, the
file tooling/scaling_tests/performance_tracking.py of the mbirtorch_metrics repository.  It measures today's version
first and the changed version second.  The argument <version> names the changed version, as in COMMITS of
time_kernels.py.  The argument <geometry> is one of the nightly's geometries, for example cone.  The nightly's code then
compares the results, the memory, and the times of the two runs, as it does for two successive commits.  The script also
writes results.csv, which has one row for each cell.
"""
import csv
import datetime
import os
import sys

from time_kernels import COMMITS, git

# The nightly also measures the direct filter, which has no kernel.  It does not run the VCD test for multi-axis
# parallel beam, but this script does.
OPERATIONS = ['forward', 'back', 'vcd_nonconst']
DEVICE_COUNTS = (1, 2, 4)       # The nightly's code leaves out the numbers above the number of GPUs in the job.


def measure(nightly, version, clone, folder, geometry, platform, settings):
    """This function measures the cells with one version of mbirtorch and returns them in a dictionary."""
    library = os.path.join(folder, f'mbirtorch_{COMMITS[version]}')
    git(clone, 'worktree', 'add', '--detach', library, COMMITS[version])
    config = nightly.build_config(platform, os.path.join(folder, platform), f'{datetime.date.today():%Y%m%d}', version,
                                  library, DEVICE_COUNTS, gate=False)
    config.geometries, config.ops, config.geom_ops = [geometry], OPERATIONS, {}
    config.single_trial_sizes = []              # The nightly measures the largest size only once.
    for name, value in settings.items():
        setattr(config, name, value)
    result = nightly.run(config, platform)
    git(clone, 'worktree', 'remove', '--force', library)
    return {(cell['op'], cell['size'], cell['n_devices']): cell for cell in result['cells']}


def comparison(key, versions, cells):
    """This function returns the row of one cell.  ``cells`` holds the cell of each version."""
    row = dict(zip(('operation', 'size', 'gpus'), key))
    for version, cell in zip(versions, cells):
        row[f'{version}_ms'], row[f'{version}_mb'] = cell.get('min_ms'), cell.get('mem_mb')
    if not any(cell.get('failed') for cell in cells):
        today, changed = (cell['fingerprint'] for cell in cells)
        for name in ('sum', 'l2norm'):
            row[f'{name}_difference'] = abs(changed[name] - today[name]) / abs(today[name])
    return row


def main(clone, metrics, folder, version, geometry, platform='gpu', **settings):
    """This function measures and compares both versions.  ``settings`` replaces values of the nightly's settings."""
    sys.path.insert(0, os.path.join(os.path.abspath(metrics), 'tooling', 'scaling_tests'))
    import performance_tracking as nightly
    print('mbirtorch_metrics commit:', git(metrics, 'rev-parse', 'HEAD'), flush=True)
    folder = os.path.abspath(folder)
    os.makedirs(folder)
    versions = ('today', version)
    today, changed = (measure(nightly, name, clone, folder, geometry, platform, settings) for name in versions)
    rows = [comparison(key, versions, (today[key], changed[key])) for key in today]
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=max(rows, key=len))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main(*sys.argv[1:])
