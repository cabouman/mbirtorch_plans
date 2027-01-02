"""Print tables from the result files of run_starts.py, run_sweep.py, and match_regularization.py.

    python summarize.py starts_small_local.json --levels 0.03 0.01 0.003

For each run, the first table gives the projection work and the seconds that the run needed before its error fell to each level.
Both include everything since the start of the run, and they are interpolated between iterations.  The second table gives the
error after some of the iterations, and the smooth part of the error.
"""
import argparse
import json

import numpy as np

BLOCK = 8                      # slices in each group of run_starts.py
NAMES = ('variant', 'slabs', 'start', 'schedule', 'factor', 'sigma_x_factor', 'seed')     # entries that identify a run


def name_of(run):
    """Return the entries of a record that identify the run, as a text."""
    return ', '.join(str(run[key]) if key in ('variant', 'start', 'schedule') else f'{key} {run[key]}'
                     for key in NAMES if key in run)


def totals(run, key):
    """Return the total of ``key`` ('work' or 'seconds') at the start of the iterations and after each iteration."""
    total, result = 0.0, []
    for segment in run['segments']:
        if segment['step'] == 'iteration' and not result:
            result.append(total)
        total += segment[key]
        if segment['step'] == 'iteration':
            result.append(total)
    return result


def reached(errors, amounts, level):
    """Return the amount at which the error first falls to ``level``, interpolated in the logarithm of the error, or None."""
    for k, error in enumerate(errors):
        if error <= level:
            if k == 0:
                return amounts[0]
            part = np.log(errors[k - 1] / level) / np.log(errors[k - 1] / error)
            return amounts[k - 1] + part * (amounts[k] - amounts[k - 1])
    return None


def print_table(header, rows):
    print('| ' + ' | '.join(header) + ' |')
    print('| ' + ' | '.join('---' for _ in header) + ' |')
    for row in rows:
        print('| ' + ' | '.join('-' if value is None else value if isinstance(value, str) else f'{value:.4g}'
                                for value in row) + ' |')
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('files', nargs='+')
    parser.add_argument('--levels', type=float, nargs='+', required=True, help='error levels of the first table')
    parser.add_argument('--slices', type=int, nargs=2, metavar=('FIRST', 'END'),
                        help='use the error of these slices only; both numbers should be multiples of the block of run_starts.py')
    parser.add_argument('--iterations', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5, 6, 8, 10, 15])
    args = parser.parse_args()
    runs = []
    for file in args.files:
        with open(file) as stream:
            runs += json.load(stream)['runs']
    parts = ['total', 'smooth']
    if args.slices:
        parts = ['total']
        groups = slice(args.slices[0] // BLOCK, args.slices[1] // BLOCK)
        for run in runs:
            for error in run['error_after_each_iteration']:
                error['total'] = (sum(error['squares'][groups]) / sum(error['norms'][groups])) ** 0.5

    rows = []
    for run in runs:
        errors = [error['total'] for error in run['error_after_each_iteration']]
        work, seconds = totals(run, 'work'), totals(run, 'seconds')
        rows.append([name_of(run), work[0], *(reached(errors, work, level) for level in args.levels),
                     *(reached(errors, seconds, level) for level in args.levels), run['gpu_allocated_gib'],
                     run.get('difference_from_first_run', {}).get('total')])
    print_table(['Run', 'Work before the iterations', *(f'Work to {level}' for level in args.levels),
                 *(f'Seconds to {level}' for level in args.levels), 'GPU GiB', 'Difference from the first run'], rows)
    for part in parts:
        last = max(len(run['error_after_each_iteration']) for run in runs) - 1
        iterations = [k for k in args.iterations if k <= last]
        errors = [dict(enumerate(error[part] for error in run['error_after_each_iteration'])) for run in runs]
        print_table([f'Error after iteration, {part}', *(str(k) for k in iterations)],
                    [[name_of(run), *(error.get(k) for k in iterations)] for run, error in zip(runs, errors)])


if __name__ == '__main__':
    main()
