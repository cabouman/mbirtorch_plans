"""Print the results of run_rounding.py as a Markdown table.

    python summarize.py FOLDER [FOLDER ...]

The first row gives the run-to-run variability of today's recon: the smallest and largest error of its seeds, and the mean RMS
difference between its first seed and the others.  Each other row gives the change of the error, and the RMS difference from
today's recon with the same seed.  All values are divided by the RMS of the reference inside the mask.
"""
import json
import os
import sys

import numpy as np

TODAY = 'float32'


def main(folder):
    with open(os.path.join(folder, 'rounding.jsonl')) as file:
        records = [json.loads(line) for line in file]
    today = {r['seed']: r['error_after_each_iteration'] for r in records if r['case'] == TODAY}
    cases = list(dict.fromkeys(r['case'] for r in records if r['case'] != TODAY))
    iterations = sorted({int(k) for r in records for k in r['difference_from_today']})

    def between_seeds(iteration):
        return np.mean([r['difference_from_today'][str(iteration)] for r in records
                        if r['case'] == TODAY and r['seed'] != min(today)])
    print(f'\n{folder}, seeds of today: {sorted(today)}\n')
    print('| Case | Seeds | ' + ' | '.join(f'Change of error, {k}' for k in iterations) + ' | '
          + ' | '.join(f'Difference, {k}' for k in iterations) + ' |')
    print('| --- ' * (2 + 2 * len(iterations)) + '|')
    errors = [[today[s][k - 1] for s in sorted(today)] for k in iterations]
    print(f'| {TODAY}: error, and difference between seeds | {len(today)} | '
          + ' | '.join(f'{min(e):.5f} to {max(e):.5f}' for e in errors) + ' | '
          + ' | '.join(f'{between_seeds(k):.5f}' if len(today) > 1 else '-' for k in iterations) + ' |')
    for case in cases:
        runs = [r for r in records if r['case'] == case]
        change = [np.mean([r['error_after_each_iteration'][k - 1] - today[r['seed']][k - 1] for r in runs]) for k in iterations]
        difference = [np.mean([r['difference_from_today'][str(k)] for r in runs]) for k in iterations]
        print(f'| {case} | {len(runs)} | ' + ' | '.join(f'{c:+.5f}' for c in change) + ' | '
              + ' | '.join(f'{d:.5f}' for d in difference) + ' |')


if __name__ == '__main__':
    for path in sys.argv[1:]:
        main(path)
