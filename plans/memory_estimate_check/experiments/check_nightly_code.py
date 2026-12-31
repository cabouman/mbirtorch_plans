"""Run the finished comparison of mbirtorch_metrics on past GPU nightly runs, and print the mails it would send.

    python check_nightly_code.py MBIRTORCH_REPO METRICS_ROOT

The script covers the runs of compare_past_runs.py.  It stops with an error if a mail names a different number of
tests than results/past_runs.txt.  It needs about a minute on 4 CPU cores and no GPU.
"""
import concurrent.futures
import glob
import os
import re
import sys
import tempfile

from compare_past_runs import FIRST_COMMIT_TIME, HERE, WORKERS, extract

repo, metrics_root = (os.path.abspath(path) for path in sys.argv[1:3])
sys.path.insert(0, metrics_root + '/tooling/scaling_tests')
import performance_tracking as pt   # noqa: E402
import yaml                         # noqa: E402


def compare(path, lib_root):
    """Return the run with the memory estimates added, but without the measured results that the mail does not use."""
    with open(path) as f:
        run = yaml.load(f, yaml.CSafeLoader)
    with tempfile.NamedTemporaryFile('w', suffix='.yaml') as config:
        yaml.dump(run['config'], config)
        config.flush()
        run['memory_estimate'] = pt.add_memory_estimates(run['cells'], config.name, {'PYTHONPATH': lib_root})
    return run


def main():
    with open(HERE + '/results/past_runs.txt') as f:
        expected = re.findall(r'^(\w+) (\w{8}) (\d{8}): .* (\d+) reported', f.read(), re.M)
    found = []
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        jobs, libs = [], {}
        for branch in ('main', 'prerelease', 'greg_dev'):
            for path in sorted(glob.glob(f'{metrics_root}/results/gpu/{branch}/regression_gpu_*.yaml')):
                commit_time, commit = re.search(r'gpu_(\w+Z)_([0-9a-f]{8})', path).groups()
                if path.endswith('_table.yaml') or commit_time < FIRST_COMMIT_TIME:
                    continue
                if commit not in libs:
                    libs[commit] = extract(repo, commit, f'{tmp}/{commit}')
                jobs.append((branch, commit, pool.submit(compare, path, libs[commit])))
        previous_branch, previous = None, {}
        for branch, commit, job in jobs:
            run = job.result()
            if branch != previous_branch:
                previous_branch, previous = branch, {}
            mail = pt.memory_estimate_mail(run, previous)
            if 'error' not in run['memory_estimate']:
                found.append((branch, commit, run['date'], str(mail.count('\n* '))))
            if mail:
                print(f'---- Mail after the run of {run["date"]} ----\n{mail}')
            previous = run
    assert found == expected, sorted(set(found) ^ set(expected))
    print(f'{len(found)} runs compared.  Each mail names as many tests as results/past_runs.txt.')


if __name__ == '__main__':
    main()
