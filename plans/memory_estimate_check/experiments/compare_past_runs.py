"""Run estimate_check.py on past GPU nightly runs, and list what the planned nightly comparison would have reported.

    python compare_past_runs.py MBIRTORCH_REPO METRICS_ROOT

The script reads every run since 2026-10-10, the day on which mbirtorch.estimate_resources was added.  It also
repeats the comparison for the last run of greg_dev with one error at a time inserted into the estimate.  It needs
about 40 seconds on 4 CPU cores and no GPU.
"""
import concurrent.futures
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST_COMMIT_TIME = '20261010T10'
LIMIT = 1.0         # A test is reported when estimate / measured peak first falls below this value.
WORKERS = 4
ESTIMATE, CONE = 'mbirtorch/_memory_estimate.py', 'mbirtorch/triton_cone.py'
HALF = '\n_original = {0}\n{1}._view_peak_bytes = lambda *args: _original(*args) // 2\n'
# Each inserted error is (description, file, pattern, replacement).  Pattern None appends the replacement.
ERRORS = [
    ('cone back projection: half the memory of each view', CONE, None,
     HALF.format('_cone_back_view_peak_bytes', '_cone_back_view_batch_triton')),
    ('cone forward projection: half the memory of each view', CONE, None,
     HALF.format('_cone_forward_view_peak_bytes', '_cone_forward_view_batch_triton')),
    ('forward projection on one GPU: only one batch of pixels (corrected by 6747238)', ESTIMATE,
     r'if n == 1 or not plan\.pixel_batch:', 'if not plan.pixel_batch:'),
    ('VCD: 6 instead of 9 arrays for the prior', ESTIMATE,
     r'(?m)^QGGMRF_CYLINDERS_COMPILED = 9', 'QGGMRF_CYLINDERS_COMPILED = 6'),
    ('VCD: 5 instead of 7 arrays for the update direction', ESTIMATE,
     r'(?m)^DIRECTION_CYLINDERS = 7', 'DIRECTION_CYLINDERS = 5'),
    ('VCD: no temporary sinograms of the line search', ESTIMATE,
     r'(?m)^LINE_SEARCH_SINOGRAMS_WEIGHTED = 2', 'LINE_SEARCH_SINOGRAMS_WEIGHTED = 0'),
]


def extract(repo, commit, folder):
    os.makedirs(folder)
    archive = subprocess.run(['git', '-C', repo, 'archive', commit, 'mbirtorch'], check=True, capture_output=True)
    subprocess.run(['tar', 'x', '-C', folder], input=archive.stdout, check=True)
    return folder


def ratios(lib_root, metrics_root, run_file, out_file):
    """Return (date, {test: estimate / measured peak}), or (None, last line of the error message)."""
    command = [sys.executable, os.path.join(HERE, 'estimate_check.py'), lib_root, metrics_root, run_file, out_file]
    done = subprocess.run(command, capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '1'})
    if done.returncode:
        return None, done.stderr.strip().splitlines()[-1]
    with open(out_file) as f:
        result = json.load(f)
    return result['date'], {test: estimate / peak for test, (estimate, peak) in result['rows'].items()}


def show(tests, values):
    for test in sorted(tests):
        print(f'      {test:45s}{values[test]:.2f}')


def main(repo, metrics_root):
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        jobs, libs = [], {}
        for branch in ('main', 'prerelease', 'greg_dev'):
            for path in sorted(glob.glob(f'{metrics_root}/results/gpu/{branch}/regression_gpu_*.yaml')):
                commit_time, commit = re.search(r'gpu_(\w+Z)_([0-9a-f]{8})', path).groups()
                if path.endswith('_table.yaml') or commit_time < FIRST_COMMIT_TIME:
                    continue
                if commit not in libs:
                    libs[commit] = extract(repo, commit, f'{tmp}/{commit}')
                out = f'{tmp}/{branch}_{os.path.basename(path)}.json'
                jobs.append((branch, commit, path, pool.submit(ratios, libs[commit], metrics_root, path, out)))
        previous_branch, previous = None, {}
        for branch, commit, path, job in jobs:
            date, now = job.result()
            if date is None:
                print(f'{branch} {commit}: the comparison did not run: {now}')
                continue
            if branch != previous_branch:
                previous_branch, previous = branch, {}
            low = [test for test, ratio in now.items() if ratio < LIMIT]
            new = [test for test in low if previous.get(test, LIMIT) >= LIMIT]
            gone = [test for test, ratio in previous.items() if ratio < LIMIT <= now.get(test, 0)]
            print(f'{branch} {commit} {date}: {len(now)} tests, {len(low)} below {LIMIT:g}, '
                  f'{len(new)} reported, {len(gone)} no longer below')
            show(new, now)
            previous = now

        print('\nInserted errors, last run of greg_dev')
        branch, commit, path, job = jobs[-1]
        correct, tests = job.result()[1], []
        for i, (description, name, pattern, replacement) in enumerate(ERRORS):
            lib_root = extract(repo, commit, f'{tmp}/error{i}')
            with open(f'{lib_root}/{name}') as f:
                text = f.read()
            changed = text + replacement if pattern is None else re.sub(pattern, replacement, text, count=1)
            assert changed != text, description
            with open(f'{lib_root}/{name}', 'w') as f:
                f.write(changed)
            tests.append((description, pool.submit(ratios, lib_root, metrics_root, path, f'{tmp}/error{i}.json')))
        for description, job in tests:
            now = job.result()[1]
            new = [test for test, ratio in now.items() if ratio < LIMIT <= correct[test]]
            changed = sum(abs(now[test] - correct[test]) > 1e-9 for test in now)
            print(f'{description}: {changed} estimates change, {len(new)} reported')
            show(new, now)


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]))
