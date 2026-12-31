"""This script times the checks that mbirtorch makes when a process uses a Triton kernel for the first time.

Usage: python time_first_use.py <mbirtorch clone> <output folder>

mbirtorch compares each kernel with its torch function before it uses the kernel.  Triton compiles the kernels for this
comparison and stores them in a folder, so later processes do not compile them again.  The script runs each version
twice, each time in a new process.  The first run starts with an empty folder, and the second run finds the kernels of
the first one.

The script writes results.csv with the seconds of each check.  time_final_version.md describes the experiment.
"""
import csv
import os
import subprocess
import sys
import time

from time_kernels import environment, source_folder

VERSIONS = ('today', 'corrected', 'best_sizes')
GEOMETRIES = ('cone', 'multiaxis_parallel', 'parallel')
CHECKS = {'cone': 'cone', 'multiaxis_parallel': 'multiaxis', 'parallel': 'parallel'}
DIRECTIONS = ('back', 'forward')
SMALL_SIZE = (4, 16, 16)        # The size of the scan does not matter, because the checks use their own problems.
COLUMNS = ('version', 'run', 'geometry', 'direction', 'seconds', 'usable')


def measure(version, run, path):
    """This function makes the six checks in the current process and adds their times to the file ``path``."""
    import torch
    import nightly_case
    from mbirtorch import kernel_availability

    nightly_case.use_size(*SMALL_SIZE)
    torch.zeros(1, device='cuda')                   # The times then do not contain the start of the GPU.
    kernel_availability.triton_available()          # This is mbirtorch's test of Triton itself.
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        for geometry in GEOMETRIES:
            model = nightly_case.nightly_model(geometry)
            model.configure_devices(num_devices=1)
            for direction in DIRECTIONS:
                check = getattr(kernel_availability, f'{CHECKS[geometry]}_{direction}_kernel_usable')
                start = time.perf_counter()
                usable, reason = check(model)
                torch.cuda.synchronize()
                row = version, run, geometry, direction, round(time.perf_counter() - start, 3), usable
                print(*row, reason, flush=True)
                writer.writerow(row)


def main(clone, folder):
    folder = os.path.abspath(folder)
    os.makedirs(folder)
    with open(os.path.join(folder, 'environment.txt'), 'w') as f:
        f.write(environment(clone))
    path = os.path.join(folder, 'results.csv')
    with open(path, 'w', newline='') as f:
        csv.writer(f).writerow(COLUMNS)
    for version in VERSIONS:
        variables = {'PYTHONPATH': source_folder(version, clone, folder),
                     'TRITON_CACHE_DIR': os.path.join(folder, f'triton_{version}')}
        for run in ('first', 'second'):
            subprocess.run([sys.executable, '-u', os.path.abspath(__file__), version, run, path, 'measure'],
                           env={**os.environ, **variables}, check=True)


if __name__ == '__main__':
    if len(sys.argv) == 5:
        measure(*sys.argv[1:4])
    else:
        main(*sys.argv[1:])
