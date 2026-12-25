"""This script times one cone beam back projection on one GPU, with today's kernel and with each test kernel.

Usage: python time_back_kernels.py <output folder>

The case is the largest cone beam case of the nightly (nightly_case.py).  Each kernel runs in its own process and
inside mbirtorch's own back projection.  Each kernel projects two sets of pixels:
    all    one call with every pixel column, as in the nightly
    vcd    128 calls, one for each subset of a VCD partition; together they cover every pixel column
The script writes results.csv and prints it as a table.  time_back_kernels.md describes the test.
"""
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
import time

REPEATS = 5                     # The number of timed projections, after one projection that compiles the kernel.
CLOCK_SAMPLE_MS = 100           # nvidia-smi reads the clock and the power this often during the timed projections.
COUNTER_SECONDS = 8             # A separate run of this length reads the GPU's activity counters, once per second.
# These are the numbers of the counters in NVIDIA's management library (nvmlGpmMetricId_t).
COUNTERS = {'sm_active_pct': 2, 'warps_in_use_pct': 3, 'integer_pct': 4, 'dram_pct': 10, 'fp32_pct': 12}
PIXEL_SETS = ('all', 'vcd')
MB = 2**20


def as_number(text):
    """This function converts a reading of nvidia-smi to a float.  The result is NaN if the reading is not a number."""
    try:
        return float(text)
    except ValueError:
        return float('nan')


class ClockMonitor:
    """This class reads the GPU clock and power with nvidia-smi while a ``with`` block runs."""

    def __init__(self, uuid):
        self.command = ['nvidia-smi', '-i', uuid, '--format=csv,noheader,nounits', f'--loop-ms={CLOCK_SAMPLE_MS}',
                        '--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active']

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True)
        return self

    def __exit__(self, *exception):
        self.process.terminate()
        rows = [line.split(', ') for line in self.process.communicate()[0].splitlines()]
        clocks, powers, temperatures = ([as_number(row[i]) for row in rows if len(row) == 4] for i in range(3))
        self.summary = {'clock_min_mhz': min(clocks, default=None), 'power_max_w': max(powers, default=None),
                        'temperature_max_c': max(temperatures, default=None),
                        'throttle_reasons': ' '.join(sorted({row[3] for row in rows if len(row) == 4}))}


def read_counters(project, uuid, path):
    """This function repeats ``project`` while nvidia-smi reads the activity counters of the GPU.

    It writes the readings to ``path`` and returns the median of each counter.  Each value is a percentage.  The
    values are NaN or missing if the driver does not allow the readings.
    """
    command = ['nvidia-smi', 'dmon', '-i', uuid, '-s', 'p', '-d', '1', '-c', str(COUNTER_SECONDS),
               '--gpm-metrics=' + ','.join(str(number) for number in COUNTERS.values()), '--format', 'csv,nounit']
    with open(path, 'w') as f:
        process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        while process.poll() is None:
            project()
    with open(path) as f:
        rows = [line.split(',')[-len(COUNTERS):] for line in f if line.strip() and not line.startswith('#')]
    # The first and the last reading can include time without work.
    rows = [[as_number(value) for value in row] for row in rows[1:-1] if len(row) == len(COUNTERS)]
    return {name: statistics.median(column) for name, column in zip(COUNTERS, zip(*rows))}


def largest_relative_difference(a, b):
    """This function returns the largest difference of two arrays, relative to the largest value of ``b``."""
    rows = 2**16                # The function compares this many pixel columns at a time to save memory.
    largest = max(float((x - y).abs().max()) for x, y in zip(a.split(rows), b.split(rows)))
    return largest / float(b.abs().max())


def measure(name, pixel_set, folder, label):
    """This function measures one kernel on one set of pixels in the current process and writes a JSON file."""
    import torch
    import mbirtorch
    from back_kernels import LaunchTimer, use_kernel
    from nightly_case import CHANNELS, ROWS, SEED, VIEWS, all_pixels, nightly_model, vcd_subsets

    assert torch.cuda.is_available(), 'NOT ON GPU'
    print('library under test:', mbirtorch.__file__, flush=True)
    uuid = f'GPU-{torch.cuda.get_device_properties(0).uuid}'
    model, timer = nightly_model(), LaunchTimer()
    model.configure_devices(num_devices=1)
    use_kernel(model, name, timer)
    sino = torch.rand((VIEWS, ROWS, CHANNELS), generator=torch.Generator('cuda').manual_seed(SEED), device='cuda')
    pixel_lists = [all_pixels()] if pixel_set == 'all' else list(vcd_subsets('cuda'))

    def project():
        """This function back projects every pixel column once and returns the last output."""
        result = None
        for pixels in pixel_lists:
            result = None                       # The last output is released before the next one is made.
            result = model.sparse_back_project(sino, pixels)
        torch.cuda.synchronize()
        return result

    project()
    timer.seconds()
    seconds, kernel_seconds, peaks, result = [], [], [], None
    with ClockMonitor(uuid) as clock:
        for _ in range(REPEATS):
            result = None
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = project()
            seconds.append(time.perf_counter() - start)
            kernel_seconds.append(timer.seconds())
            peaks.append(torch.cuda.max_memory_allocated() / MB)
    use_kernel(model, 'today', timer)
    reference = model.sparse_back_project(sino, pixel_lists[-1])
    difference = largest_relative_difference(result, reference)
    result = reference = None
    use_kernel(model, name, timer)
    counters = read_counters(project, uuid, os.path.join(folder, f'counters_{label}.txt'))

    record = {'kernel': name, 'pixels': pixel_set, 'seconds_min': min(seconds), 'seconds_max': max(seconds),
              'kernel_seconds_min': min(kernel_seconds), 'peak_mb': max(peaks),
              'difference_from_today': difference, **clock.summary, **counters}
    with open(os.path.join(folder, f'record_{label}.json'), 'w') as f:
        json.dump(record, f)


def environment():
    """This function returns the versions that the results depend on, as lines of text."""
    import torch
    import triton
    import mbirtorch
    source = os.path.dirname(os.path.dirname(os.path.abspath(mbirtorch.__file__)))
    commit = subprocess.run(['git', '-C', source, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    driver = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                            capture_output=True, text=True).stdout.strip()
    return (f'mbirtorch {mbirtorch.__version__} at {commit}, from {source}\n'
            f'torch {torch.__version__}, CUDA {torch.version.cuda}, triton {triton.__version__}\n'
            f'GPU and driver: {driver}\n')


def table(records):
    """This function returns the results as a Markdown table."""
    columns = {'kernel': '{}', 'pixels': '{}', 'seconds_min': '{:.3f}', 'seconds_max': '{:.3f}',
               'kernel_seconds_min': '{:.3f}', 'peak_mb': '{:.1f}', 'difference_from_today': '{:.1e}',
               'clock_min_mhz': '{}', 'power_max_w': '{}', 'throttle_reasons': '{}',
               **{name: '{}' for name in COUNTERS}}
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for record in records:
        cells = [form.format(record[name]) if record.get(name) is not None else '-' for name, form in columns.items()]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main(folder):
    from back_kernels import KERNELS
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'environment.txt'), 'w') as f:
        f.write(environment())
    records, failures = [], []
    # Today's kernel runs first and last.  A difference between the two runs shows how much the GPU drifts.
    for pixel_set in PIXEL_SETS:
        for position, name in enumerate([*KERNELS, 'today']):
            label = f'{pixel_set}_{position}_{name}'
            start = time.perf_counter()
            command = [sys.executable, '-u', os.path.abspath(__file__), folder, name, pixel_set, label]
            if subprocess.run(command).returncode:
                failures.append(label)
                continue
            with open(os.path.join(folder, f'record_{label}.json')) as f:
                records.append(json.load(f))
            print(f'{label}: {records[-1]["seconds_min"]:.3f} s; the process took '
                  f'{time.perf_counter() - start:.0f} s', flush=True)
    names = list(dict.fromkeys(name for record in records for name in record))
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(records)
    with open(os.path.join(folder, 'environment.txt')) as f:
        print(f.read())
    print(table(records))
    print('failed:', ', '.join(failures) or 'none')
    return len(failures)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        sys.exit(main(sys.argv[1]))
    measure(name=sys.argv[2], pixel_set=sys.argv[3], folder=sys.argv[1], label=sys.argv[4])
