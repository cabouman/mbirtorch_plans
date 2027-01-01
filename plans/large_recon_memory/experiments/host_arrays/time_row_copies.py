"""Time the copies of scattered cylinders between host memory and the GPUs.

    python time_row_copies.py --gpus 4 --folder out

Each GPU holds one range of slices, as in ``recon``, and all GPUs copy at the same time.  See time_row_copies.md.
"""
import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import host_rows
import measure

NUM_SLICES = 3048            # slices of the large example in plan.md
SUBSET_PIXELS = 57_000       # pixels of one of 128 subsets of that example
REPEATS = 7                  # the median of these is reported
SPREAD_BUFFER_MIB = (4, 64)  # sizes of the staging buffers whose pages are spread over the memory


def on_all(pool, devices, function):
    """Run ``function(i)`` for every device at the same time, wait for the devices, and return the time in seconds."""
    def run(i):
        function(i)
        if devices[i].type == 'cuda':
            torch.cuda.synchronize(devices[i])
    start = time.perf_counter()
    list(pool.map(run, range(len(devices))))
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--gpus', type=int, default=1, help='number of GPUs; 0 runs the script on the CPU')
    parser.add_argument('--gib', type=float, default=32, help='size of the host array')
    parser.add_argument('--folder', default='.', help='folder of the results')
    args = parser.parse_args()

    devices = [torch.device('cuda', i) for i in range(args.gpus)] or [torch.device('cpu')]
    num = len(devices)
    width = NUM_SLICES // num
    num_pixels = int(args.gib * 2 ** 30 / (4 * width * num))
    cpus = host_rows.available_cpus()
    threads = max(1, cpus // num)
    torch.set_num_threads(threads)
    pool = ThreadPoolExecutor(num)
    rng = np.random.default_rng(0)
    rates = {}

    def rate(name, function, prepare=None):
        """Record the median rate in GB/s of all devices together.  Each repeat uses new random rows."""
        seconds = []
        for _ in range(REPEATS):
            rows[:] = [torch.from_numpy(np.sort(rng.choice(num_pixels, SUBSET_PIXELS, replace=False))) for _ in devices]
            if prepare:
                on_all(pool, devices, prepare)
            seconds.append(on_all(pool, devices, function))
        rates[name] = num * SUBSET_PIXELS * width * 4 / 1e9 / statistics.median(seconds)
        print(f'{name:55s} {rates[name]:7.1f} GB/s', flush=True)

    def filled(shape):
        """Return a host array whose pages are in memory."""
        array = host_rows.host_zeros(shape)
        list(pool.map(lambda piece: array[piece].fill_(1.0), host_rows.split(shape[0], num)))
        return array

    print(f'{num} x {devices[0]}, {cpus} CPU cores, {threads} threads per device, rows of {4 * width} bytes, '
          f'{args.gib} GiB', flush=True)
    rows = [None] * num
    arrays = [filled((num_pixels, width)) for _ in devices]
    copiers = [host_rows.RowCopier(device, width) for device in devices]
    targets = [torch.empty((SUBSET_PIXELS, width), device=device) for device in devices]
    buffers = [torch.ones((SUBSET_PIXELS, width), pin_memory=args.gpus > 0) for _ in devices]

    for count in sorted({1, 2, 4, 8, threads} & set(range(threads + 1))):
        torch.set_num_threads(count)
        # A new pool is needed, because a thread keeps the number of threads of its first call.
        with ThreadPoolExecutor(num) as few:
            pool, all_threads = few, pool
            rate(f'collect rows in host memory, {count} threads per device',
                 lambda i: torch.index_select(arrays[i], 0, rows[i], out=buffers[i]))
            pool = all_threads
    torch.set_num_threads(threads)
    rate('copy contiguous pinned memory to the device', lambda i: targets[i].copy_(buffers[i], non_blocking=True))
    rate('collect rows and copy them to the device', lambda i: copiers[i].upload(arrays[i], rows[i], targets[i]))
    if num > 1:
        whole = filled((num_pixels, width * num))
        rate('the same from one array that holds all slices',
             lambda i: copiers[i].upload(whole[:, i * width:(i + 1) * width], rows[i], targets[i]))
    else:
        whole = arrays[0]
    rate('copy from the device to host memory', lambda i: copiers[i].download(targets[i], buffers[i]))
    rate('add rows to the host array', lambda i: copiers[i].add_rows(arrays[i], rows[i], buffers[i], 0.5))

    ordinary = [filled((SUBSET_PIXELS, width)) for _ in devices]      # its pages are not pinned
    rate('copy from the device to ordinary host memory', lambda i: copiers[i].download(targets[i], ordinary[i]))
    for mib in SPREAD_BUFFER_MIB:
        spread = list(pool.map(lambda device: host_rows.RowCopier(device, width, mib * 2 ** 20, spread=True), devices))
        name = f'spread buffers of {mib} MiB'
        rate(f'collect rows and copy them, {name}', lambda i: spread[i].upload(arrays[i], rows[i], targets[i]))
        rate(f'copy to ordinary host memory, {name}', lambda i: spread[i].download(targets[i], ordinary[i]))
        for copier in spread:
            copier.close()

    # The GPUs use one array that holds all slices, as in host_recon.py.
    start = time.perf_counter()
    locked = host_rows.PageLockedArray(whole, devices[0])
    lock_seconds = time.perf_counter() - start
    print(f'locking the pages of {args.gib} GiB took {lock_seconds:.1f} s', flush=True)
    mapped = [locked.on(device)[:, i * width:(i + 1) * width] for i, device in enumerate(devices)]
    gpu_rows = [None] * num

    def rows_to_gpu(i):
        gpu_rows[i] = rows[i].to(devices[i])
    rate('the GPU reads scattered rows itself',
         lambda i: torch.index_select(mapped[i], 0, gpu_rows[i], out=targets[i]), rows_to_gpu)
    rate('the GPU writes scattered rows itself',
         lambda i: mapped[i].index_copy_(0, gpu_rows[i], targets[i]), rows_to_gpu)
    del mapped
    locked.release()

    record = {'environment': measure.environment(), 'gpus': args.gpus, 'cpu_cores': cpus, 'row_bytes': 4 * width,
              'array_gib': args.gib, 'rows_per_copy': SUBSET_PIXELS, 'gb_per_second': rates,
              'seconds_to_lock_pages': lock_seconds}
    name = f'row_copies_{args.gpus}gpu_{record["environment"]["node"]}_{os.environ.get("SLURM_JOB_ID", "local")}.json'
    os.makedirs(args.folder, exist_ok=True)
    with open(os.path.join(args.folder, name), 'w') as file:
        json.dump(record, file, indent=1)


if __name__ == '__main__':
    main()
