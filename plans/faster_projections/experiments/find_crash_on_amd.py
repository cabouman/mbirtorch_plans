"""This script looks for the cause of a crash on an MI210.

Usage: python find_crash_on_amd.py <mbirtorch commit folder> <single_parts, combinations, or the names of parts>

The test kernels for ordinary parallel beam crash there if they project subsets of 6026 pixel columns.  The errors are
in host memory, and they differ from run to run.  The same kernels finish if they project all pixels at once.  This
script repeats each part of a projection many times.  Every part runs in its own process, so a crash ends only this
part.  The script then runs a part that crashed again in the debugger rocgdb, which prints the functions that each
thread was running.  If the arguments name a single part, it runs in the process of the script.

In the first job (48448562), each part finished when it ran alone.  Only a kernel together with the sorting crashed.
The parts in COMBINATIONS therefore change one thing in this combination:
    triton_with_sort                 the combination that crashed
    without_events                   the same without the CUDA events that measure the time
    float_order                      it sorts 32-bit floats, as mbirtorch's own forward kernel does
    channel_order                    it sorts the 16-bit channels, as the C++ kernels for cone beam do
    keys_without_sort                it computes the keys, but it does not sort them
    sort_of_fixed_keys               it sorts keys that were computed before
    order_stays_in_memory            the program keeps the last eight orders, so PyTorch does not reuse their memory
    matrix_product                   a matrix product replaces the kernel
    launches_wait                    HIP waits for each kernel (the variable HIP_LAUNCH_BLOCKING)
    without_profiler                 the profiler library of ROCm does not load (ROCPROFILER_REGISTER_ENABLED)
    events_without_time              the events do not measure the time, as the events in mbirtorch

In the second job (48448824), only without_events, launches_wait, and without_profiler finished.  The third job
(48449215) ran events_without_time, which crashed too.  The crash therefore needs three things: the profiler library,
events, and work that starts while a kernel still runs.  run_on_negishi.sh sets the variable of without_profiler, so the
experiments can measure the time.  mbirtorch itself uses events when a reconstruction runs on several GPUs.
"""
import collections
import contextlib
import os
import subprocess
import sys
import time

REPETITIONS = 2000
DEBUGGER = '/opt/rocm/bin/rocgdb'
SINGLE_PARTS = ('geometry', 'sort_floats', 'sort_channels_128', 'sort_channels_64', 'sort_channels_32', 'arange',
                'index', 'remainder', 'keys', 'orders_1', 'orders_2', 'orders_4', 'orders_2_without_events',
                'triton_fixed_order', 'cuda_fixed_order')
COMBINATIONS = ('triton_with_sort', 'without_events', 'float_order', 'channel_order', 'keys_without_sort',
                'sort_of_fixed_keys', 'order_stays_in_memory', 'matrix_product', 'launches_wait', 'without_profiler',
                'events_without_time')
VARIABLES = {'launches_wait': {'HIP_LAUNCH_BLOCKING': '1'}, 'without_profiler': {'ROCPROFILER_REGISTER_ENABLED': '0'}}


def functions():
    """This function returns a dictionary with one function for each part."""
    import torch
    import test_kernels as t
    from nightly_case import ROWS, nightly_model, vcd_subsets

    model = nightly_model('parallel')
    model.configure_devices(num_devices=1)
    a = model._view_batch_args()
    angles = torch.as_tensor(model.get_params('angles'), dtype=torch.float32, device='cuda')[:128]
    pixels, channels, rows = vcd_subsets('cuda')[0], a['num_channels'], ROWS
    geometry = t._parallel_geometry(pixels, angles, a)
    n_p, centers = geometry[:2]
    last_views = torch.arange(1, 129, 2, device='cuda')
    values = torch.rand((len(pixels), rows), device='cuda')
    out = torch.zeros((len(angles), channels, rows), device='cuda')
    argsort, pixel_orders, timer = torch.argsort, t.pixel_orders, t.GpuTimer()

    def keys():
        torch.argsort = lambda key, dim: key.long()
        pixel_orders(n_p, 2, channels)
        torch.argsort = argsort

    def launch(name, fixed_order):
        tile = t.PARALLEL_FORWARD_KERNELS[name]
        if fixed_order:
            order = pixel_orders(n_p.cpu(), tile['VIEWS'], channels).to('cuda')
            t.pixel_orders = lambda *args: order
        return lambda: t._launch_parallel('forward', geometry, values, out, rows, channels, tile, timer)

    def combination(name):
        fixed_order, orders = pixel_orders(n_p.cpu(), 2, channels).to('cuda'), collections.deque(maxlen=8)
        saved_keys, saved_events = [], []
        torch.argsort = lambda key, dim: saved_keys.append(key) or argsort(key, dim=dim)
        pixel_orders(n_p, 2, channels)
        torch.argsort = argsort

        def before_fixed_order(function):
            def order(*args):
                function()
                return fixed_order
            return order

        def order_that_stays(*args):
            orders.append(pixel_orders(*args))
            return orders[-1]

        @contextlib.contextmanager
        def part_without_time(name):
            events = torch.cuda.Event(), torch.cuda.Event()
            saved_events.append(events)
            events[0].record()
            yield
            events[1].record()

        def product():
            with timer.part('order'):
                pixel_orders(n_p, 2, channels)
            with timer.part('kernel'):
                matrix @ matrix

        if name == 'without_events':
            timer.part = lambda name: contextlib.nullcontext()
        if name == 'events_without_time':
            timer.part = part_without_time
        if name == 'matrix_product':
            matrix = torch.rand((3072, 3072), device='cuda')
            return product
        other_orders = {'float_order': lambda *args: argsort(n_p[::2], dim=1).int(),
                        'channel_order': lambda *args: argsort(centers[::2].short(), dim=1).int(),
                        'keys_without_sort': before_fixed_order(keys),
                        'sort_of_fixed_keys': before_fixed_order(lambda: argsort(saved_keys[0], dim=1).int()),
                        'order_stays_in_memory': order_that_stays}
        t.pixel_orders = other_orders.get(name, pixel_orders)
        return launch('sums_triton_2_views', False)

    parts = {'geometry': lambda: t._parallel_geometry(pixels, angles, a),
             'sort_floats': lambda: argsort(n_p, dim=1),
             **{f'sort_channels_{128 // step}': lambda step=step: argsort(centers[::step].short(), dim=1)
                for step in (1, 2, 4)},
             'arange': lambda: torch.arange(1, 129, 2, device='cuda').clamp_(max=127),
             'index': lambda: n_p[last_views],
             'remainder': lambda: torch.remainder(torch.round(n_p), 2),
             'keys': keys,
             **{f'orders_{views}': lambda views=views: pixel_orders(n_p, views, channels) for views in (1, 2, 4)},
             'orders_2_without_events': lambda: pixel_orders(n_p, 2, channels)}
    kernels = {'triton_fixed_order': lambda: launch('sums_triton_2_views', True),
               'cuda_fixed_order': lambda: launch('sums_cuda_2_views', True),
               **{name: lambda name=name: combination(name) for name in COMBINATIONS}}
    return parts, kernels, timer


def run(part):
    """This function repeats one part in the current process."""
    import torch

    parts, kernels, timer = functions()
    function = kernels[part]() if part in kernels else parts[part]
    start = time.perf_counter()
    for _ in range(REPETITIONS):
        if part.endswith('without_events'):
            function()
        else:
            with timer.part(part):
                function()
    torch.cuda.synchronize()
    seconds = timer.seconds()
    print(f'{part}: finished after {time.perf_counter() - start:.2f} s, GPU time {seconds}', flush=True)


def main(folder, names):
    """This function runs each part in its own process, and it runs the parts that crash again in the debugger."""
    # UCX is a library that PyTorch loads.  It handles errors itself unless this variable is 'none'.  With the last
    # variable, the C library stops the process as soon as it finds an error in its memory.
    environment = {**os.environ, 'PYTHONPATH': folder, 'UCX_HANDLE_ERRORS': 'none', 'PYTHONFAULTHANDLER': '1'}
    # run_on_negishi.sh sets this variable, but only the part without_profiler needs it.
    environment.pop('ROCPROFILER_REGISTER_ENABLED', None)
    crashed = []
    for part in names:
        command = [sys.executable, os.path.abspath(__file__), folder, part]
        result = subprocess.run(command, env={**environment, **VARIABLES.get(part, {})}, capture_output=True, text=True)
        lines = (result.stdout + result.stderr).splitlines()
        lines = [line for line in lines if not line.startswith(('(null)', 'Extension modules'))]
        print(f'=== {part}: exit code {result.returncode}', *lines[-12:], sep='\n', flush=True)
        if result.returncode != 0:
            crashed.append(part)
    print('crashed:', *(crashed or ['none']), flush=True)
    for part in crashed[:1]:
        command = [DEBUGGER, '-batch', '-ex', 'run', '-ex', 'thread apply all backtrace 30', '--args', sys.executable,
                   os.path.abspath(__file__), folder, part]
        result = subprocess.run(command, env={**environment, 'MALLOC_CHECK_': '3'}, capture_output=True, text=True)
        lines = [line for line in (result.stdout + result.stderr).splitlines() if not line.startswith('[')]
        print(f'=== {part} in the debugger', *lines[-160:], sep='\n', flush=True)


if __name__ == '__main__':
    names = {'single_parts': SINGLE_PARTS, 'combinations': 2 * COMBINATIONS}.get(sys.argv[2], sys.argv[2:])
    if len(names) == 1:
        run(names[0])
    else:
        main(sys.argv[1], names)
