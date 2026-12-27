"""This script looks for the cause of a crash on an MI210.

Usage: python find_crash_on_amd.py <mbirtorch commit folder> [<part>]

The test kernels for ordinary parallel beam crash there if they project subsets of 6026 pixel columns.  The errors are
in host memory, and they differ from run to run.  The same kernels finish if they project all pixels at once.  This
script repeats each part of a projection many times.  Every part runs in its own process, so a crash ends only this
part.  The script then runs a part that crashed again in the debugger rocgdb, which prints the functions that each
thread was running.
"""
import os
import subprocess
import sys
import time

REPETITIONS = 2000
DEBUGGER = '/opt/rocm/bin/rocgdb'
PARTS = ('geometry', 'sort_floats', 'sort_channels_128', 'sort_channels_64', 'sort_channels_32', 'arange', 'index',
         'remainder', 'keys', 'orders_1', 'orders_2', 'orders_4', 'orders_2_without_events', 'triton_fixed_order',
         'cuda_fixed_order', 'triton_with_sort')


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
    kernels = {'triton_fixed_order': ('sums_triton_2_views', True), 'cuda_fixed_order': ('sums_cuda_2_views', True),
               'triton_with_sort': ('sums_triton_2_views', False)}
    return parts, {name: lambda arguments=arguments: launch(*arguments) for name, arguments in kernels.items()}, timer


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


def main(folder):
    """This function runs each part in its own process, and it runs the parts that crash again in the debugger."""
    # UCX is a library that PyTorch loads.  It handles errors itself unless this variable is 'none'.  With the last
    # variable, the C library stops the process as soon as it finds an error in its memory.
    environment = {**os.environ, 'PYTHONPATH': folder, 'UCX_HANDLE_ERRORS': 'none', 'PYTHONFAULTHANDLER': '1'}
    crashed = []
    for part in PARTS:
        command = [sys.executable, os.path.abspath(__file__), folder, part]
        result = subprocess.run(command, env=environment, capture_output=True, text=True)
        lines = (result.stdout + result.stderr).splitlines()
        print(f'=== {part}: exit code {result.returncode}', *lines[-25:], sep='\n', flush=True)
        if result.returncode != 0:
            crashed.append(part)
    print('crashed:', *(crashed or ['none']), flush=True)
    for part in crashed[:3]:
        command = [DEBUGGER, '-batch', '-ex', 'run', '-ex', 'thread apply all backtrace 30', '--args', sys.executable,
                   os.path.abspath(__file__), folder, part]
        result = subprocess.run(command, env={**environment, 'MALLOC_CHECK_': '3'}, capture_output=True, text=True)
        lines = [line for line in (result.stdout + result.stderr).splitlines() if not line.startswith('[')]
        print(f'=== {part} in the debugger', *lines[-160:], sep='\n', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        run(sys.argv[2])
    else:
        main(sys.argv[1])
