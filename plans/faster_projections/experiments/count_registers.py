"""This script lists the registers that the cone back kernel needs for several footprints.  It needs no GPU.

Usage: python count_registers.py

It compiles the kernel for an H100 and for an MI210.  A footprint covers a number of detector channels and rows, and
one thread computes 1 to 16 slices.  Each line of the output has the number of registers of a thread and the number of
bytes that the thread stores in GPU memory.  The compiler stores values there if there are not enough registers.
time_block_sizes.md lists the results.
"""
import contextlib
import io
import os
import re
import types

os.environ['TRITON_DUMP_PTXAS_LOG'] = '1'       # NVIDIA's compiler then prints the number of registers.
import torch
import triton
from triton.backends.compiler import GPUTarget

import mbirtorch.triton_cone as triton_cone
from count_instructions import ROWS, CHANNELS, common_arguments, compile_kernel
from nightly_case import SLICES

TARGETS = {'H100': GPUTarget('cuda', 90, 32), 'MI210': GPUTarget('hip', 'gfx90a', 64)}
RADII = ((1, 1), (1, 2), (2, 2), (3, 3), (5, 5))        # A radius of r gives 2 r + 1 channels or rows.
SLICES_PER_THREAD = (1, 2, 4, 8, 16)
NVIDIA_LOG = r'(\d+) bytes stack frame[\s\S]*?Used (\d+) registers'
AMD_CODE = r'\.private_segment_fixed_size: (\d+)[\s\S]*?\.vgpr_count:\s+(\d+)'


def registers(target, radii, groups):
    """This function compiles the kernel for one size.

    It returns the number of registers of a thread and the number of bytes that a thread stores in GPU memory.
    """
    amd, threads = target.backend == 'hip', target.warp_size
    floats, geometry, counts, scalars = common_arguments()
    order = triton_cone._cone_kernel_order(ROWS, CHANNELS, radii[1])
    arguments = [*geometry, floats, floats, *counts, order.stored_rows, SLICES, 0, 0, CHANNELS * order.stored_rows,
                 *scalars, float(ROWS)]
    constants = dict(DET_CHANNEL_RADIUS=radii[0], DET_ROW_RADIUS=radii[1], COEFF_POWER=1, FIRST_ROW=order.first_row,
                     ACCUMULATE=False, BLOCK_P=triton_cone.CONE_BACK_NUM_WARPS, GROUPS=groups, GROUP_SLICES=threads,
                     REUSE_CENTER=amd)
    options = dict(num_warps=triton_cone.CONE_BACK_NUM_WARPS, num_stages=triton_cone.CONE_BACK_NUM_STAGES)
    if amd and groups >= triton_cone.CONE_BACK_MI200_MIN_GROUPS:
        options['waves_per_eu'] = triton_cone.CONE_BACK_MI200_WAVES_PER_EU
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        asm = compile_kernel(triton_cone._cone_back_kernel, arguments, constants, options, target)
    stack, count = re.search(*((AMD_CODE, asm['amdgcn']) if amd else (NVIDIA_LOG, log.getvalue()))).groups()
    return int(count), int(stack)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name, target in TARGETS.items():
        # mbirtorch's functions ask Triton for the GPU of this computer.
        driver = types.SimpleNamespace(get_current_target=lambda: target)
        triton.runtime.driver = types.SimpleNamespace(active=driver)
        for radii in RADII:
            for groups in SLICES_PER_THREAD:
                count, stack = registers(target, radii, groups)
                print(f'{name}: {2 * radii[0] + 1} x {2 * radii[1] + 1} channels and rows, {groups} slices per thread: '
                      f'{count} registers, {stack} bytes', flush=True)
