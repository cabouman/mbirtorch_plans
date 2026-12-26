"""This script runs mbirtorch's own tests of the cone kernels on the CPU, in Triton's interpreter.

The clone must contain the changed kernels of the branch claude/project-thread-nmq2cq, because the interpreter cannot
run the 64-bit indices of today's kernels.  mbirtorch skips these tests on a computer without a CUDA GPU.
The script also compares both kernels with a float64 evaluation at the size of the nightly case.
Usage: PYTHONPATH=<changed mbirtorch clone> python check_changed_kernel.py        (needs torch, triton, and pytest)
"""
import contextlib
import functools
import os
import sys

os.environ['TRITON_INTERPRET'] = '1'
import torch
import triton.language as tl

import mbirtorch
import mbirtorch.triton_cone as triton_cone
from check_on_cpu import check_rounding

sys.path.insert(0, os.path.join(os.path.dirname(mbirtorch.__file__), os.pardir, 'tests'))
import test_cone_thick_slices
import test_triton_cone

TESTS = ((test_triton_cone, 'test_cone_back_kernel_parity'),
         (test_triton_cone, 'test_cone_back_kernel_adjointness'),
         (test_triton_cone, 'test_cone_back_kernel_pixel_padding'),
         (test_triton_cone, 'test_cone_back_kernel_outside_detector_rows'),
         (test_triton_cone, 'test_cone_forward_kernel_parity'),
         (test_triton_cone, 'test_cone_forward_kernel_pixel_padding'),
         (test_triton_cone, 'test_cone_forward_kernel_slice_range'),
         (test_triton_cone, 'test_cone_kernel_pads_the_width_argument_to_a_multiple_of_16'),
         (test_cone_thick_slices, 'test_thick_slice_back_kernel_parity'),
         (test_cone_thick_slices, 'test_thick_slice_forward_kernel_parity'))


def use_the_interpreter():
    """This function lets the kernels run in the interpreter, and it moves the models of the tests to the CPU."""
    # The interpreter replaces the functions of triton.language while a kernel runs.  mbirtorch looks these functions
    # up when it is imported, which is too early.  The new functions look them up at every call.
    for name, function in (('_tl_abs', 'abs'), ('_tl_floor', 'floor'), ('_tl_sqrt', 'sqrt'),
                           ('_tap_range', 'static_range')):
        setattr(triton_cone, name, lambda *args, function=function: getattr(tl, function)(*args))
    torch.cuda.device = lambda device: contextlib.nullcontext()
    for module in (test_triton_cone, test_cone_thick_slices):
        module._cone_model = functools.partial(module._cone_model, device='cpu')


def cases(test):
    """This function returns the parameter sets of a test, or one empty set for a test without parameters."""
    lists = [mark.args[1] for mark in getattr(test, 'pytestmark', []) if mark.name == 'parametrize']
    return [case if isinstance(case, tuple) else (case,) for case in lists[0]] if lists else [()]


if __name__ == '__main__':
    use_the_interpreter()
    for module, name in TESTS:
        for case in cases(getattr(module, name)):
            getattr(module, name)(*case)
            print(f'{name}{case}: pass', flush=True)
    check_rounding(True, {"mbirtorch's back kernel": triton_cone._cone_back_view_batch_triton})
    check_rounding(False, {"mbirtorch's forward kernel": triton_cone._cone_forward_view_batch_triton})
