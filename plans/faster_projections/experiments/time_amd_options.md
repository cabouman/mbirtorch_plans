# Test of two options of the cone beam kernel on another AMD GPU

Status: the script is ready.  Nobody has run it on an AMD GPU yet.

**Question.** The cone beam back kernel has two options that mbirtorch uses only on GPUs of the MI200 series.  Should
mbirtorch use them on every AMD GPU?

**Decision so far.** On 2026-12-28, Greg agreed to use them on every AMD GPU after a test on an MI300.  He prefers not
to tune mbirtorch to individual chips.

## The options

- **Center channel:** the kernel reads the center channel again instead of a channel with a footprint weight of zero.
- **3 waves:** the Triton option `waves_per_eu=3` gives each thread more registers.

On an MI210, the center channel saves 6% of the nightly's VCD test in cone beam, and the 3 waves save 7%.  Together they
save 15%.  These results are in `time_back_kernel_loads.md`.  Frontier's MI250X has the same architecture as the MI210,
so a test there cannot answer the question.  The MI300 has another architecture (gfx942).

## Method

The script `time_amd_options.py` uses the cone beam scan of the nightly (1024 x 1008 x 992).  It measures the four
combinations of the two options in the back projection of one VCD subset and in a reconstruction with three iterations.
The back projection uses voxels with the default size and with twice this size, because larger voxels need more
registers.

The script also compares two forms of the addition in the forward kernel.  Triton 3.8 compiles its atomic addition to a
loop on the MI200 series, so mbirtorch uses an assembly instruction there.  For an MI300, Triton already compiles the
atomic addition to this instruction.  The two forms should therefore take the same time on an MI300.

The script ran in Triton's interpreter on a CPU with a very small scan.  This run shows only that the script has no
error in Python.

## How to run it

The computer needs the versions of PyTorch and Triton for AMD GPUs, and mbirtorch from the branch `greg_dev`:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/rocm7.2
pip install git+https://github.com/cabouman/mbirtorch.git@greg_dev
export ROCPROFILER_REGISTER_ENABLED=0       # A profiler library of ROCm can crash programs that use PyTorch.
python time_amd_options.py
```

The run takes about 15 minutes on an MI210.  This time is an estimate from earlier runs.

The script creates its own data, so nobody needs to copy a scan to the computer.  The Python environment needs about 15
GB of disk space.

**The same computer can repeat five comparisons that did not finish on the MI210.**  They are described in
`compare_projectors.md`, in the section "Runs that did not finish on the MI210".  This command runs them, with checkouts
of mbirtorch 0.2.1 and `greg_dev`:

    python compare_projectors.py <0.2.1> <greg_dev> --device cuda --functions triton --geometry cone --size 32 400 160 \
        --jobs 10 --time-limit 240

## How to use the result

- If neither option makes the reconstruction on the MI300 more than 2% slower, mbirtorch can use both on every AMD GPU.
- If an option makes it slower, mbirtorch should use this option only on the MI200 series, or on no GPU.
