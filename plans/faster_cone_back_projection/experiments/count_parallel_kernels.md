# Instruction counts of the parallel beam kernels

Status: run on 2026-12-25.  The script needs no GPU and takes less than a minute.

## Question

Can the changes to the cone beam kernels also shorten the parallel beam kernels?

They can.  For multi-axis parallel beam, the changed back kernel has 42% fewer instructions, and the changed forward
kernel has 62% fewer.  For ordinary parallel beam, the changed back kernel has 26% fewer instructions.  None of these
changed kernels has run on a GPU yet, so their times are not known.

## Method

`count_parallel_kernels.py` compiles mbirtorch's parallel beam kernels for the H100 and counts their instructions.
`predicted_times.md` describes how the instructions are counted.  The case is the largest size of the nightly, with one
of 128 VCD subsets and a batch of 52 views.  For multi-axis parallel beam, every view has an elevation of 25 degrees, as
in the nightly.

We ran the script for two versions of the kernels:

- **Today's kernels.**  They are the same in mbirtorch ae82c8f and on the branch `claude/project-thread-nmq2cq`.
- **Changed kernels.**  They are in a scratch copy of the branch.  The branch itself does not contain them.

The changed kernels differ from today's kernels in these points:

- **Multi-axis parallel beam, back.**  The kernel has the three changes of Section 5 of `plan.md`.
- **Multi-axis parallel beam, forward.**  The kernel has the four changes of Section 6 of `plan.md`.  It also reads
  fewer slices for each detector row, as described below.
- **Ordinary parallel beam, back.**  The kernel has the changes of Section 5, but for the detector channels instead of
  the detector rows.  The sinogram copy has channels of zeros before the first channel and after the last one.

mbirtorch's tests that compare these three kernels with its torch code also pass with the changed kernels.  We ran
these tests on the CPU, in Triton's interpreter.

## Results

The instructions of a back kernel are those for each voxel and view.  The instructions of a forward kernel are those for
each pixel, detector row, and view.

| Kernel | Today | Changed | Fewer instructions |
|---|---|---|---|
| Multi-axis parallel beam, back | 125.0 | 71.9 | 42% |
| Multi-axis parallel beam, forward | 140.0 | 53.5 | 62% |
| Ordinary parallel beam, back | 21.7 | 16.1 | 26% |

The changed forward kernel for multi-axis parallel beam also needs 37% fewer atomic additions.  Today, the kernel adds
to 3 channels for each pixel.  On average, 1.9 of them have a nonzero weight.

## Slices for each detector row

Today, the forward kernel for multi-axis parallel beam reads 5 slices for each detector row in the nightly's case.  At
most 3 of them have a nonzero weight.  If the voxels are cubes as wide as a detector pixel, this is true up to an
elevation of 53 degrees.

The function `_multiaxis_slice_tap_radius` chooses the number of slices.  It adds one slice on each side of the range
that it computes.  This margin protects against rounding errors in the position of the center slice.  However, the
margin is not needed.  A rounding error changes the center slice only if the row projects to the middle between two
slices.  The kernel then leaves out a slice whose weight is zero or as small as the rounding error.

Without this margin, the changed kernel has 53.5 instructions.  With it, the changed kernel has 83.3 instructions.

## The forward kernel for ordinary parallel beam

We did not change this kernel, because it already contains the most important ideas of Section 6.  It sorts the pixels
by channel and adds 16 pixels together before it uses an atomic addition.  One program computes 16 views.  In a test of
August 2026, the time for reading voxels from GPU memory limited this kernel (Section 1.30 of
`archive/torch_port/active/multigpu_findings.md`).  The changes of Section 6 would not reduce these reads.

The script does not count this kernel.  Each of its programs executes only one of two branches, so the size of the
compiled code does not give the number of executed instructions.

## How to run it

`<here>` is the path of this folder.

```bash
PYTHONPATH=<mbirtorch clone> python <here>/count_parallel_kernels.py
```
