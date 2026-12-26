# Compiled code of the changed kernels

Status: run on 2026-12-26 for each commit of the kernels on the branch `claude/faster-projections`.  The script needs
no GPU and takes less than a minute for one version.

## Question

How much shorter are the changed kernels for parallel beam?  And why did some shorter kernels not run faster?

The changed kernels have 12% to 62% fewer instructions than today's.  However, the number of instructions alone does
not determine the time of a kernel.  With some changes, the compiler lets a program wait for memory more often, and
these waits can cost more time than the change saves.

## Method

`count_parallel_kernels.py` compiles mbirtorch's kernels for the H100 and analyzes the machine code.  The case is the
largest size of the nightly, with one of 128 VCD subsets and a batch of 52 views.  For multi-axis parallel beam, every
view has an elevation of 25 degrees, as in the nightly.  We ran the script once for each version of mbirtorch.
`time_kernels.py` lists the commits of these versions.

**The script counts the instructions for each value.**  A value of a back kernel is a combination of a voxel and a view.
A value of a forward kernel is a combination of a pixel, a detector row, and a view.  `predicted_times.md` describes
how the instructions are counted.

**For the back kernels, the script also counts the waits for memory.**  A back kernel has a loop over the views.  In
each pass of this loop, a program starts several reads and then waits for the values.  The program can start several
reads one after another and wait only once.  However, if a later read waits for the result of an earlier step, the
program must wait again.  The machine code states for each instruction which results it waits for.  The script follows
the loop with two different durations of a read.  The difference between the two results gives the number of waits, one
after another.

NVIDIA does not document this part of the machine code.  The number of waits is therefore our interpretation.

## Instructions

The table shows the version with each change of `changes.md`.  The changes of a kernel add up from one line to the next.

| Kernel | Version | Instructions |
|---|---|---|
| Multi-axis parallel beam, back | today | 125.0 |
| | with back change 1 | 109.4 |
| | with back changes 1 and 2 | 78.6 |
| | with back changes 1 to 3 | 71.9 |
| Multi-axis parallel beam, forward | today | 140.0 |
| | with forward change 1 | 99.2 |
| | with forward changes 1 and 2 | 99.4 |
| | with forward changes 1 to 3 | 83.2 |
| | with forward changes 1 to 4 | 83.3 |
| | with forward changes 1 to 5 | 52.8 |
| Ordinary parallel beam, back | today | 21.7 |
| | with back change 4 | 19.0 |

The changed forward kernel for multi-axis parallel beam also needs 37% fewer atomic additions.  Today, the kernel adds
to 3 channels for each pixel.  On average, 1.9 of them have a nonzero weight.

The script does not count the forward kernel of ordinary parallel beam.  Each of its programs executes only one of two
branches, so the size of the compiled code does not give the number of executed instructions.

## Waits for memory

The table compares versions of the three back kernels.  The column "Waits" gives the waits for memory in one pass of
the loop over the views.  The times are those of the kernel alone, for the nightly case on one H100.
`time_parallel_beam.md` describes the tests.

| Kernel | Version | Instructions | Waits | All pixels at once | 128 VCD subsets |
|---|---|---|---|---|---|
| Ordinary parallel beam | today | 21.7 | 7 | 0.72 s | 1.14 s |
| | with back change 4 | 19.0 | 5 | 0.59 s | 0.76 s |
| | with back change 4 and 32-bit indices for the views | 17.5 | 10 | 0.72 s | 1.12 s |
| | with back change 4 and 32-bit indices inside a view | 16.3 | 5 | 0.58 s | 0.82 s |
| Multi-axis parallel beam | with back changes 1 to 3 | 71.9 | 6 | 2.57 s | 3.23 s |
| | with back changes 1 to 4 | 69.5 | 21 | 2.41 s | 3.28 s |
| Cone beam | with back changes 1 to 3 | 76.5 | 2 | 2.82 s | 3.11 s |
| | with back changes 1 to 4 | 75.1 | 13 | 2.87 s | 3.33 s |

**Four versions have fewer instructions, but they save little time, or they are slower.**  We therefore did not keep
them.  In three of these versions, a program waits for memory more often:

- **In the kernels of cone beam and multi-axis parallel beam, back change 4 gives each group of 3 reads its own
  condition.**  The compiler then starts fewer of the 9 reads at the same time.
- **In the kernel of ordinary parallel beam, 32-bit indices for the views change the choice of the compiler.**  A
  program then waits 10 times instead of 5 times.

The fourth version uses 32-bit indices only inside a view, in the kernel of ordinary parallel beam.  A program does not
wait more often.  The kernel is 3% faster for all pixels, but it is 8% slower for the 128 subsets.  We do not know the
reason.

The waits explain the times only in part.  A GPU runs other programs while one program waits, so the waits matter only
if all programs of a processor wait at the same time.

## Slices for each detector row

Today, the forward kernel for multi-axis parallel beam reads 5 slices for each detector row in the nightly's case.  At
most 3 of them have a nonzero weight.  If the voxels are cubes as wide as a detector pixel, this is true up to an
elevation of 53 degrees.

The function `_multiaxis_slice_tap_radius` chooses the number of slices.  Today, it adds one slice on each side of the
range that it computes.  This margin protects against rounding errors in the position of the center slice.  However, the
margin is not needed.  A rounding error changes the center slice only if the row projects to the middle between two
slices.  The kernel then leaves out a slice whose weight is zero or as small as the rounding error.  Forward change 5
removes this margin.

## The forward kernel for ordinary parallel beam

We did not change this kernel, because it already contains the most important ideas of the forward changes.  It sorts
the pixels by channel and adds 16 pixels together before it uses an atomic addition.  One program computes 16 views.  In
a test of August 2026, the time for reading voxels from GPU memory limited this kernel (Section 1.30 of
`archive/torch_port/active/multigpu_findings.md`).  The forward changes would not reduce these reads.

## How to run it

`<here>` is the path of this folder.

```bash
PYTHONPATH=<mbirtorch clone> python <here>/count_parallel_kernels.py
```
