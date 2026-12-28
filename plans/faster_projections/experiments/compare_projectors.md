# Comparison of the projections of two versions for random values

**Question.** Do the forward and back projections of `greg_dev` agree with those of mbirtorch 0.2.1 for random values
and for several settings of each geometry?

**Answer.** Yes.  In all settings, the largest difference is 1.9e-4 of the largest value.  This is the size of the
rounding errors: both versions differ from double precision by about as much.  The new Triton kernels differ from those
of 0.2.1 by at most 2.4e-5 on an H100, and their back projections are almost always identical.

## Method

The script `compare_projectors.py` projects random voxel values and a random sinogram with both versions.  It uses half
of the pixels, in random order.  It also runs the back projection with squared weights.  The view angles, the elevations,
and the translations are random.

Most settings change one part of the geometry, and the setting "all" changes everything at once.  The settings change:

- the detector offsets and the detector pixel sizes,
- the size and the shape of the voxels, and the slice offset,
- the number of detector rows (5 rows),
- the cone angle, the elevations, a curved detector, and a helical scan.

The versions were commit ae82c8f (0.2.1) and commit 6491004 (`greg_dev`, 2026-12-28).  A difference is the largest one in
an array, divided by the largest value of 0.2.1.

## Differences

Each entry is the largest difference in all settings of the geometry.  The size of the sinogram has the order views,
rows, channels.

| Compared code | Sinogram | Geometry | Forward | Back | Squared weights |
|---|---|---|---|---|---|
| Triton kernels, H100 | 32 x 400 x 160 | parallel | 7.5e-7 | 0 | 0 |
| | | cone | 2.3e-5 | 0 | 0 |
| | | multi-axis | 2.4e-5 | 4.8e-8 | 3.6e-8 |
| Triton kernels, H100 | 8 x 24 x 32 | parallel | 2.4e-7 | 7.7e-8 | 0 |
| | | cone | 1.8e-6 | 0 | 0 |
| | | multi-axis | 1.6e-6 | 0 | 0 |
| Triton kernels, MI210 | 32 x 400 x 160 | parallel | 6.2e-7 | 0 | 0 |
| | | cone, 7 of 12 settings | 2.8e-5 | 0 | 0 |
| | | multi-axis | 2.4e-5 | 0 | 0 |
| Triton kernels, MI210 | 8 x 24 x 32 | parallel | 2.4e-7 | 0 | 0 |
| | | cone | 2.3e-6 | 9.6e-8 | 6.9e-8 |
| | | multi-axis | 1.5e-6 | 0 | 0 |
| Torch functions, H100 | 32 x 400 x 160 | parallel | 6.2e-7 | 2.8e-7 | 1.3e-5 |
| | | cone | 1.3e-4 | 1.4e-4 | 1.9e-4 |
| | | multi-axis | 7.3e-5 | 5.9e-5 | 8.3e-5 |
| | | translation | 3.7e-7 | 6.8e-5 | 9.2e-5 |
| Torch functions, MI210 | 32 x 400 x 160 | parallel | 1.1e-5 | 7.2e-6 | 1.2e-5 |
| | | cone, 12 of 13 settings | 1.2e-4 | 7.3e-5 | 1.3e-4 |
| | | multi-axis | 6.5e-5 | 5.6e-5 | 8.3e-5 |
| | | translation | 1.9e-7 | 6.8e-5 | 9.2e-5 |
| Torch functions, CPU | 8 x 24 x 32 | parallel | 2.9e-7 | 1.6e-6 | 2.1e-6 |
| | | cone | 2.0e-6 | 5.1e-6 | 7.8e-6 |
| | | multi-axis | 3.3e-7 | 2.7e-7 | 4.1e-7 |
| | | translation | 1.5e-7 | 1.8e-7 | 2.8e-7 |
| Torch functions, MPS | 48 x 96 x 112 | parallel | 4.7e-6 | 2.9e-6 | 4.4e-6 |
| | | cone | 2.3e-5 | 3.1e-5 | 2.8e-5 |
| | | multi-axis | 1.1e-5 | 1.1e-5 | 1.6e-5 |
| | | translation | 2.4e-7 | 1.9e-5 | 2.3e-5 |
| Triton kernels of `greg_dev`, torch functions of 0.2.1, CPU | 8 x 24 x 32 | parallel | 2.4e-7 | 1.6e-6 | 2.1e-6 |
| | | cone | 3.1e-6 | 2.1e-6 | 3.9e-6 |
| | | multi-axis | 4.0e-6 | 2.0e-6 | 3.4e-6 |

- The runs on the GPUs and on the CPU used torch 2.14.1 and Triton 3.8.0.  The runs on MPS used an M3 Max and torch
  2.13.0.
- In the last three rows, the kernels ran in Triton's interpreter.  The interpreter cannot run the kernels of 0.2.1.
- In parallel beam on the GPUs, the first size ran with both forward kernels of `greg_dev`.
- The torch functions ran 40 settings on the GPUs.  The runs on the CPU and on MPS left out the setting "all but wide
  cone", so they had 39 settings.
- Translation CT has no kernels, so the kernels ran 30 settings.
- In cone beam, the kernels did not run the setting "all".  Its volume almost reaches the source, so the footprint of a
  pixel covers about 1000 detector pixels.  On a CPU core of the cloud computer, Triton compiled the back kernel of
  `greg_dev` in 4 minutes.  It did not finish the back kernel of 0.2.1 in 15 minutes.  The kernels ran the setting "all
  but wide cone" instead.  In the interpreter, this setting had 4 views.

## Differences from double precision

The differences are larger for larger scans, for example 1.3e-4 in cone beam with 400 detector rows.  To find out if this
is rounding, the script also computed the projections with double precision.  It used the torch functions of 0.2.1 without
compilation.  Both versions ran on a CPU with single precision, as usual.

Each entry is the largest difference from double precision in all settings, for a sinogram of 4 x 400 x 160.

| Geometry | Version | Forward | Back | Squared weights |
|---|---|---|---|---|
| parallel | 0.2.1 | 9.8e-6 | 1.3e-5 | 1.9e-5 |
| parallel | `greg_dev` | 9.8e-6 | 1.3e-5 | 1.9e-5 |
| cone | 0.2.1 | 8.8e-5 | 1.3e-4 | 2.0e-4 |
| cone | `greg_dev` | 7.1e-5 | 1.2e-4 | 1.7e-4 |
| multi-axis | 0.2.1 | 7.2e-5 | 7.2e-5 | 9.5e-5 |
| multi-axis | `greg_dev` | 6.3e-5 | 5.5e-5 | 7.6e-5 |
| translation | 0.2.1 | 9.2e-5 | 8.0e-5 | 1.1e-4 |
| translation | `greg_dev` | 9.2e-5 | 5.9e-5 | 8.5e-5 |

**The two versions have rounding errors of the same size.**  A difference between them of 1e-4 is therefore not an error
of one version.  A likely source is the position of a voxel on the detector.  With 400 rows, the rounding error of this
position is a few 1e-5 rows, and the weights of the footprint change by about as much.

The table leaves out one voxel of the setting "wide cone".  In its back projection, both versions have the same value,
which differs from double precision by 2.2e-3.  This voxel is one of 3.9 million.  It is outside the inscribed ellipse,
so mbirtorch does not reconstruct it by default.

## Runs that did not finish on the MI210

**Five cone beam settings have no result for the kernels with 32 x 400 x 160:** "default", "offsets", "pitches",
"aspects", and "large voxels".  The script stopped their processes after 4 minutes.

**The likely cause is the time to load PyTorch, and not a kernel.**  The Python environment is on a file system that all
nodes share.  A node must first read about 1 GB of libraries from there, and it then keeps them in its memory.  The five
settings were the first ones of the job, so their ten processes started at once and all read these files.  These
observations support this cause:

- On a login node, the first import of torch took 63 s, with 4 s of computation.  The second import took 2.7 s.
- In the first job on the same node, Triton compiled its first kernel 146 s after the start of the job.  Later in that
  job, processes compiled their first kernels after 7 s.
- The comparison took 268 s.  This is the time limit of 240 s plus 28 s for the other 14 processes.  Therefore, all ten
  first processes were probably stopped, those of `greg_dev` as well as those of 0.2.1.
- "slice offset", "curved detector", and "helical" use the same programs as "default", and they finished.  During this
  comparison, Triton wrote no new kernel into its cache, so the job had no kernel left to compile.

No experiment has confirmed this yet.  The job script now imports torch once before the first comparison.  With
`--time-limit`, the Python script also prints the function in which a stopped process waits.

In the torch functions, the setting "all" of cone beam has no result either.  The script stopped the process of 0.2.1
after 4 minutes.  On an H100, this setting finished.

## Adjoint errors

The adjoint error is the difference of the two inner products, divided by the norms of the forward projection and of the
sinogram.  In the runs on the CPU and on MPS, it is at most 4e-8 in both versions, with three exceptions in cone beam:
"large voxels" (up to 8e-6), "all" (up to 7e-5), and "wide cone" (up to 2.5e-4).  In these settings, both versions have
the same error.  On the H100 and the MI210 with 400 rows, the errors are 1.2e-5 for "large voxels" and 7.6e-4 for "wide
cone", again in both versions.

These errors come from pixels in the corners of the volume that are close to the source.  mbirtorch computes the largest
magnification from the half width of the volume, but the corners are farther from the center.  The footprint of a corner
pixel can therefore be larger than the range of detector rows that the projections use.  The forward projection and the
back projection then leave out different weights.

We repeated these settings with only the pixels inside the inscribed ellipse of the volume.  The error is then at most
2e-8.  mbirtorch reconstructs only these pixels by default (`use_ror_mask=True`), so the default is not affected.

## Times on MPS

With the option `--times`, the script also times the projections.  The table gives the smallest of five times in ms on the
M3 Max for a sinogram of 48 x 96 x 112 and half of the pixels.  The percentage is relative to 0.2.1.

| Geometry | Setting | Forward, 0.2.1 | Forward, new | Back, 0.2.1 | Back, new |
|---|---|---|---|---|---|
| parallel | default | 2.8 | 1.8 (63%) | 3.1 | 3.4 (110%) |
| parallel | large voxels | 3.6 | 2.6 (73%) | 4.4 | 3.8 (87%) |
| cone | default | 9.8 | 4.5 (46%) | 33.7 | 13.6 (40%) |
| cone | aspects | 9.8 | 4.5 (46%) | 220.9 | 23.3 (11%) |
| cone | large voxels | 12.7 | 7.2 (57%) | 287.7 | 286.2 (99%) |
| cone | few rows | 1.6 | 1.8 (115%) | 2.0 | 2.9 (144%) |
| cone | all | 183.0 | 183.3 (100%) | 990.1 | 989.1 (100%) |
| multi-axis | default | 7.2 | 6.5 (91%) | 8.2 | 7.4 (91%) |
| multi-axis | few rows | 2.1 | 1.2 (58%) | 1.3 | 1.6 (121%) |
| translation | default | 5.4 | 5.3 (100%) | 4.8 | 2.7 (56%) |

**Torch cannot compile some cone beam projections on MPS.**  Metal allows 31 arrays in one kernel.  For a large
footprint, torch puts more arrays into one kernel, and the Metal compiler rejects it.  mbirtorch then runs the function
without compilation.  In the setting "aspects", the back projection takes 221 ms without compilation and 23 ms with it.
This concerns these cases:

- "aspects": the back projection of 0.2.1.  `greg_dev` compiles it.
- "large voxels": the back projection of both versions.
- "all": both projections of both versions.

## How to run

    python compare_projectors.py <checkout of 0.2.1> <checkout of the new version> --kernels-on-cpu --jobs 3
    python compare_projectors.py <checkout of 0.2.1> <checkout of the new version> --device mps --size 48 96 112 --times 5

The first command takes about 40 minutes on a computer with 4 cores.  Most of this time is the interpreter in cone beam.
The second command takes about 13 minutes on an M3 Max.

These commands compare each version with double precision.  Each of them takes 10 to 15 minutes on a computer with 4
cores:

    python compare_projectors.py <checkout of 0.2.1> <checkout of the new version> --double-precision --size 4 400 160 --jobs 3
    python compare_projectors.py <checkout of 0.2.1> <checkout of 0.2.1> --double-precision --size 4 400 160 --jobs 3

The job script `compare_projectors_on_gpu.sh` compares the kernels of both versions on one GPU.  Its first lines
describe how to submit it.  These jobs ran on 2026-12-28:

| Cluster | GPU | Job | Contents |
|---|---|---|---|
| gautschi | H100 | 21613757 | Kernels for parallel beam, and the torch functions |
| gautschi | H100 | 21616623 | Kernels for cone beam and multi-axis parallel beam |
| Negishi | MI210 | 48514565 | Kernels and torch functions for parallel beam |
| Negishi | MI210 | 48516500 | Kernels for cone beam and multi-axis parallel beam, and the other torch functions |
