# Comparison of the projections of two versions for random values

**Question.** Do the forward and back projections of `greg_dev` agree with those of mbirtorch 0.2.1 for random values
and for several settings of each geometry?

**Answer.** Yes.  In 39 settings, the largest difference is 7.8e-6 of the largest value on a CPU and 3.1e-5 on a Mac's
GPU.  The forward and back projections of the new version are as close to adjoint as those of 0.2.1.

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

Each entry is the largest difference in all settings of the geometry.

| Compared code | Sinogram | Geometry | Forward | Back | Squared weights |
|---|---|---|---|---|---|
| Torch functions, CPU | 8 x 24 x 32 | parallel | 2.9e-7 | 1.6e-6 | 2.1e-6 |
| | | cone | 2.0e-6 | 5.1e-6 | 7.8e-6 |
| | | multi-axis | 3.3e-7 | 2.7e-7 | 4.1e-7 |
| | | translation | 1.5e-7 | 1.8e-7 | 2.8e-7 |
| Triton kernels of `greg_dev`, torch functions of 0.2.1, CPU | 8 x 24 x 32 | parallel | 2.4e-7 | 1.6e-6 | 2.1e-6 |
| | | cone | 3.1e-6 | 2.1e-6 | 3.9e-6 |
| | | multi-axis | 4.0e-6 | 2.0e-6 | 3.4e-6 |
| Torch functions, MPS | 48 x 96 x 112 | parallel | 4.7e-6 | 2.9e-6 | 4.4e-6 |
| | | cone | 2.3e-5 | 3.1e-5 | 2.8e-5 |
| | | multi-axis | 1.1e-5 | 1.1e-5 | 1.6e-5 |
| | | translation | 2.4e-7 | 1.9e-5 | 2.3e-5 |

The runs on the CPU used torch 2.14.1 and Triton 3.8.0.  The kernels ran in Triton's interpreter.  The interpreter cannot
run the kernels of 0.2.1, so the table compares the new kernels with the torch functions of 0.2.1.  The runs on MPS used
an M3 Max and torch 2.13.0.

In cone beam, the kernels did not run the setting "all", because it takes too long in the interpreter.  Its volume almost
reaches the source, so the footprint of a pixel covers about 1000 detector pixels.  The kernels ran the setting "all but
wide cone" instead, with 4 views.  The counts of settings on this page are 39 for the torch functions and 30 for the
kernels.

The differences on MPS are larger because the scans are larger.  On a detector with 112 channels, the rounding error of
the position of a pixel is about 1e-5 channels.  The weights of the footprint change by about as much.  With a sinogram of
8 x 24 x 32, the largest difference on MPS is 3.8e-6.

## Adjoint errors

The adjoint error is the difference of the two inner products, divided by the norms of the forward projection and of the
sinogram.  It is at most 4e-8 in both versions, with three exceptions in cone beam: "large voxels" (up to 8e-6), "all" (up
to 7e-5), and "wide cone" (up to 2.5e-4).  In these settings, both versions have the same error.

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
The second command takes about 13 minutes on an M3 Max.  On a CUDA or AMD GPU, `--device cuda` compares the kernels of both
versions directly.  Nobody has run this yet.
