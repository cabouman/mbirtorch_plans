# Two checks of mbirtorch 0.2.1 for the plan revision of 2026-12-26

Scripts: `recompile_check.py` and `partition_repeats.py`.  Measured on 2026-12-26,
on a CPU with 4 threads, with torch 2.14.1 from PyPI.  The checks ran on three
versions of mbirtorch:

- `main` at ae82c8f, which is version 0.2.1 and equals `prerelease`;
- the branch `claude/project-thread-tj2wb3` at d37f4d6, which holds the
  recompilation fix of commit 8812e19;
- `greg_dev` at 235c82d.

The tables below are the output of the scripts.

## Question

The plan revision of 2026-12-26 rests on two checks.  The first check asks whether
the recompilation fix does what commit b0b1879 of `greg_dev` did.  That commit kept
the denoiser from compiling its update again for each new noise level.  The second
check asks whether `main` still puts one pixel twice in a subset of a small region,
as `alpha_clamp.md` found on `greg_dev`.

## Compilation for new noise levels

`recompile_check.py` follows the test that b0b1879 added.  It denoises one image of
32 by 32 by 8 voxels at the scales 1, \( 2^{10} \) and \( 2^{-10} \), for 5
iterations.  Each scale gives a new noise level and a new \( \sigma_x \).  The
script counts the compiled versions that the calls at the second and third scales
add.  It also divides each output by its scale and compares the result with the
output at scale 1.

The script runs three cases:

- **automatic**: `denoise` estimates \( \sigma_y \) and \( \sigma_x \).
- **pinned**: `denoise` gets `sigma_noise`, and \( \sigma_x \) is fixed, as the
  Plug-and-Play agent fixes it.
- **stack**: `denoise_stack` gets `sigma_noise` for a stack of two volumes.

| Version | Case | Compiled versions added | Largest relative difference |
|---|---|---|---:|
| `main` | automatic | 2, of `vcd_subset_denoiser` | 5.9e-8 |
| `main` | pinned | 2, of `vcd_subset_denoiser` | 2.0e-7 |
| `main` | stack | 2, of `vcd_subset_denoiser_batched` | 1.1e-7 |
| branch | each of the three | 0 | 0 |
| `greg_dev` | each of the three | 0 | 0 |

On `main`, each new noise level compiles the update again.  On the branch and on
`greg_dev`, nothing compiles again.  These results indicate that the recompilation
fix does what b0b1879 did, in `denoise` on one device and in `denoise_stack`.

`denoise` on several devices needs more than one device, so the check does not
cover it.  On several devices, the branch passes the two values as tensors on each
device, as b0b1879 does **[read from the code]**.

The relative differences on `main` are at the rounding level of float32.  On the
branch and on `greg_dev`, the outputs scale exactly.  The scales are powers of 2,
and the same compiled code runs at every scale, so the arithmetic scales without
rounding **[inferred]**.

## Repeated pixels in a subset

`partition_repeats.py` calls `vcd_utils.gen_pixel_partition` with 128 subsets for
2000 seeds.  It counts the seeds whose partition has a subset with a repeated
pixel.

| Region | Mask | `main` | `greg_dev` |
|---|---|---:|---:|
| 64 by 64 pixels | inscribed circle | 51 | 51 |
| 63 by 63 pixels | none | 18 | 18 |
| 200 by 200 pixels | inscribed circle | 0 | 0 |

The code of `main` still repeats a pixel in a subset of a small region.  The
region of 200 by 200 pixels with the mask has more than 16,000 pixels, and no seed
repeated a pixel there.

## Limits

- Each check used one small problem.
- The checks ran on a CPU only.
