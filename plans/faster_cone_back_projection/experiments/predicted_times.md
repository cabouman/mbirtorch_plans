# Predicted times of the back kernels

This page describes `count_instructions.py` and `memory_traffic.py`.  Neither script needs a GPU, and each takes less
than a minute.  The kernels and their names are described in `time_back_kernels.md`.  The two scripts also print tables
for the forward kernels, which `time_forward_kernels.md` shows.

## Question

What is the shortest time that each kernel could take for one back projection of the nightly case on an H100?

## Method

Each script gives lower limits on the time.  A kernel can do its arithmetic and its memory traffic at the same time, so
the largest limit applies.

- **Instructions.**  `count_instructions.py` compiles each kernel for the H100 with the compilers that the nightly
  uses.  It counts the instructions in the loop over views.  An H100 has 132 processors, called SMs.  Each SM starts
  at most 4 instructions per clock, and each instruction serves 32 threads.  The clock is 1.98 GHz.
- **L1 cache and shared memory.**  `memory_traffic.py` follows the reads and writes of the threads for 640 random
  blocks.  It assumes that each SM moves one 128-byte cache line per clock.  Shared memory uses the same path as the L1
  cache.  This rate is an assumption.  One published measurement is close to it: 126 bytes per clock for each SM of an
  H800 [1].
- **L2 cache.**  The same script counts the bytes that each block reads from the L2 cache, if the L1 cache keeps the
  data of one view.  The rate is 5.5 TB/s, which was measured on an H100 [2].

The scripts do not count the instructions outside the loop over views, and they do not count the geometry arrays or
the copy of the sinogram.

## Results

`count_instructions.py`:

| Kernel | Instructions per warp and view | Per voxel and view | Share that adds or multiplies | Time for all instructions |
|---|---|---|---|---|
| `today` | 1036 | 129.5 | 25% | 3.13 s |
| `short_formulas` | 546 | 68.2 | 37% | 1.65 s |
| `buffer` | 650 | 81.2 | 33% | 1.96 s |
| `shared_16x64` | 325 | 40.6 | 53% | 0.98 s |
| `shared_8x128` | 541 | 33.8 | 57% | 0.82 s |
| `shared_8x256` | 980 | 30.6 | 60% | 0.74 s |

`memory_traffic.py`:

| Kernel | Pixels | L1 cache and shared memory | Reads from the L2 cache |
|---|---|---|---|
| `today` | `all` | 4.19 s | 3.3 TB, 0.59 s |
| `today` | `vcd` | 5.07 s | 10.4 TB, 1.90 s |
| `buffer` | `all` | 2.78 s | 5.4 TB, 0.98 s |
| `buffer` | `vcd` | 2.79 s | 17.9 TB, 3.26 s |
| `shared_16x64` | `all` | 0.97 s | 3.8 TB, 0.69 s |
| `shared_16x64` | `vcd` | 1.26 s | 8.9 TB, 1.63 s |
| `shared_8x128` | `all` | 0.88 s | 3.4 TB, 0.61 s |
| `shared_8x128` | `vcd` | 1.16 s | 7.5 TB, 1.37 s |
| `shared_8x256` | `all` | 0.81 s | 3.3 TB, 0.59 s |
| `shared_8x256` | `vcd` | 1.11 s | 7.4 TB, 1.35 s |

The short-formula kernel is not in the second table, because it reads the same values as today's kernel.  The buffer
kernel also writes 6.5 TB to its buffer, and the L1 cache sends every write to the L2 cache.

## Counts for the changes to mbirtorch's kernels

Sections 5 and 6 of `plan.md` describe the changes to mbirtorch's own kernels.  The branch
`claude/project-thread-nmq2cq` of mbirtorch holds one commit for each change.  The other columns are the largest
footprints that a kernel handles.

The first table gives the instructions of the back kernel per voxel and view.  A footprint is in detector channels and
rows.  mbirtorch uses squared weights for the Hessian diagonal.

| Version of the back kernel | Commit | 3 x 3 | 3 x 3, squared weights | 5 x 5 | 7 x 7 |
|---|---|---|---|---|---|
| Today's kernel | ae82c8f | 129.5 | 133.1 | 216.2 | 349.1 |
| With change 1, zeros outside the detector rows | cac0b11 | 112.1 | 116.4 | 192.0 | 325.5 |
| With changes 1 and 2, one index for the 3 rows | 793f2d3 | 84.0 | 88.8 | 145.8 | 276.0 |
| With changes 1 to 3, 32-bit indices for the views | 1fc1051 | 76.5 | 80.1 | 139.8 | 254.0 |

The second table gives the instructions of the forward kernel per pixel, detector row, and view.  A footprint is in
detector channels and slices.

| Version of the forward kernel | Commit | 3 x 3 | 5 x 5 | 7 x 7 |
|---|---|---|---|---|
| Today's kernel | ae82c8f | 124.5 | 185.8 | 255.2 |
| With change 1, shorter formulas | 8ff9e4e | 89.8 | 127.8 | 166.8 |
| With changes 1 and 2, no additions of zeros | 22106f0 | 90.5 | 129.2 | 168.8 |
| With changes 1 to 3, all rows in one program | c4907fe | 65.9 | 97.2 | 131.9 |
| With changes 1 to 4, another order of the programs | 25ccb46 | 65.6 | 97.7 | 131.4 |
| With all changes, and a stop for programs without a view | 3a0cc02 | 65.9 | 98.0 | 131.8 |

These commands count the instructions of one commit.  `<here>` is the path of this folder.

```bash
git clone https://github.com/cabouman/mbirtorch.git && cd mbirtorch && git checkout 3a0cc02
PYTHONPATH=$PWD python <here>/count_instructions.py
```

## Comparison with the measured times

The predictions were made before the run of 2026-12-25 that `time_back_kernels.md` describes.  The table compares them
with the measured kernel times for the pixel set `all`.

| Kernel | Time for all instructions | L1 cache and shared memory | Measured kernel time | Share of the maximum instruction rate |
|---|---|---|---|---|
| `today` | 3.13 s | 4.19 s | 4.40 s | 71% |
| `short_formulas` | 1.65 s | 4.19 s | 2.76 s | 60% |
| `buffer` | 1.96 s | 2.78 s | 3.34 s | 59% |
| `shared_16x64` | 0.98 s | 0.97 s | 1.32 s | 74% |
| `shared_8x128` | 0.82 s | 0.88 s | 1.16 s | 71% |
| `shared_8x256` | 0.74 s | 0.81 s | 1.17 s | 63% |

**The instruction count predicts the time well.**  Every kernel ran at 59% to 74% of the maximum instruction rate.

**The assumption about the L1 cache was wrong.**  At one cache line per clock, the short-formula kernel would take at
least 4.19 s, but it took 2.76 s.  With the pixel set `vcd`, it would take at least 5.07 s, but it took 3.15 s.  The L1
cache of the H100 therefore reads at least 1.6 lines per clock.

## Limits

- The limits do not include waiting time, for example the time until a value arrives from the L2 cache.
- The instruction limit does not separate the kinds of instructions.  Each SM of an H100 has 64 integer units and 128
  float32 units [3], so it starts at most 2 integer instructions per clock.

## Sources

1. https://arxiv.org/html/2501.12084v2, Table 5.
2. https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth
3. https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
