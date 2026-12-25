# Predicted times of the back kernels

This page describes `count_instructions.py` and `memory_traffic.py`.  Neither script needs a GPU, and each takes less
than 20 s.  The kernels and their names are described in `time_back_kernels.md`.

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

## Limits

- The rate of one cache line per clock is the least certain number.  If the H100 can read several lines per clock, the
  third column is too high.
- The time limits do not include waiting time, for example the time until a value arrives from the L2 cache.

## Sources

1. https://arxiv.org/html/2501.12084v2, Table 5.
2. https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth
