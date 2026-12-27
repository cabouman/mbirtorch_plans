# Time of the projections on a Mac, with and without the change of the geometry values

**Question.**  In greg_dev, the compiled projections get the geometry values as tensors, so a new value does not
compile them again.  The CPU nightly of 2026-12-27 showed one cost of this change.  The parallel back projection took
33% to 55% longer than with mbirtorch 0.2.1.  The nightly uses only a pixel size of 1, and it does not run on the GPU of
the Mac (MPS).  Does the cost also exist at another pixel size, and on MPS?

**Answer.**  On a Mac, the cost exists only on the CPU.  There the parallel back projection takes 28% to 68% longer, and
this holds at both pixel sizes.  On MPS, greg_dev is as fast as 0.2.1 or faster in every test.  mbirtorch uses MPS by
default on a Mac.

**Method.**  `time_projections_on_mac.py` compares three variants:

- "0.2.1" is mbirtorch at commit ae82c8f.
- "Tensors" is greg_dev at commit 5826e4b.
- "Floats" is the same greg_dev, but its parallel back projection gets the geometry values as floats, as in 0.2.1.

Every run of a variant is a process of its own, and the processes run one after another.  Each round runs the variants in
another order.  The projections have three rounds, and the other tests have two.  The tables show the smallest time of all
rounds.  The data are synthetic.

Each test starts without compiled code.  This rule is necessary, because torch compiles a float as a constant only until it
sees a second value.  Without this rule, the first test of a process changes the code of the next one.

**How to run it.**  The script clones mbirtorch into a folder for temporary files.  The run took 9 minutes on the laptop.

    python time_projections_on_mac.py <empty folder>

## Results on an Apple M3 Max (2026-12-27, torch 2.13.0)

**Only the back projection on the CPU is slower with the tensors.**  The table gives the times of the parallel-beam
projections in ms, with the percent relative to 0.2.1.  The sizes are views x rows x channels.

| Device | Projection | Sinogram | Pixel size | 0.2.1 | Tensors | Floats |
|---|---|---|---|---|---|---|
| CPU | back | 128 x 112 x 96 | 1 | 44.7 | 62.1 (139%) | 45.7 (102%) |
| CPU | back | 128 x 112 x 96 | 0.8 | 49.1 | 62.9 (128%) | 49.2 (100%) |
| CPU | back | 200 x 208 x 160 | 1 | 361.8 | 572.8 (158%) | 361.2 (100%) |
| CPU | back | 200 x 208 x 160 | 0.8 | 398.5 | 667.6 (168%) | 396.9 (100%) |
| CPU | forward | 128 x 112 x 96 | 1 | 81.5 | 83.1 (102%) | 83.0 (102%) |
| MPS | back | 128 x 112 x 96 | 1 | 18.9 | 9.8 (52%) | 18.9 (100%) |
| MPS | back | 128 x 112 x 96 | 0.8 | 10.3 | 9.8 (95%) | 10.3 (100%) |
| MPS | back | 200 x 208 x 160 | 1 | 159.0 | 78.7 (50%) | 158.8 (100%) |
| MPS | back | 200 x 208 x 160 | 0.8 | 82.2 | 79.1 (96%) | 82.5 (100%) |
| MPS | forward | 128 x 112 x 96 | 1 | 8.8 | 6.8 (77%) | 6.8 (77%) |

**The tensors save the compilation of a new scan.**  The next table gives the time of a parallel-beam reconstruction in
ms.  Its sinogram has the size 128 x 112 x 96, its pixel size is 0.8, and it runs 3 iterations.  "Same scan" repeats one
scan.  "New scan" has a new detector offset and a new pixel size in each call.

| Device | Scan | 0.2.1 | Tensors | Floats |
|---|---|---|---|---|
| CPU | same scan | 1193 | 1297 (109%) | 1179 (99%) |
| CPU | new scan | 7373 | 1299 (18%) | 3802 (52%) |
| MPS | same scan | 275 | 252 (92%) | 252 (92%) |
| MPS | new scan | 4016 | 253 (6%) | 1675 (42%) |

The saved time is about 6 s on the CPU and 4 s on MPS.  A larger scan does not take longer to compile, but it takes longer
to project.  The saved time therefore matters less in a larger scan, and the slower back projection matters more.  The
nightly's parallel reconstruction test took 13% to 20% longer on this laptop's CPU.

**The other geometries gain on MPS.**  The table gives the times of the projections in ms.  The sinograms have the size
128 x 112 x 96, and 15 x 257 x 257 in translation CT.

| Geometry | Projection | 0.2.1 | Tensors |
|---|---|---|---|
| cone | forward | 39.7 | 15.1 (38%) |
| cone | back | 96.4 | 33.8 (35%) |
| multi-axis | forward | 43.2 | 28.2 (65%) |
| multi-axis | back | 46.8 | 28.9 (62%) |
| translation | forward | 35.9 | 36.1 (100%) |
| translation | back | 44.2 | 25.8 (58%) |

**The outputs agree.**  The largest difference from the output of 0.2.1 is 3e-5 of the largest value, in the translation back
projection on MPS.  In the parallel projections it is at most 1e-6.  Floats give exactly the back projection of 0.2.1.

## The result differs on a Linux computer

**On this Linux computer, the pixel size decides which variant is faster.**  The table gives the times of the parallel back
projection in ms.  They come from a cloud computer with an Intel Xeon processor and torch 2.14.1.  Each variant had one
thread on a core of its own, and the three variants ran at the same time.  They used the function `run_worker` of the same
script.

| Sinogram | Pixel size | 0.2.1 | Tensors | Floats |
|---|---|---|---|---|
| 128 x 112 x 96 | 1 | 753 | 818 (109%) | 757 (101%) |
| 128 x 112 x 96 | 0.8 | 1447 | 831 (57%) | 1452 (100%) |
| 200 x 208 x 160 | 1 | 6654 | 7520 (113%) | 6991 (105%) |
| 200 x 208 x 160 | 0.8 | 12291 | 7950 (65%) | 11700 (95%) |

**The compiled code probably explains the times on Linux.**  At a pixel size of 1, the code of 0.2.1 has no multiplications
by the pixel size, and it writes three arrays, the output included.  At 0.8 it writes six.  With tensors it writes four at
every pixel size.

**The cause on the Mac is not known.**  There 0.2.1 is only 10% slower at a pixel size of 0.8, so the number of written
arrays does not explain the times.  Nobody has looked at the compiled code on the Mac.

## Limits

This is one run on one laptop.  Other programs also used the processor, and the load average rose from 2 to 6 during the
run.  All variants met this load, because they ran in turn.  The two computers have different versions of torch, so their
difference is not only a difference of the processors.
