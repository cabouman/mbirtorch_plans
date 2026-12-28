# Time of a new scan on an H100, with and without the change of the parameter values

**Question.**  How long does the next scan take when its data, detector offset, and source-to-detector distance are
new?  The two versions are mbirtorch 0.2.1 (main, ae82c8f) and the branch `claude/project-thread-tj2wb3`.

**Method.**  `time_new_scans.py` runs six scans in one process.  Scans 1 to 3 differ in the data, the detector offset,
and the distance.  Scans 4 to 6 repeat scan 3, so nothing compiles.  They show the speed of the compiled code.  Each
version runs in two processes.  The first process starts with empty compile caches, and the second one uses the caches
of the first.  The data are synthetic.

**How to run it.**  `run_on_gautschi.sh` is the job script.  Its folder `ROOT` holds a clone of this repository and two
checkouts of mbirtorch, named `main` and `branch`.

    sbatch run_on_gautschi.sh cone translation denoise cone_large
    sbatch --gpus-per-node=2 --cpus-per-task=28 run_on_gautschi.sh tests

The cases `cone`, `denoise`, and `cone_large` used branch commit
11fe097.  The case `translation` used the later commit d37f4d6.

## Results on one H100 (2026-12-26, torch 2.14.1)

**A new scan no longer causes a compilation.**  The table gives the times of `recon` or `denoise` in seconds.  "Next
scan" is the second scan of the first process.  "Repeated scan" is the mean of six scans that compiled nothing.

| Case | Volume | Iterations | First scan, 0.2.1 | First scan, branch | Next scan, 0.2.1 | Next scan, branch | Repeated scan, 0.2.1 | Repeated scan, branch |
|---|---|---|---|---|---|---|---|---|
| cone | 512 x 512 x 512 | 10 | 55.4 | 46.9 (85%) | 31.3 | 14.2 (46%) | 14.07 | 14.21 (101%) |
| cone_large | 992 x 992 x 1008 | 3 | 90.5 | 84.4 (93%) | 66.8 | 45.9 (69%) | 45.85 | 45.86 (100%) |
| translation | 16 x 768 x 768 | 10 | 65.2 | 50.2 (77%) | 25.8 | 1.89 (7%) | 1.99 | 1.87 (94%) |
| denoise | 512 x 512 x 512 | 10 | 14.7 | 15.2 (104%) | 10.6 | 0.95 (9%) | 0.92 | 0.92 (99%) |

**The GPU memory does not rise.**  The largest amount of allocated memory is the same for both versions in the cone
beam cases (3.1 and 21.4 GiB) and in the denoiser (1.6 GiB).  In translation CT it falls from 4.1 to 2.0 GiB in the first
scan, and from 2.7 to 2.0 GiB in the later scans.

**The second process shows a smaller difference.**  Its next scan takes 17.8 s and 14.2 s (cone), 49.9 s and 45.9 s
(cone_large), 6.8 s and 1.9 s (translation), and 1.8 s and 0.9 s (denoise), for 0.2.1 and the branch.  This comparison
favors 0.2.1.  The second process repeats the scans of the first, so 0.2.1 finds compiled code for the same values on the
disk.  Data with new values would not have this advantage.

**The volumes agree.**  The relative difference of the first volume from that of 0.2.1 is 8e-7 (cone), 5e-7 (cone_large),
1e-5 (translation), and 2e-8 (denoise).  Two runs of 0.2.1 differ by 8e-7, 5e-7, 3e-7, and 0.

**The first version of the branch slowed translation CT.**  With commit 11fe097, a repeated scan took 2.22 s, which was
11% more than 0.2.1.  The projectors copied nine numbers to the GPU for each projection, about 18000 numbers in one
reconstruction.  Commit d37f4d6 keeps these tensors between projections, and the additional time disappeared.

**Tests.**  The full test suite passed on two H100s with commit 11fe097 (job 21443817) and with commit d37f4d6 (job
21445024): 289 tests passed and none was skipped.

**Limits.**  Each case ran on one node, and each version ran in two processes.  The data are synthetic.  All timing used one
GPU.  Jobs: 21444040 (cone, denoise, cone_large, and translation with 11fe097) and 21445023 (translation with d37f4d6).

**Correction of 2026-12-28.**  The script sets the same random seed before each scan, so each scan uses the same random
partitions of the pixels.  A review found that a new partition could still cause a compilation, because the length of the
lists of neighboring pixels depended on it.  On a CPU, three of five denoiser calls without a seed compiled again.  With
mbirtorch commit 58efc44, the length is the same for every partition, and later calls no longer compile.  The table above
comes from the code before this correction.
