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

**Results.**  No job has run yet.
