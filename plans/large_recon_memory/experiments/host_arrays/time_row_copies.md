# Time to copy scattered cylinders between host memory and the GPUs

This is the first measurement of investigation A in `plan.md`.  If the reconstruction is in host memory, the CPU must collect
the cylinders of each subset before the GPUs can copy them.  The cylinders are scattered over the whole array, and all GPUs
share the CPU.

`time_row_copies.py` measures the rates with all GPUs at the same time.  Each GPU gets one range of slices, as in `recon`.

- **Row length.**  One row is one cylinder of the padded example, divided by the number of GPUs: 12 kB on one GPU and
  3 kB on each of four.
- **Number of rows.**  One copy has the 57,000 cylinders of one of 128 subsets.
- **Two methods.**  In the first method, the CPU collects the rows in pinned memory, and the GPU copies them.  In the second
  method, the pages of the whole host array are locked in memory, and the GPU reads the rows itself.

```
python time_row_copies.py --gpus 0 --gib 4     # a check without a GPU
python time_row_copies.py --gpus 4 --folder out
```

`run_on_cluster.sh copies` runs it with 1, 2, and 4 GPUs, as far as the job has them.

## Data of one iteration

Each iteration with 128 subsets copies seven values for each voxel inside the region of reconstruction:

- to the GPUs: the voxel, its four neighbors in the slice, and the Hessian;
- to the host: the change of the voxel.

| Example | Copied in one iteration |
| --- | --- |
| Padded, 3048 x 3048 x 3048 voxels | 623 GB |
| Not padded, 3048 x 3048 x 2032 voxels | 415 GB |

## Results

### Four A100 of 40 GB, 48 CPU cores (gilbreth, job 13877903, 2027-01-01, torch 2.14.1)

The host array had 32 GiB.  The rates are in GB/s for all GPUs together, and each is the median of seven copies.

| Measurement | 1 GPU | 2 GPUs | 4 GPUs |
| --- | --- | --- | --- |
| Bytes in one row | 12,192 | 6,096 | 3,048 |
| The CPU collects the rows, 1 thread for each GPU | 10.1 | 11.6 | 16.5 |
| The CPU collects the rows, all threads | 18.1 | 16.3 | 15.8 |
| The GPU copies pinned memory without gaps | 17.9 | 13.3 | 29.4 |
| The CPU collects the rows and the GPU copies them | 15.6 | 13.5 | 10.0 |
| The GPU reads the scattered rows itself | 15.7 | 34.8 | 66.6 |
| The GPU writes the scattered rows itself | 4.9 | 6.6 | 8.1 |
| The GPU copies to the host | 8.9 | 8.7 | 9.0 |
| The CPU adds rows to the host array | 21.5 | 22.4 | 21.5 |
| Seconds to lock the pages of 32 GiB | 1.0 | 1.8 | 3.6 |

- **The GPUs should read the host array themselves.**  Only this method becomes faster with more GPUs.  The pages of the array
  must be locked in memory first, which takes little time.
- **The CPU does not collect faster with more threads or more GPUs.**  The cause is probably the placement of the pinned
  buffers.  One thread allocates all of them, so they lie in one of the eight parts (NUMA nodes) of the memory, and all copies
  share the speed of that part.  The next table supports this.
- **The way back stays slow.**  The change of the voxels needs about 9 GB/s for the copy to the host and 21 GB/s for the
  addition.  It is only one seventh of the data.

**Second job** (13880807, 2027-01-02, the same kind of node).  The GPUs read one array that holds all slices, as in the
prototype.  The pinned buffers are also tested with pages that several threads write first, so that they are spread over the
memory.

| Measurement | 1 GPU | 4 GPUs |
| --- | --- | --- |
| The CPU collects the rows and the GPU copies them | 12.8 | 8.6 |
| The same with spread buffers of 64 MiB | 14.6 | 22.8 |
| The same with spread buffers of 4 MiB | 12.9 | 28.5 |
| The GPU reads the scattered rows itself | 16.4 | 46.9 |
| The GPU copies to ordinary host memory | 13.2 | 14.2 |
| The same with spread buffers of 64 MiB | 14.9 | 26.1 |

- **Spread buffers make the CPU method about three times as fast on four GPUs.**
- **The rates vary between jobs.**  The GPUs read 66.6 GB/s in the first job and 46.9 GB/s in the second.

### One H100 of 80 GB, 14 CPU cores (gautschi, job 21868268, 2027-01-01, torch 2.16.0)

The host array had 32 GiB, with rows of 12,192 bytes.

| Measurement | GB/s |
| --- | --- |
| The CPU collects the rows, 1, 4, and 14 threads | 9.1, 32.4, 60.1 |
| The CPU collects the rows and the GPU copies them | 43.1 |
| The same with pinned buffers that are spread over the memory, 64 MiB and 4 MiB | 43.0, 7.5 |
| The GPU reads the scattered rows itself | 49.3 |
| The GPU writes the scattered rows itself | 49.7 |
| The GPU copies to the host | 36.7 |
| The CPU adds rows to the host array | 54.9 |

- **On this computer, both methods are fast.**  The CPU collects the rows almost as fast as the GPU can copy them.
- **The GPU also writes scattered rows fast,** unlike the A100 (4.9 GB/s).
- **Small buffers are slow.**  Buffers of 4 MiB reach only one sixth of the rate of 64 MiB.

### Estimate for the large example

**Estimate for one iteration of the unpadded example on four A100.**  The copies take 45 s if the CPU collects the rows, and
15 s if the GPUs read them.  The projections take about two minutes, if their speed for each voxel and view is that of the
fuel nozzle.  Most copies can run at the same time as the projections.
