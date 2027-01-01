# Time to copy scattered cylinders between host memory and the GPUs

This is the first measurement of investigation A in `plan.md`.  If the reconstruction is in host memory, the CPU must collect
the cylinders of each subset before the GPUs can copy them.  The cylinders are scattered over the whole array, and all GPUs
share the CPU.

`time_row_copies.py` measures the rates with all GPUs at the same time.  Each GPU gets one range of slices, as in `recon`.

- **Row length.**  One row is one cylinder of the padded example, divided by the number of GPUs: 12 kB on one GPU and
  3 kB on each of four.
- **Number of rows.**  One copy has the 57,000 cylinders of one of 128 subsets.
- **Two methods.**  In the first method, the CPU collects the rows in pinned memory, and the GPU copies them.  In the second
  method, the whole host array is pinned, and the GPU reads the rows itself.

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

No cluster job has run yet.  On the 4 CPU cores of a cloud container, the collection of 12 kB rows ran at 5 GB/s with one
thread and at 18 GB/s with four.
