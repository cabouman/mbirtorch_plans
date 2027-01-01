# `recon` with the reconstruction and the Hessian in host memory

`host_recon.py` is the prototype of investigation A in `plan.md`.  It replaces methods of a model, so `model.recon` runs
with the same arguments and the same random numbers as before.

- **On the GPUs:** the error sinogram, the weights, and one more sinogram for temporary results.
- **In host memory:** the reconstruction, the Hessian diagonal, and the direction of the present subset.
- **On the GPUs for a short time:** the cylinders of one batch of pixels.  A batch is as large as one of 128 subsets.

The steps before the iterations use the same batches.  FDK filters the sinogram one block of views at a time and keeps the
filtered sinogram on the GPUs.  It then back projects one batch of pixels at a time.

| File | Purpose |
| --- | --- |
| `host_rows.py` | copies scattered cylinders between host memory and a GPU |
| `host_recon.py` | the prototype |
| `check_host_recon.py` | compares the prototype with `recon` for the same random seed |
| `run_host_recon.py` | runs both in turn on a test scan, and records the five measurements |
| `run_on_cluster.sh` | the cluster jobs |

**Not supported:** `positivity_flag`, `prox_map`, and a restart from a saved error sinogram.

## Check on a CPU (2027-01-01, a scan of 32 x 32 x 32, 4 iterations, mbirtorch 2cce2e0)

The table gives the largest difference between two images, divided by the largest value of the image.

| Comparison | Difference |
| --- | --- |
| Prototype and `recon`, one device | 2e-7 |
| The same without weights | 2e-7 |
| The same with several batches for each subset | 5e-7 |
| Prototype on two devices and on one device | 4e-7 |
| `recon` on two devices and on one device | 7e-4 |

The prototype therefore computes the same updates as `recon`.  In the last row, the difference of `recon` comes from the
slices at the boundary between two devices.  `recon` copies these slices once in each iteration, while the prototype always
reads the present values.
