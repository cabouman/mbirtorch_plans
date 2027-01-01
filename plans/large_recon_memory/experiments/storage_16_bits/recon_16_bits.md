# `recon` with its large arrays stored in 16 bits

`recon_16_bits.py` is the prototype of investigation B in `plan.md`.  It replaces methods of a model, so `model.recon` runs
with the same arguments and the same random numbers as before.  All computations still use float32.  The prototype uses one
GPU.

- **Stored on the GPU in 16 bits:** the error sinogram, the weights, the projection of the direction, the reconstruction, and
  the Hessian diagonal.
- **On the GPU in float32 for a short time:** one block of views of a sinogram, or the voxel cylinders of a chunk of pixels.
- **On the GPU in float32 during one subset:** two arrays with the cylinders of the subset.

| File | Purpose |
| --- | --- |
| `stored_arrays.py` | the formats, and a class that stores an array and returns parts of it in float32 |
| `recon_16_bits.py` | the prototype |
| `check_recon_16_bits.py` | compares the prototype with `recon` and with the rounding test of `rounding.md` |
| `run_recon_16_bits.py` | runs `recon` and the prototype in turn on a test scan, and records the five measurements |
| `run_on_cluster.sh` | the cluster jobs |

```
python check_recon_16_bits.py --kernel-order
python run_recon_16_bits.py half --methods int16 --iterations 6 --results out
```

## Variants

| Name | Arrays |
| --- | --- |
| `recon` | today's reconstruction |
| `int16` | All five arrays hold 16-bit integers.  Every 32 neighboring values share one scale. |
| `int16_log8_coarse` | The same, but the weights hold an 8-bit logarithm, and the Hessian is computed at every second voxel along each axis. |
| `float32` | The loop of the prototype with all arrays in float32.  Its time shows the cost of the loop without the conversions. |

## How the loop avoids large temporary arrays

`recon` needs a full sinogram for the product of the weights and the error sinogram.  It needs another one for the projection
of the direction.  The prototype computes the product for one block of views at a time, just before it back projects this
block.  It projects the direction to one block of views at a time, and stores each block in 16 bits.

`recon` also holds five arrays with the cylinders of one subset.  The prototype holds two, because it adds the sums of the
line search while it computes the prior.  These arrays are large only in the iteration with 4 subsets.

The steps before the iterations use the same blocks.  FDK keeps the filtered sinogram in float32, because no other large
sinogram is on the GPU at that time.

**Not supported:** several GPUs, `positivity_flag`, `prox_map`, a reconstruction without weights, and a restart.

## Check on a CPU (2027-01-01, a scan of 48 x 48 x 48, 5 iterations, mbirtorch 2cce2e0)

The table gives RMS differences of two images with the same random seed, divided by the RMS of the second image.  The
sinograms have the order of the GPU kernels.

| Variant | From today's `recon` | From the rounding test | Rounding test from today's `recon` |
| --- | --- | --- | --- |
| `float32` | 0.0000006 | 0.0000006 | 0 |
| `int16` | 0.000083 | 0.000087 | 0.000082 |
| `int16_log8_coarse` | 0.0088 | 0.00024 | 0.0088 |

With float32 storage, the prototype therefore computes the same updates as `recon`.  With 16-bit storage, its difference
from `recon` is as small as that of the rounding test.  The larger difference of the last variant comes from the coarser
Hessian, and it shrinks with more iterations (see `rounding.md`).

## Results on a GPU

The job has not run yet.
