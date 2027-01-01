# Starting images and subset counts

These scripts do investigation C of `plan.md`.  They compare starting images for `recon`, and schedules with and without the
small subset counts.

- `coarse_recon.py` makes a starting image from reconstructions on coarser grids.
- `run_starts.py` runs `recon` with each starting image and schedule, and it records the measurements of `../measure.py`.
- `match_regularization.py` looks for the value of sigma_x that a coarse reconstruction needs.
- `run_on_cluster.sh` runs all steps for the fuel nozzle scan on one GPU.

```
python ../run_baseline.py small --make-reference 150 --folder out      # once: the converged reference
python run_starts.py small --folder out --variants fdk fdk_128 coarse2 coarse2_128
python match_regularization.py small --folder out
```

## How the coarse start works

A coarse grid has detector pixels and voxels that are 2 or 4 times as large.  It uses all views.  One iteration with a factor
of 2 needs 1/8 of the work of an iteration on the full grid, and a factor of 4 needs 1/64.

- **Data.**  Each coarse sinogram value is the weighted mean of a block of detector pixels.  The coarse weight is the mean
  weight of the block.
- **Regularization.**  The coarse grid uses sigma_y and sigma_x of the full grid.  An edge then has the same share of the cost
  function on both grids, because the number of sinogram values and the number of voxel pairs across an edge both drop to 1/4.
  A smooth gradient has a larger share on the coarse grid.  `match_regularization.py` tests whether sigma_x should change.
- **Interpolation.**  The coarse image is interpolated linearly to the full grid.

## Variants

Every variant runs 15 iterations on the full grid.

| Name | Start | Subsets |
| --- | --- | --- |
| `fdk` | FDK, which is today's `recon` | 4, 16, 64, then 128 |
| `fdk_128` | FDK | 128 only |
| `coarse2` | coarse, factor 2, 15 iterations | 4, 16, 64, then 128 |
| `coarse2_128` | coarse, factor 2, 15 iterations | 128 only |
| `coarse2_128_scaled` | as above, multiplied by the factor that fits the sinogram best | 128 only |
| `coarse2_128_nearest` | as above without the factor, and without linear interpolation | 128 only |
| `coarse4_128` | coarse, factor 4, 15 iterations | 128 only |
| `coarse42_128` | factor 4 with 15 iterations, then factor 2 with 5 iterations | 128 only |
| `coarse2_detail_128` | FDK plus a smooth correction from the coarse reconstruction, factor 2 | 128 only |
| `coarse42_detail_128` | FDK plus a smooth correction, factors 4 and 2 | 128 only |

The last two variants keep the fine detail of FDK, which a coarse reconstruction cannot contain.  They still need FDK on the
full grid.

**Smooth part of the error.**  The scripts also average the difference from the reference over blocks of 8 x 8 x 8 voxels.  The
RMS of these averages is the smooth part of the error.  It shows whether a start corrects slow changes over the volume or
fine detail.

## Checks on a CPU (2027-01-01, mbirtorch prerelease 2cce2e0)

- A volume that is constant on each coarse voxel has nearly the same projections on both grids.  The RMS difference was 0.7%
  for a factor of 2 and 1.3% for a factor of 4, with and without detector offsets.  For detector sizes that the factor does
  not divide, it was 0.8% and 1.6%.
- The total error equals the error of `measure.relative_error`.
- The recorded work of a coarse start includes every coarse grid.  On a scan of 48 x 48 x 48, a factor of 2 needed 2.4 units
  instead of 1/8 of 17, because voxels that fill up the subsets to equal size count more on a small grid.

## Results

The runs have not finished.
