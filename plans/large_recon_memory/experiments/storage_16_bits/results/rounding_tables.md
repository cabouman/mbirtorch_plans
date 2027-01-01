# Tables of the rounding test

`summarize.py` printed these tables on 2027-01-01.  `rounding.md` explains the cases and the columns.

## 64 views of 64 x 64 pixels, no metal

| Case | Seeds | Change of error, 5 | Change of error, 15 | Change of error, 40 | Difference, 5 | Difference, 15 | Difference, 40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32: error, and difference between seeds | 3 | 0.09209 to 0.09260 | 0.02315 to 0.02335 | 0.00072 to 0.00077 | 0.03574 | 0.00680 | 0.00023 |
| hessian=float16 | 1 | -0.00000 | -0.00000 | -0.00000 | 0.00002 | 0.00001 | 0.00000 |
| recon=float16 | 1 | -0.00000 | +0.00000 | +0.00041 | 0.00037 | 0.00052 | 0.00082 |
| error=float16 | 1 | -0.00000 | -0.00000 | +0.00008 | 0.00012 | 0.00021 | 0.00032 |
| hessian=int16 | 1 | -0.00000 | -0.00000 | -0.00000 | 0.00000 | 0.00000 | 0.00000 |
| recon=int16 | 1 | +0.00000 | +0.00000 | +0.00001 | 0.00005 | 0.00007 | 0.00011 |
| error=int16 | 1 | -0.00000 | -0.00000 | +0.00000 | 0.00004 | 0.00006 | 0.00009 |
| hessian=int8 | 1 | +0.00001 | +0.00001 | +0.00000 | 0.00036 | 0.00010 | 0.00000 |
| recon=modes_float16 | 1 | -0.00000 | +0.00000 | +0.00024 | 0.00020 | 0.00032 | 0.00059 |
| error=modes_float16 | 1 | +0.00000 | +0.00001 | +0.00013 | 0.00013 | 0.00026 | 0.00039 |
| hessian=coarse2 | 3 | +0.00117 | +0.00058 | +0.00005 | 0.00381 | 0.00145 | 0.00009 |
| recon=int16_random | 1 | +0.00000 | +0.00000 | +0.00002 | 0.00007 | 0.00010 | 0.00015 |
| error=int16_random | 1 | +0.00000 | +0.00000 | +0.00001 | 0.00006 | 0.00008 | 0.00012 |
| hessian=coarse4 | 1 | +0.00415 | +0.00180 | +0.00014 | 0.00853 | 0.00269 | 0.00020 |
| recon=modes_int16 | 1 | +0.00000 | +0.00000 | +0.00001 | 0.00004 | 0.00006 | 0.00009 |
| projected_update=float16 | 1 | +0.00000 | +0.00000 | +0.00000 | 0.00002 | 0.00002 | 0.00002 |
| weights=float16 | 1 | +0.00000 | +0.00000 | +0.00000 | 0.00001 | 0.00001 | 0.00001 |
| hessian=coarse8 | 1 | +0.01143 | +0.00533 | +0.00038 | 0.01876 | 0.00638 | 0.00046 |
| weights=int16 | 1 | +0.00000 | +0.00000 | +0.00000 | 0.00000 | 0.00000 | 0.00000 |
| projected_update=int16 | 1 | +0.00000 | +0.00000 | +0.00000 | 0.00001 | 0.00001 | 0.00001 |
| weights=int8 | 1 | -0.00000 | +0.00000 | +0.00003 | 0.00032 | 0.00024 | 0.00022 |
| weights=log8 | 1 | -0.00001 | +0.00000 | +0.00004 | 0.00038 | 0.00028 | 0.00026 |
| hessian=log8 | 1 | -0.00001 | -0.00001 | -0.00000 | 0.00078 | 0.00023 | 0.00001 |
| all five arrays in int16 | 1 | -0.00000 | -0.00000 | +0.00001 | 0.00007 | 0.00009 | 0.00014 |
| all five arrays in float16 | 1 | -0.00000 | -0.00000 | +0.00047 | 0.00039 | 0.00056 | 0.00088 |
| recon=int16,error=int16,weights=log8,hessian=coarse2,projected_update=int16 | 1 | +0.00115 | +0.00056 | +0.00009 | 0.00382 | 0.00147 | 0.00030 |
| all five arrays in int16_short | 3 | +0.00000 | +0.00000 | +0.00001 | 0.00006 | 0.00008 | 0.00011 |
| recon=int16_short | 1 | +0.00000 | -0.00000 | +0.00001 | 0.00005 | 0.00007 | 0.00010 |
| error=int16_short | 1 | +0.00000 | +0.00000 | +0.00000 | 0.00002 | 0.00003 | 0.00005 |
| recon=int16_short,error=int16_short,weights=log8,hessian=coarse2,projected_update=int16_short | 3 | +0.00117 | +0.00058 | +0.00009 | 0.00383 | 0.00148 | 0.00029 |

## 64 views of 64 x 64 pixels, two metal balls

| Case | Seeds | Change of error, 5 | Change of error, 15 | Change of error, 40 | Difference, 5 | Difference, 15 | Difference, 40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32: error, and difference between seeds | 3 | 0.10845 to 0.10869 | 0.03139 to 0.03187 | 0.00135 to 0.00147 | 0.04021 | 0.00926 | 0.00049 |
| all five arrays in int16 | 1 | +0.00000 | -0.00000 | +0.00035 | 0.00020 | 0.00042 | 0.00097 |
| all five arrays in float16 | 1 | -0.00000 | -0.00000 | +0.00034 | 0.00041 | 0.00057 | 0.00091 |
| recon=int16,error=int16,weights=log8,hessian=coarse2,projected_update=int16 | 1 | +0.00170 | +0.00261 | +0.00094 | 0.00649 | 0.00574 | 0.00149 |
| recon=float16 | 1 | -0.00000 | +0.00000 | +0.00030 | 0.00039 | 0.00052 | 0.00084 |
| recon=int16 | 1 | -0.00000 | +0.00000 | +0.00002 | 0.00010 | 0.00014 | 0.00024 |
| recon=modes_float16 | 1 | -0.00001 | -0.00000 | +0.00017 | 0.00022 | 0.00034 | 0.00062 |
| error=float16 | 1 | +0.00000 | +0.00001 | +0.00006 | 0.00013 | 0.00022 | 0.00034 |
| error=int16 | 1 | +0.00000 | -0.00000 | +0.00034 | 0.00018 | 0.00040 | 0.00095 |
| weights=int16 | 1 | -0.00000 | -0.00000 | +0.00000 | 0.00000 | 0.00001 | 0.00000 |
| weights=int8 | 1 | +0.00002 | +0.00005 | +0.00035 | 0.00109 | 0.00139 | 0.00108 |
| weights=log8 | 1 | -0.00001 | +0.00000 | +0.00002 | 0.00041 | 0.00029 | 0.00027 |
| hessian=int16 | 1 | +0.00000 | -0.00000 | -0.00000 | 0.00000 | 0.00000 | 0.00000 |
| hessian=coarse2 | 1 | +0.00170 | +0.00261 | +0.00069 | 0.00648 | 0.00571 | 0.00115 |
| all five arrays in int16_short | 3 | -0.00000 | -0.00000 | +0.00002 | 0.00010 | 0.00015 | 0.00025 |
| recon=int16_short | 1 | -0.00000 | +0.00000 | +0.00002 | 0.00009 | 0.00013 | 0.00022 |
| error=int16_short | 1 | +0.00000 | +0.00000 | +0.00000 | 0.00003 | 0.00006 | 0.00011 |
| recon=int16_short,error=int16_short,weights=log8,hessian=coarse2,projected_update=int16_short | 3 | +0.00176 | +0.00264 | +0.00075 | 0.00642 | 0.00567 | 0.00125 |

## Small scan of the plan: 128 views of 128 x 128 pixels

The reference of this scan is a run of 15 iterations with another seed, so the columns for the error are not meaningful.

| Case | Seeds | Change of error, 5 | Change of error, 15 | Difference, 5 | Difference, 15 |
| --- | --- | --- | --- | --- | --- |
| float32: error, and difference between seeds | 2 | 0.04180 to 0.04188 | 0.00095 to 0.00099 | 0.01643 | 0.00097 |
| recon=float16 | 1 | +0.00000 | +0.00008 | 0.00032 | 0.00041 |
| all five arrays in float16 | 1 | +0.00000 | +0.00010 | 0.00033 | 0.00046 |
| all five arrays in int16_short | 1 | -0.00000 | +0.00000 | 0.00004 | 0.00006 |
| recon=modes_float16 | 1 | -0.00000 | +0.00004 | 0.00019 | 0.00027 |
| hessian=coarse2 | 1 | +0.00024 | +0.00002 | 0.00119 | 0.00016 |
| recon=int16_short,error=int16_short,weights=log8,hessian=coarse2,projected_update=int16_short | 1 | +0.00027 | +0.00005 | 0.00124 | 0.00030 |

## Small scan of the plan on an A100, 40 iterations (gilbreth, job 13883273, 2027-01-01)

These runs have the converged reference of `../run_baseline.md`.

| Case | Seeds | Change of error, 5 | Change of error, 15 | Change of error, 40 | Difference, 5 | Difference, 15 | Difference, 40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32: error, and difference between seeds | 3 | 0.04356 to 0.04378 | 0.00292 to 0.00301 | 0.00016 to 0.00016 | 0.01632 | 0.00096 | 0.00001 |
| all five arrays in int16_short | 3 | +0.00000 | +0.00000 | +0.00003 | 0.00004 | 0.00006 | 0.00009 |
| all five arrays in float16 | 3 | +0.00000 | +0.00003 | +0.00051 | 0.00033 | 0.00046 | 0.00062 |
| recon=int16_short,error=int16_short,weights=log8,hessian=coarse2,projected_update=int16_short | 3 | +0.00026 | +0.00003 | +0.00015 | 0.00122 | 0.00030 | 0.00026 |
| hessian=coarse2 | 3 | +0.00024 | +0.00002 | -0.00000 | 0.00118 | 0.00016 | 0.00000 |
| hessian=coarse4 | 3 | +0.00088 | +0.00012 | -0.00000 | 0.00185 | 0.00027 | 0.00001 |
| weights=log8 | 3 | +0.00002 | +0.00001 | +0.00014 | 0.00029 | 0.00025 | 0.00025 |
| recon=float16 | 3 | +0.00000 | +0.00003 | +0.00046 | 0.00032 | 0.00041 | 0.00056 |
| recon=modes_float16 | 3 | +0.00000 | +0.00001 | +0.00031 | 0.00019 | 0.00027 | 0.00042 |
| error=float16 | 3 | +0.00000 | +0.00000 | +0.00017 | 0.00010 | 0.00020 | 0.00029 |
| error=modes_float16 | 3 | +0.00000 | +0.00001 | +0.00018 | 0.00011 | 0.00022 | 0.00030 |

## Fuel nozzle on an A100, 15 iterations (the same job)

The drift is the difference between the stored error sinogram and the sinogram minus the projection of the final image,
divided by the RMS of the latter.

| Case | Seeds | Change of error, 6 | Change of error, 15 | Difference, 6 | Difference, 15 | Drift |
| --- | --- | --- | --- | --- | --- | --- |
| float32: error, and difference between seeds | 2 | 0.02209 to 0.02210 | 0.02814 to 0.02814 | 0.00823 | 0.00068 | 0.00001 |
| all five arrays in int16_short | 1 | +0.00000 | +0.00000 | 0.00003 | 0.00026 | 0.0012 |
| all five arrays in float16 | 1 | -0.00002 | +0.00210 | 0.00106 | 0.01098 | 0.027 |
| recon=int16_short,error=int16_short,weights=log8,hessian=coarse2,projected_update=int16_short | 1 | +0.00002 | +0.00002 | 0.00088 | 0.00101 | 0.0012 |
| hessian=coarse2 | 1 | +0.00000 | -0.00000 | 0.00003 | 0.00001 | 0.00001 |
| hessian=coarse4 | 1 | -0.00000 | -0.00124 | 0.00221 | 0.00304 | 0.00001 |
| weights=log8 | 1 | +0.00002 | +0.00002 | 0.00088 | 0.00098 | 0.00001 |
| recon=float16 | 1 | +0.00000 | +0.00000 | 0.00023 | 0.00026 | 0.0004 |
| recon=modes_float16 | 1 | +0.00000 | +0.00000 | 0.00005 | 0.00006 | 0.0002 |
| error=float16 | 1 | -0.00002 | +0.00210 | 0.00103 | 0.01098 | 0.027 |
| error=modes_float16 | 1 | -0.00000 | +0.00038 | 0.00032 | 0.00457 | 0.016 |
