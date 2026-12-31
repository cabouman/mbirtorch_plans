# Parallel beam back projection on a CPU with few detector rows

**Question.** From how many detector rows is `embedding_bag` faster than the function that torch compiles?

**Answer.** `embedding_bag` is faster from 16 rows on this Linux computer.  mbirtorch therefore uses it only for
detectors with 16 rows or more (constant `PARALLEL_BACK_CPU_MIN_ROWS`, mbirtorch commit 747e62d).

**Setup.** `time_few_detector_rows.py` times both functions for a sinogram with 64 views.  The runs used `greg_dev` at
25ef79b, torch 2.14.1, and a cloud computer with 4 cores (2026-12-28).  Each entry is the time of `embedding_bag` relative
to the compiled function.

| Channels | Pixels | Threads | 1 row | 2 rows | 4 rows | 8 rows | 16 rows | 32 rows |
|---|---|---|---|---|---|---|---|---|
| 256 | all | 1 | 624% | 363% | 231% | 108% | 63% | 33% |
| 256 | 1 of 16 | 1 | 516% | 278% | 214% | 97% | 43% | 22% |
| 512 | all | 1 | 596% | 348% | 201% | 108% | 46% | 23% |
| 256 | all | 4 | 858% | 411% | 255% | 134% | 68% | 33% |
| 256 | 1 of 16 | 4 | 650% | 302% | 202% | 106% | 59% | 27% |
| 512 | all | 4 | 768% | 393% | 225% | 122% | 62% | 30% |

**The time of `embedding_bag` hardly depends on the number of rows.**  The function first computes a weight and a channel
for each pixel, view, and tap.  For few rows, this step probably takes most of the time.

**The compiled function is not always as fast as in 0.2.1.**  In `greg_dev` it gets the geometry values as tensors.  With 1
to 12 rows, it takes 87% to 172% of the time of 0.2.1 at a pixel size of 1, and 53% to 90% at 0.8.  These numbers come from
two runs with 128 views, and equal runs differ by up to 40%.

**Limit.**  Nobody has measured few rows on a Mac.
