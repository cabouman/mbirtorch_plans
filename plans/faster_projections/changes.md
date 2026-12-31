# Faster projections: the changes

This document describes the changes to mbirtorch on the branch `claude/faster-projections`.  Section 1 explains the
ideas, and Section 2 shows the code.  `plan_and_evidence.md` gives the measured times, the decisions, and the steps.

The branch starts from mbirtorch main ae82c8f.  It is merged into `greg_dev`, but not into `prerelease` or `main`.
"Today" means this version of main.  All commit numbers in this document refer to the branch.

## 1. Concepts

The branch contains three kinds of changes:

- **VCD stores its sinograms in the order that the kernels need.**  We call it the kernel order.  The projections in the
  VCD loop then need no copies.
- **The kernels do less work for the same result.**  They compute fewer memory indices.  Three of the six kernels also
  skip the detector channels to which a voxel does not project.
- **The kernels need less time to read and write the GPU memory.**  In two of the three back kernels, the threads that
  run together now read adjacent values.  The new forward kernel of ordinary parallel beam needs no atomic additions.
  On an AMD GPU, the other two forward kernels now add to the sinogram with one instruction instead of a loop.

**The kernel order also makes the back kernels simpler.**  In cone beam and multi-axis parallel beam, a sinogram in the
kernel order has rows of zeros on both sides of the detector rows.  A back kernel can therefore read a row outside the
detector, and it needs no test for such rows.  The changed kernels also work with a sinogram in the usual order.  The
copy before the back projection then adds the rows of zeros.

**The projection model stays the same.**  The changed kernels use the same footprints and weights as today, so the
results change only by rounding.

### 1.1 Terms

- The **nightly case** is the largest size of mbirtorch's nightly performance test.  It has 1024 views, a detector with
  1008 rows and 992 channels, and a volume of 992 x 992 x 1008 voxels.
- A **kernel** is a function that runs on the GPU.  mbirtorch has kernels for forward and back projection in three
  geometries: cone beam, multi-axis parallel beam, and ordinary parallel beam.  They are written in Triton.
- A **launch function** is the Python function that prepares the arrays and starts a kernel.
- **Triton** is the language of mbirtorch's kernels.  It supports NVIDIA and AMD GPUs.  **HIP** is AMD's library for
  kernels.  It starts the kernels on an AMD GPU, and it can compile kernels in C++.
- A GPU divides the work of a kernel into **programs**.  Many programs run at the same time.
- A program consists of **threads**.  Each thread computes some of the values of the program.
- A **warp** is a group of threads of a program that execute each instruction together.  It has 32 threads on an H100
  and 64 threads on an MI210.
- A **register** holds one value for each thread of a warp.  The warps that run on the same processor share its
  registers.
- The **MI210** is a GPU of AMD.  The **MI200 series** contains the MI210, the MI250, and the MI250X, which have the
  same architecture.
- The **L2 cache** is a memory on the GPU chip that all programs share.  A read from it is faster than a read from the
  GPU memory.  It has 50 MB on an H100.
- A **cache line** is the smallest block of memory that a GPU copies into its caches.
- A **batch of views** contains the views that one start of a kernel handles.  It has at most 128 views.
- A **pixel column** contains the voxels of one pixel in all slices.
- The **footprint** of a voxel is the part of the detector to which the voxel projects.  In the nightly case, it covers
  at most 3 channels and 3 rows.  Each channel and each row of a footprint has a **footprint weight**, which gives the
  part of the voxel that projects to it.  The **sinogram weights** are something else.  They are the weights of the
  measured values in a reconstruction.
- The **geometry arrays** describe where each pixel column projects on the detector in each view.
- An **atomic addition** is correct even if several programs add to the same value at the same time.  It is slower than
  a normal addition.
- VCD updates the volume in **subsets** of pixel columns.  Each subset needs one back projection and one forward
  projection.

### 1.2 Where each change applies

| Change | Cone beam | Multi-axis parallel beam | Ordinary parallel beam |
|---|---|---|---|
| VCD stores its sinograms in the kernel order | yes | yes | yes |
| Back change 1: rows of zeros replace the tests of the rows | yes | yes | not needed |
| Back change 2: one index for all rows of a footprint | yes | yes | not needed |
| Back change 3: 32-bit indices | yes | yes | removed |
| Back change 4: no reads for channels with a footprint weight of zero | removed | removed | yes |
| Back change 5: the threads of a warp compute adjacent slices | yes | yes | not needed |
| Back change 6: the center channel replaces a channel with a footprint weight of zero | only on the MI200 series | yes | not needed |
| Back change 7: more registers for each warp on the MI200 series | yes | not needed | not needed |
| Forward change 1: shorter formulas for the slices | yes | yes | not needed |
| Forward change 2: no additions of zeros | yes | yes | not needed |
| Forward change 3: all detector rows in one program | yes | yes | not needed |
| Forward change 4: programs for the same voxels in 4 views run at about the same time | yes | yes | with 8 views |
| Forward change 5: fewer slices for each detector row | not needed | yes | not needed |
| Forward change 6: one instruction for an atomic addition on the MI200 series | yes | yes | not needed |
| Forward change 7: a kernel without atomic additions | not tested | not tested | yes |

"Removed" means that we tested the change and removed it again, because it saved too little time or none.  Sections 1.4
and 1.5 give the details.

In ordinary parallel beam, each detector row belongs to one slice.  Its kernels therefore have no footprint weights for
rows and no row indices.  Each thread of its back kernel already reads 4 adjacent rows with one instruction.  Forward
change 7 replaces its forward kernel by a new one.

### 1.3 The kernel order

**The kernels need another order than the rest of mbirtorch.**  A sinogram usually has the shape (views, rows,
channels), so neighboring channels are adjacent in memory.  We call this the usual order.  In the kernel order, a
sinogram has the shape (views, channels, stored rows), so neighboring rows are adjacent.  This order suits the kernels,
because a pixel column projects to many rows of only a few channels.

**Today, each projection changes the order.**  A back projection first copies the sinogram into the kernel order.  A
forward projection computes its result in the kernel order and then copies it into the usual order.  VCD repeats both
copies for each subset.

**On the branch, the VCD loop works in the kernel order.**  The loop keeps four arrays in this order: the weights, the
error sinogram, the product of these two, and the projection of the update.  Apart from the projections, the loop only
multiplies and adds these arrays value by value, so their order does not matter there.  The projection functions have a
new parameter, `kernel_order`, that states the order of their sinogram (Section 2.2).

**All other code still works with the usual shape.**  PyTorch can describe the same memory with another shape, without a
copy.  We call the result a tensor view.  The tensor view of a sinogram in the kernel order has the shape (views, rows,
channels), and it leaves out the rows of zeros.  The steps outside the loop use these tensor views, and mbirtorch
returns only sinograms with the usual shape.

**In cone beam and multi-axis parallel beam, rows of zeros surround the detector rows.**  For example, a sinogram with
1008 detector rows has 1040 stored rows:

| Stored rows | Content |
|---|---|
| 0 to 15 | zeros |
| 16 to 1023 | the detector rows 0 to 1007 |
| 1024 to 1039 | zeros |

These rows have two purposes.  First, a back kernel can read them where a voxel projects outside the detector.  Second,
the first detector row and the number of stored rows are then multiples of 16.  Triton compiles a special version of a
kernel for arguments that are multiples of 16, and this version of the forward kernel has shorter code.

**VCD keeps the usual order in three cases.**  They are a detector with few rows, too little GPU memory for the kernel
order, and a user's subclass that replaces a method of VCD.  The result is the same in both orders, and only the time
and the memory differ.  Section 8 of `plan_and_evidence.md` explains these cases, and Section 2.4 shows the code.

### 1.4 Back projection

For each voxel and view, a back kernel reads the detector values in the footprint of the voxel.  It multiplies each
value by the footprint weights of its channel and its row, and it adds up the results.  Today, only a quarter of the
instructions of the cone beam kernel are additions and multiplications.  Many of the others compute memory indices.  The
changes shorten this part.

**Back change 1: rows of zeros replace the tests of the rows.**  Today, the kernel tests for each row of a footprint
whether the row is on the detector.  It also limits each row index to the detector, so that the read is valid.  After
the change, the kernel reads the row without a test.  Outside the detector, it reads one of the rows of zeros, which
adds nothing to the result.  The kernel still limits the index of the center row, as it does today.  It therefore reads
at most 3 rows beyond the detector for a footprint of 3 rows, and the sinogram has at least 3 rows of zeros there.

**Back change 2: one index for all rows of a footprint.**  Today, the kernel computes an integer index for each of the 3
rows and a memory address for each of the 9 reads.  However, the 3 rows are adjacent in memory.  After the change, the
kernel computes only the index of the center row, which is the detector row nearest to the center of the projected
voxel.  It computes 3 addresses, one for each channel, and it reads the neighboring rows at a fixed distance from them.

**Back change 3: 32-bit indices.**  Today, the kernel computes the positions of the views and the channels in memory
with 64-bit integers, which need more instructions.  After the change, the kernels of cone beam and multi-axis parallel
beam compute them with 32-bit integers.

**The 32-bit integers are large enough for one batch of views.**  They can count the values of an array of 8 GiB, and
mbirtorch limits the arrays of a batch to 2 GiB.  The constant `VIEW_BATCH_TRANSIENT_BUDGET_BYTES` in `projectors.py`
holds this limit, and no other place sets it.  It can rise to 6.4 GiB, for example for GPUs with more memory.  It cannot
rise to 8 GiB, because it does not count the rows of zeros in the output of a forward projection.  These rows can add up
to 25%.  If a batch is too large, the launch functions raise an error (Section 2.5).

**We removed back change 3 from ordinary parallel beam.**  A batch of views can cover more values there than a 32-bit
integer can count, so the positions of the views need 64-bit integers.  Only the positions inside a view could use
32-bit integers.  The projections of 128 subsets then take 3% longer.

**Back change 4: no reads for channels with a footprint weight of zero.**  The kernel computes 3 channels for each
footprint, because the largest footprint covers 3 channels.  On average, only 1.9 of them have a nonzero footprint
weight in the nightly case.  Today, the kernel reads all of them and multiplies some values by zero.  After the change,
the kernel of ordinary parallel beam skips these reads.  The same test skips the channels outside the detector.

**We removed back change 4 from the other two geometries.**  In cone beam, it saved no time.  In multi-axis parallel
beam, a projection of all pixels took 6% less time, but the projections of 128 subsets took 1% longer.
`experiments/time_parallel_beam.md` gives the measurements.

**Back change 5: the threads of a warp compute adjacent slices.**  Tests on an MI210 led to this change, and it applies
to cone beam and multi-axis parallel beam.  Without the change, each thread computes 4 adjacent slices, so the threads
of a warp compute slices that are far apart.  Their detector rows are far apart too.  One read of a warp then needs
about 20 cache lines on an MI210, and the kernel spends most of its time on these reads.  With the change, the threads
of a warp compute adjacent slices.  They read adjacent detector rows, and one read needs about 5 cache lines.

The change has four more parts:

- **One program computes more slices of fewer pixel columns.**  The kernel computes the channels and their weights once
  for each pixel column.  With more slices, more voxels share this work.  Without the change, a program computes 64
  slices of 16 pixel columns.  With it, a program computes up to 512 slices of 4 pixel columns.  Each thread then
  computes several slices that are far apart, for example every 32nd slice on an H100.
- **Programs are smaller for larger voxels and for small launches.**  A voxel above the default size projects to more
  channels and rows, so each slice needs more registers.  A thread then computes fewer slices.  If a launch computes
  fewer than 700,000 voxels, the GPU runs most of its programs at the same time.  Small programs then finish sooner, so
  a thread computes at most 2 slices.  `experiments/time_block_sizes.md` describes the tests of these rules.
- **The last slices get smaller programs.**  A program always computes all its slices, including those beyond the last
  slice of the volume.  For example, 1040 slices would need 3 programs with 512 slices each, which is 48% more work.
  The launch function therefore starts the kernel once for the first 1024 slices, and once for the last 16 slices with
  small programs.  Triton compiles the kernel once for each size of the programs.  This takes about 2 s for the largest
  size and less than 0.5 s for each smaller one.
- **The kernel no longer tests whether a slice exists before it reads.**  Without the change, it skips the reads for
  slices beyond the last slice.  This test is not necessary, because every read stays inside the stored sinogram.

**Back change 6: the center channel replaces a channel with a footprint weight of zero.**  The kernel still reads 3
channels for each footprint.  If the voxel does not project to one of them, the kernel now reads the center channel a
second time instead.  The cache usually holds the values of the center channel already, so this read is fast.  The
kernel multiplies the values by zero, so the result stays the same.

The change applies to multi-axis parallel beam on all GPUs.  In cone beam, it applies only to the MI200 series, because
the nightly's VCD test takes 2% longer with it on an H100.

**Back change 7: more registers for each warp on the MI200 series.**  This change applies to cone beam.  A processor of
these GPUs can run up to 8 warps at the same time, and the warps share its registers.  The compiler therefore uses few
registers for each warp.  The kernel then has no register for the next value until the last one has arrived, so it waits
for almost every read.  With the change, the compiler plans for exactly 3 warps on a processor.  Each warp can then use
up to 168 registers, and the kernel starts many reads before it waits.

**The kernel uses this option only if each thread computes at least 2 slices.**  A thread computes one slice if the
detector has at most 16 rows, for example.  For one of 128 subsets, the projection then took 12% longer with the
option.  For all pixels at once, it took 21% less time.  We chose the kernel without the option in this case, because
most projections of a default reconstruction are for 128 subsets.

Multi-axis parallel beam needs no such option, because its kernel is as fast without it.
`experiments/time_back_kernel_loads.md` describes the tests of back changes 6 and 7.

### 1.5 Forward projection

For each pixel column, detector row, and view, a forward kernel reads the voxels of the slices that project to this
row.  It multiplies each voxel by its footprint weight and adds up the results.  It then adds this sum to 3 detector
channels with atomic additions, because many pixel columns project to the same channels.

**Forward change 1: shorter formulas for the slices.**  Today, the kernel computes an integer index for each slice.  It
tests whether the slice is in the volume, and it limits the index to the volume.  After the change, it computes only the
index of the center slice, which is the slice nearest to the detector row.  One comparison replaces the tests, and a
slice outside the volume is not read.  For cone beam, the kernel also computes the tangent of the cone angle once for
the center slice.  It adds a constant step for each neighboring slice, because the tangent is a linear function of the
slice index.

**Forward change 2: no additions of zeros.**  Today, the kernel adds to 3 channels for each pixel column, even if a
channel has a footprint weight of zero.  After the change, it skips these channels.  In the nightly case, this removes
37% of the atomic additions.

**Forward change 3: all detector rows in one program.**  Today, one program computes 128 detector rows of 8 pixel
columns in one view.  Each program reads the geometry arrays of its pixel columns, although their values are the same
for all rows.  After the change, one program computes all detector rows in a loop, 128 rows at a time.  It reads the
geometry arrays once.

**Forward change 4: programs for the same voxels in 4 views run at about the same time.**  The GPU starts the programs
in the order of their numbers.  Today, successive programs compute different pixel columns of the same view.  If the L2
cache of the GPU cannot hold the voxels of all these pixel columns, the kernel reads them from GPU memory again for each
view.  In the nightly case, this happens for all pixels at once and for 4 subsets, for example.  After the change, 4
successive programs compute the same pixel columns in 4 different views.  They read nearly the same voxels, so the L2
cache can serve many of the reads.

**Forward change 5: fewer slices in multi-axis parallel beam.**  In the nightly case, the kernel reads 5 slices for each
detector row, although at most 3 of them have a nonzero footprint weight.  The other 2 slices are a margin against
rounding errors in the position of the center slice.  This margin is not needed.  A rounding error can change the center
slice only if the row projects to the middle between two slices.  The slice that the kernel then misses has a footprint
weight of zero, or one as small as the rounding error.

**Forward change 6: one instruction for an atomic addition on the MI200 series.**  This change applies to cone beam and
multi-axis parallel beam.  Triton compiles an atomic addition to a loop for these GPUs.  The loop reads the value and
adds to it.  It writes the sum if no other program has changed the value since the read.  Otherwise, it starts again.
The GPUs also have an instruction that adds in one step.  Triton does not use it, because it gives wrong results in
memory that the GPU and the CPU can use at the same time.  PyTorch stores its tensors in the GPU's own memory, and the
instruction gives the right result there.

With the change, the kernels contain this instruction as assembly code.  Triton has a documented function for this
purpose.  Every thread then adds its value, even if several threads hold the same value.  The sum would then be too
large.  This would happen in a program with more threads than values.  For a detector with few rows, the programs are
small, and the launch functions therefore give them fewer warps.

**Forward change 7: a kernel without atomic additions.**  This change applies to ordinary parallel beam.  Today, the
launch function sorts the pixel columns of each view by their channel.  A program then computes the projection of 16
neighboring pixel columns, and it adds the result to a few channels.  Several programs add to the same channel, so these
additions must be atomic.

On the branch, each program computes 16 neighboring channels of one view.  No other program writes these channels, so
the kernel needs no atomic additions.  The program goes through the pixel columns in the order of their channels.  It
holds the sums of 3 neighboring channels, because a footprint covers at most 3 channels in the nightly case.  When no
later pixel column projects to a channel, the program writes the sum of this channel.

The change has three more parts:

- **A new sinogram needs no zeros.**  The kernel writes every value of its result, so mbirtorch does not fill a new
  sinogram with zeros first.  If the sinogram already holds the projection of other pixel columns, the kernel adds to
  the stored values.
- **Programs for the same channels in 8 views run at about the same time.**  They read many of the same voxels, so the
  L2 cache can serve these reads.  This is the idea of forward change 4.
- **With at most 128 detector rows, a program reads several pixel columns at once.**  The threads of a program divide
  its rows among them.  With few rows, a single pixel column gives them too little work.  The program therefore reads 16
  pixel columns at once for at most 64 rows, and 8 for 65 to 128 rows.

`experiments/time_parallel_kernels.md` compares this kernel with other new kernels.

**We removed forward change 6 from ordinary parallel beam.**  We tested it with today's forward kernel.  On an
MI210, the projections of 128 subsets took 6% longer, and a projection of all pixels took about the same time.

### 1.6 Rows of ordinary parallel beam on several GPUs

In ordinary parallel beam, each detector row belongs to one slice.  On several GPUs, one back projection computes only
some of the slices, so it needs only some of the detector rows.  Today, mbirtorch selects these rows before it copies
the sinogram.

In the kernel order, there is no copy, and the launch function selects the rows in the stored sinogram.  The kernel
always starts at a multiple of 16 rows, because Triton generates shorter code for such an address.  It can therefore
compute up to 15 slices before the first slice that the projection needs.  The launch function leaves these slices out
of its result.

### 1.7 Memory

**VCD releases its array of ones.**  A reconstruction without weights makes an array of ones, which is as large as the
sinogram.  It needs this array only for the diagonal of the Hessian.  Today, it keeps the array until the end of the VCD
loop.  On the branch, it releases the array before the loop starts.

**In the kernel order, a forward projection uses batches of equal size.**  The whole output exists there before the
first batch of views.  The geometry arrays of the first batch then need memory in addition to the whole output.  For
200 views, two batches of 100 views need less memory at the same time than batches of 128 and 72 views.

**VCD with the positivity constraint frees a projection earlier.**  With this constraint, VCD projects each update
twice.  Today, it holds the first projection while it computes the second one.  On the branch, it frees the first
projection before it computes the second one.

**Prepared weights keep the usual order.**  The function `prepare_sino_for_devices` places the weights on the GPUs
before the first reconstruction.  An earlier version of the branch stored them in the kernel order.  The table compares
the two ways:

| | In the usual order (branch) | In the kernel order (earlier version) |
|---|---|---|
| Copies | One copy in each call of `recon` or `prox_map`, which takes about 9 ms in the nightly case | None |
| Memory of the weights | As today | For cone beam, 3% more than today with 1008 detector rows, and 25% more with 128 rows |
| Additional memory during a call | One copy of the weights.  If this memory is not free, VCD keeps the usual order | None |
| A run that fits in the memory today | It still fits | It can fail if the weights of several scans fill a GPU, for example in MACE with several time frames on one GPU |

In the kernel order, the weights need memory for the rows of zeros, because VCD multiplies them by the error sinogram
value by value.  This memory stays in use even if a later reconstruction must use the usual order.

## 2. Code changes

In the code below, a line with a minus sign is removed, and a line with a plus sign is new.  Three dots stand for lines
that we leave out.  We also leave out most comments.  The command `git show <commit>` shows the complete change of a
commit.

### 2.1 Commits

The first version of the branch was made in six stages.  The stage numbers are those of our first plan.  Stage 5 came
before stage 4, because it saves the most time in the nightly's VCD test.  The table lists the commits in the order in
which they were made.  Two GPU tests fail from commit 68bf64e on, and commit be4c43c corrects them.  These tests counted
every copy into the kernel order, but only the copies of VCD matter there.

| Stage | Commits | Content |
|---|---|---|
| 1 | cc14468 | VCD releases its array of ones (Section 2.6) |
| 2 | 25552b2 | The cone beam projections accept `kernel_order` (Sections 2.2 and 2.3) |
| 3 | 33ce9c1 | VCD stores its sinograms in the kernel order (Section 2.4) |
| 3 | 0ae2da5 | Batches of equal size (Section 2.6) |
| 5 | 68bf64e, 459e026, d8f6d76 | Cone beam: back changes 1 to 3 (Section 2.5) |
| 5 | 7b9e222, d69d7d5, f1a0d20, 391223b, fa8992f | Cone beam: forward changes 1 to 4 (Section 2.5) |
| 4 | 340432b | Stages 2 and 3 for multi-axis parallel beam |
| 4 | be4c43c | Correction of two tests |
| 4 | 5d3ec9c | Stages 2 and 3 for ordinary parallel beam (Section 2.3) |
| 6 | 3e0acab, 2f2e2c8, 8e61ef6 | Multi-axis parallel beam: back changes 1 to 3 |
| 6 | e4af896, 5ce772d, 778d8f3, b9c14fb, b6c47bb | Multi-axis parallel beam: forward changes 1 to 5 |
| 6 | df5f66f | Ordinary parallel beam: back change 4 |
| 6 | 64d09a3, 36c4bbe, c34050b | Three changes of the back kernels that later commits remove again |

Claude agents that had not written the code then reviewed it, and the tests on the H100s showed the times of stage 6.
These commits remove the changes that saved too little time, and they correct what the reviewers found:

| Commits | Content |
|---|---|
| 28ba4cb | Cone beam and multi-axis parallel beam: back change 4 removed again (Section 1.4) |
| a2c325a | Ordinary parallel beam: 64-bit indices for the views again (Section 1.4) |
| f7f5ed8 | VCD keeps the usual order for few detector rows or little memory (Sections 2.2 and 2.4) |
| 1ec2a70 | VCD with the positivity constraint frees a projection earlier (Section 2.6) |
| 3a6bc9d | VCD passes `kernel_order` only if it is not None |
| ff0c7d6 | VCD keeps the usual order for a subclass without the parameter `kernel_order` (Section 2.4) |
| e54eb29 | More tests, and a paragraph about the kernel order in the documentation |
| 62cdead, c1c8f27 | Ordinary parallel beam: 32-bit indices inside a view, added and removed again (Section 1.4) |
| 33a0a50 | VCD checks the memory for the kernel order more exactly, and it keeps the usual order for more kinds of subclasses (Sections 2.4 and 2.6) |
| 3c0a19e | VCD keeps the usual order for two more kinds of replaced methods, and it runs again for a geometry that replaces both projection methods (Section 2.4) |
| 7fe8ee0 | The check of the memory also finds the caller's arrays if the model uses one GPU (Section 2.6) |

Two more commits follow from Greg's questions about the changes:

| Commits | Content |
|---|---|
| ed32dcd | The launch functions of cone beam and multi-axis parallel beam check the size of each batch of views (Section 2.5) |
| 80f6144 | Prepared weights keep the usual order (Section 2.4) |

Four more commits follow from the tests on an AMD GPU.  Commit d8ed270 also adds tests of the back kernels, and two of
them fail on the MI210 until commit ee71f89.  They allowed too little rounding (`experiments/time_on_amd.md`).

| Commits | Content |
|---|---|
| d8ed270 | Cone beam and multi-axis parallel beam: back change 5 (Section 2.5) |
| bf8740e | All geometries: forward change 6 (Section 2.5) |
| ee71f89 | Cone beam and multi-axis parallel beam: back change 5 chooses the size of a program for each geometry and number of slices (Section 2.5) |
| 83730f1 | Ordinary parallel beam: forward change 6 removed again (Section 1.5) |

Six more commits follow from the tests of other kernels on both GPUs.  The last three change the times for detectors
with few rows:

| Commits | Content |
|---|---|
| 04f6ff8 | Ordinary parallel beam: forward change 7 (Section 2.5) |
| 5869e95 | Multi-axis parallel beam: back change 6 (Section 2.5) |
| 05c5302 | Cone beam on the MI200 series: back changes 6 and 7 (Section 2.5) |
| f68c32a | Ordinary parallel beam: forward change 7 reads 16 pixel columns at once if there are at most 64 rows (Section 2.5) |
| d18f4a7 | Cone beam and multi-axis parallel beam on the MI200 series: forward change 6 uses smaller programs if there are at most 64 rows (Section 2.5) |
| 862ba8c | Ordinary parallel beam: forward change 7 reads 8 pixel columns at once if there are 65 to 128 rows (Section 2.5) |

Claude agents that had not written the code then reviewed the last ten commits.  These commits correct what they found:

| Commits | Content |
|---|---|
| 75eff4c | Cone beam: forward change 2 and back change 6 also use negative weights (Section 2.5) |
| 12c8f1a | Cone beam on the MI200 series: back change 7 only where it helps (Section 2.5) |
| 0d70128 | Cone beam and multi-axis parallel beam: forward projections of more than 16 million pixel columns on AMD GPUs (Section 2.5) |
| 75092b9 | The check of each kernel at its first use has 136 detector rows (Section 2.5) |
| ec4f780 | The reasons for the constants, tests of all sizes of the programs, and a paragraph about `_can_replace` in the documentation |
| 76f807e | Cone beam and multi-axis parallel beam: smaller programs of the back kernels for larger voxels and for launches with few voxels (Section 2.5) |
| 6310a78 | The check of each kernel at its first use has 400 detector rows and 56 channels (Section 2.5) |
| 3b88a42, 9a6f8f2 | Two comments |

Three more commits do not change what the code computes.  Greg approved the smaller set of tests on 2026-12-27, and he
asked for the other two changes on 2026-12-28:

| Commit | Content |
|---|---|
| 6bdcc9c | Fewer tests, without those that check only details of the code (Section 2.7) |
| 541534b | Shorter and more exact comments, docstrings, and documentation, and another number of rows in one test |
| 06b7cc9 | The loop over the batches of views in `projectors.py` has two parallel blocks instead of a `continue` |

These files change:

| File | Change |
|---|---|
| `mbirtorch/projectors.py` | The class `KernelOrder`; the loops over the batches of views accept `kernel_order` |
| `mbirtorch/tomography_model.py` | The VCD loop, and the projection functions that VCD calls |
| `mbirtorch/triton_cone.py` | The kernels and launch functions of cone beam |
| `mbirtorch/triton_multiaxis.py` | The kernels and launch functions of multi-axis parallel beam |
| `mbirtorch/triton_parallel.py` | The kernels and launch functions of ordinary parallel beam |
| `mbirtorch/kernel_availability.py` | The size of the test problems for the checks at the first use (Section 2.5) |
| `mbirtorch/_memory_estimate.py` | The estimate of the peak GPU memory (Section 2.6) |
| `mbirtorch/_sharding.py` | A small function that applies another function to the array of each GPU |
| `mbirtorch/_utils.py` | The check of the size of a batch of views |
| `docs/source/dev_adding_geometry.rst` | A paragraph about the kernel order |
| `tests/` | New tests (Section 2.7) |

### 2.2 The class `KernelOrder` and the parameter `kernel_order`

**The class `KernelOrder` describes the kernel order of a geometry.**  It holds the number of stored rows and the
position of the first detector row.  The function `padded_kernel_width` already exists, and it rounds up to a multiple
of 16.

```python
class KernelOrder:
    def __init__(self, num_rows, num_channels, row_margin):
        self.num_rows = int(num_rows)
        self.num_channels = int(num_channels)
        self.first_row = padded_kernel_width(row_margin)
        self.stored_rows = self.first_row + padded_kernel_width(self.num_rows + int(row_margin))
```

The argument `row_margin` is the smallest number of rows of zeros on each side of the detector rows.  For cone beam and
for multi-axis parallel beam, it is `2 * det_row_radius + 1`, which is 3 for a footprint of 3 rows.  The back kernel can
read this many rows beyond the detector.  For ordinary parallel beam, it is 0, because each slice projects only to its
own detector row.  The table shows the result for 1008 detector rows.

| Geometry | `row_margin` | `first_row` | `stored_rows` |
|---|---|---|---|
| Cone beam and multi-axis parallel beam | 3 | 16 | 1040 |
| Ordinary parallel beam | 0 | 0 | 1008 |

The class has these methods:

| Method | Result |
|---|---|
| `zeros(num_views, device)` | A sinogram of zeros in the kernel order |
| `empty(num_views, device)` | A sinogram in the kernel order whose values are not set |
| `stored_copy(sinogram)` | A copy of a sinogram in the kernel order |
| `usual_view(stored)` | The tensor view of a sinogram in the kernel order with the shape (views, rows, channels) |
| `stored_behind(sinogram)` | The sinogram in the kernel order that belongs to such a tensor view, or None |
| `stored(sinogram)` | The result of `stored_behind`, or a copy if that result is None |
| `rows_of_zeros(stored)` | Two tensor views of the rows before the first and after the last detector row |

**Each launch function states its kernel order.**  Its attribute `_kernel_order` is a function that returns a
`KernelOrder`.  The method `Projectors.kernel_order()` returns the kernel order of the model.  It returns None if a
launch function of the geometry has no such attribute.  This is the case for translation geometry and for computers
without Triton.  It also returns None if the kernel order adds too many rows of zeros.  The constant `MAX_ADDED_ROWS`
holds this limit, as a fraction of the detector rows.

```python
class Projectors:
    MAX_ADDED_ROWS = 0.25
...
    def kernel_order(self):
        orders = [getattr(body, '_kernel_order', None) for body in self.model._view_batch_bodies()]
        if None in orders:
            return None
        _, num_rows, num_channels = self.model.get_params('sinogram_shape')
        order = orders[0](num_rows, num_channels, self.model._view_batch_args()['det_row_radius'])
        few_rows_added = order.stored_rows <= (1 + self.MAX_ADDED_ROWS) * order.num_rows
        return order if few_rows_added else None
```

**The projection functions have a new optional parameter `kernel_order`.**  Its default is None, and every existing call
keeps its meaning.

| Value | Back projection | Forward projection |
|---|---|---|
| None | The sinogram has the usual order, and the launch function copies it | The result has the usual order |
| A `KernelOrder` | The sinogram has the kernel order, and the kernel reads it without a copy | The result has the kernel order, and the kernel writes it without a copy |

These functions have the parameter:

- `sparse_forward_project`, `sparse_back_project`, and `_forward_project` of `TomographyModel`, and the functions that
  they call for several GPUs;
- the projection functions of `Projectors`;
- the six launch functions;
- `_initial_error_state`, which passes it to the first forward projection of VCD;
- `create_vcd_subset_updater`, which passes it to the projections of the VCD loop.

### 2.3 The launch functions

**A back projection copies the sinogram only if it has the usual order.**  The same kernel runs in both cases:

```diff
-    sino_t = sino_batch.permute(0, 2, 1).contiguous()
+    if kernel_order is None:
+        kernel_order = _cone_kernel_order(num_rows_r, num_channels, det_row_radius)
+        sino_t = kernel_order.stored_copy(sino_batch)
+    else:
+        sino_t = sino_batch
```

**In the kernel order, a forward projection adds its result to one array for all views.**  Today, it makes a new array
for each batch of views.  The argument `accumulate_into` holds the views of the batch in this array:

```diff
-    out = torch.zeros((num_views, num_channels, launch_rows), dtype=_F32,
-                      device=values.device)
+    if accumulate_into is None:
+        out = torch.zeros((num_views, num_channels, launch_rows), dtype=_F32,
+                          device=values.device)
+    else:
+        out = accumulate_into[:, :, kernel_order.first_row:]
+    out_view_stride, row_stride, _ = out.stride()
```

The kernel computes a multiple of 16 rows, so it can add values to rows after the last detector row.  The launch
function sets these rows to zero again:

```diff
+    if accumulate_into is not None:
+        if launch_rows > int(num_rows_r):
+            out[:, :, int(num_rows_r):launch_rows] = 0
+        return accumulate_into
```

**The kernels get the distance between two channels as a separate argument.**  This argument is `row_stride`.  Today,
the kernels use the number of detector rows for this distance, but the number of stored rows is larger.

**The launch function of ordinary parallel beam selects the rows of a back projection.**  The code uses `slice_start`,
the first slice that the projection needs.  The variable `rows_before` is the number of additional slices before it:

```diff
+    first_row = kernel_order.first_row + int(slice_start)
+    rows_before = first_row % KERNEL_WIDTH_MULTIPLE
+    launch_rows = padded_kernel_width(rows_before + num_band_rows)
+    sino_t = sino_batch[:, :, first_row - rows_before:]
     ...
-    block = out if launch_rows == num_band_rows else out[:, :num_band_rows]
+    block = out[:, rows_before:rows_before + num_band_rows]
```

### 2.4 VCD

**VCD chooses the order once, before it makes the first large array.**  The new method `_vcd_kernel_order` returns the
kernel order, or None for the usual order.  Its argument `call_arrays` contains the arrays that the caller supplies.
The estimate of the memory needs them.

```python
def _vcd_kernel_order(self, **call_arrays):
    if not self._vcd_accepts_kernel_order():
        return None
    kernel_order = self.projector_functions.kernel_order()
    if kernel_order is None:
        return None
    estimate = self._estimate_memory(kernel_order=kernel_order, **call_arrays)
    fits, _rows = self._layout_capacity(self.sino_placement.devices, estimate, call_arrays,
                                        kernel_order)
    return kernel_order if fits else None

def _vcd_accepts_kernel_order(self):
    methods = (self._forward_project, self.sparse_forward_project, self.sparse_back_project,
               self._initial_error_state, self.create_vcd_subset_updater)
    iterator = inspect.unwrap(self.vcd_partition_iterator)
    return (getattr(iterator, '__func__', iterator) is TomographyModel.vcd_partition_iterator
            and all('kernel_order' in inspect.signature(method).parameters
                    for method in methods))
```

The method `_vcd_accepts_kernel_order` finds out whether a subclass or the model object replaces a method that VCD
calls.

- **Five methods get the parameter `kernel_order`.**  The code reads the names of their parameters.  If one of them has
  no parameter `kernel_order`, VCD keeps the usual order.  The same holds for a wrapper function that only accepts
  `*args, **kwargs`.  Such a wrapper should use `functools.wraps`, which also passes on the names of the parameters.
- **The method `vcd_partition_iterator` has no such parameter.**  It runs one iteration, and it receives the error
  sinogram.  VCD therefore keeps the usual order if this method is replaced.

This check comes first.  A geometry can replace both projection methods and have no projection kernels of its own.  The
method `kernel_order` of `Projectors` would raise an error for such a geometry.

**The new method `_sinogram_for_vcd` returns a sinogram in the kernel order and its tensor view with the usual shape.**
If VCD keeps the usual order, both are the sinogram itself.  The function `on_each_tensor` applies a function to the
array of each GPU.

```python
def _sinogram_for_vcd(sinogram, kernel_order):
    if kernel_order is None:
        return sinogram, sinogram
    stored = _sharding.on_each_tensor(kernel_order.stored, sinogram)
    return stored, _sharding.on_each_tensor(kernel_order.usual_view, stored)
```

**Only the VCD loop uses the sinograms in the kernel order.**  The other steps of `_vcd_recon` keep the variables
`weights` and `error_sinogram`, which are tensor views on the branch:

```diff
+        kernel_order = self._vcd_kernel_order(**call_arrays)
+        order = {} if kernel_order is None else {'kernel_order': kernel_order}
         ...
-            weights = self._shard_sinogram(weights)
+            stored_weights, weights = self._sinogram_for_vcd(self._shard_sinogram(weights),
+                                                             kernel_order)
         ...
-        error_sinogram = self._shard_sinogram(error_sinogram)
+        stored_error, error_sinogram = self._sinogram_for_vcd(
+            self._shard_sinogram(error_sinogram), kernel_order)
         ...
         vcd_subset_updater = self.create_vcd_subset_updater(
-            fm_hessian, weights=weights, prox_input=prox_input)
+            fm_hessian, weights=stored_weights, prox_input=prox_input, **order)
         ...
-                (flat_recon, error_sinogram, l1_for_partition, alpha,
+                (flat_recon, stored_error, l1_for_partition, alpha,
                  delta_sumsq_partition) = self.vcd_partition_iterator(
-                    vcd_subset_updater, flat_recon, error_sinogram, partition,
+                    vcd_subset_updater, flat_recon, stored_error, partition,
```

The function that updates one subset passes the kernel order to its projections.  If VCD keeps the usual order, `order`
is empty, and the calls are the same as today:

```diff
+        order = {} if kernel_order is None else {'kernel_order': kernel_order}
             ...
-            back_projected_error = self.sparse_back_project(weighted_error_sinogram, pixel_indices)
+            back_projected_error = self.sparse_back_project(
+                weighted_error_sinogram, pixel_indices, **order)
             ...
             delta_sinogram = self.sparse_forward_project(
-                _sharding.Shards(delta_recon_per_device, recon_placement), pixel_indices)
+                _sharding.Shards(delta_recon_per_device, recon_placement), pixel_indices,
+                **order)
```

**The first forward projection already writes its result in the kernel order.**  This result becomes the error sinogram,
so VCD needs no copy here:

```diff
-        fwd = self._forward_project(init_recon, output_sharded=True)
+        order = {} if kernel_order is None else {'kernel_order': kernel_order}
+        fwd = self._forward_project(init_recon, output_sharded=True, **order)
+        if kernel_order is not None:
+            fwd = _sharding.on_each_tensor(kernel_order.usual_view, fwd)
```

**Each reconstruction copies prepared weights once.**  The function `prepare_sino_for_devices` has the same code as
today, so it places the weights on the GPUs in the usual order.  MACE calls this function once and then calls `prox_map`
many times.  In each call, `_sinogram_for_vcd` copies the weights into the kernel order.

### 2.5 The kernels

This section shows the code of the cone beam kernels.  The changes of the multi-axis kernels have the same form.  Their
differences are described with each change.  Back change 4 shows the code of ordinary parallel beam.

#### Back change 1: rows of zeros replace the tests of the rows

`FIRST_ROW` is the stored row of the first detector row.  The kernel still limits the center row once, as it does
today.  It therefore reads at most `row_margin` rows beyond the detector.

```diff
-            w_row = tl.where((m_tap_i >= 0) & (m_tap_i < num_rows), w_row, 0.0)
             ...
-            m_row = tl.minimum(tl.maximum(m_tap_i, 0), num_rows - 1)
+            m_row = m_tap_i + FIRST_ROW
             ...
-                chan_ptr = sino_view_ptr + n_chan.to(tl.int64) * num_rows
+                chan_ptr = sino_view_ptr + n_chan.to(tl.int64) * row_stride
```

#### Back change 2: one index for all rows of a footprint

```diff
+        m_dist = m - m_center
+        center_row = m_center.to(tl.int32)
         ...
-        for tr in _tap_range(0, 2 * DET_ROW_RADIUS + 1):
-            m_tap = m_center + (tr - DET_ROW_RADIUS)
-            m_tap_i = m_tap.to(tl.int32)
-            w_row = tl.maximum((w_p_r[:, None] + 1.0) / 2.0
-                               - _tl_abs(m - m_tap), 0.0)
+        for tr in _tap_range(-DET_ROW_RADIUS, DET_ROW_RADIUS + 1):
+            w_row = tl.maximum((w_p_r[:, None] + 1.0) / 2.0 - _tl_abs(m_dist - tr), 0.0)
             ...
-            m_row = m_tap_i + FIRST_ROW
             ...
-                vals = tl.load(chan_ptr[:, None] + m_row, mask=tile_mask,
-                               other=0.0)
+                vals = tl.load((chan_ptr[:, None] + center_row) + (FIRST_ROW + tr),
+                               mask=tile_mask, other=0.0)
```

#### Back change 3: 32-bit indices

```diff
-        pix_base = v.to(tl.int64) * num_pixels + p_offs
+        pix_base = v * num_pixels + p_offs
         ...
-        sino_view_ptr = sino_ptr + v.to(tl.int64) * sino_view_stride
+        sino_view_ptr = sino_ptr + v * sino_view_stride
         ...
-                chan_ptr = sino_view_ptr + n_chan.to(tl.int64) * row_stride
+                chan_ptr = sino_view_ptr + n_chan * row_stride
```

One 64-bit integer stays, and the code above does not show it.  The kernel uses it for the position of each voxel in the
output.  The output can hold the whole volume, and a volume of about 1400 x 1400 x 1400 voxels has more values than a
32-bit integer can count.  The kernel computes this position once for each batch of views, so it costs almost no time.

The back kernel of ordinary parallel beam keeps its 64-bit integers.

**The launch functions check the size of each batch of views.**  The largest arrays of a batch are the sinogram and the
geometry arrays.  A geometry array has one value for each view and pixel column.  The function `check_int32_indices`
raises an error if one of these arrays has too many values for 32-bit integers:

```python
MAX_BATCH_VALUES = 2**31 - 1

def check_int32_indices(num_views, num_pixels, view_values):
    num_values = int(num_views) * max(int(num_pixels), int(view_values))
    if num_values > MAX_BATCH_VALUES:
        raise ValueError(
...
```

The four launch functions of cone beam and multi-axis parallel beam call it before they start the kernel.  The first of
these lines is in the back projection, and the second one is in the forward projection:

```diff
+    check_int32_indices(num_views, num_pixels, num_channels * kernel_order.stored_rows)
     ...
+    check_int32_indices(num_views, num_pixels, out_view_stride)
```

#### Back change 4: no reads for channels with a footprint weight of zero

This is the code of ordinary parallel beam.  The mask of a read decides which values the kernel reads.  A masked value
counts as zero.  The comparison uses unsigned integers, where a negative index is a large number.  One comparison
therefore tests both ends of the detector.

```diff
-            w_chan = tl.where((n_tap >= 0) & (n_tap < num_channels),
-                              w_chan, 0.0)
+            live = (n_tap.to(tl.uint32) < num_channels) & (w_chan > 0.0)
             ...
-            n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
             ...
-            row_ptr = sino_view_ptr + n_chan.to(tl.int64) * num_band_rows
-            vals = tl.load(row_ptr[:, None] + r_offs[None, :], mask=tile_mask,
-                           other=0.0)
+            row_ptr = sino_view_ptr + n_tap.to(tl.int64) * row_stride
+            vals = tl.load(row_ptr[:, None] + r_offs[None, :],
+                           mask=tile_mask & live[:, None], other=0.0)
```

The kernel also computes the distance between the projected pixel center and the center channel once, instead of once
for each channel:

```diff
+        n_dist = n_p - centers.to(tl.float32)
         ...
-            w_chan = tl.maximum((w_p_c + 1.0) / 2.0
-                                - _tl_abs(n_p - n_tap.to(tl.float32)), 0.0)
+            w_chan = tl.maximum((w_p_c + 1.0) / 2.0 - _tl_abs(n_dist - tc), 0.0)
```

#### Back change 5: the threads of a warp compute adjacent slices

**The arrays of a program get one more dimension.**  Today, a program computes `BLOCK_P` pixel columns and `BLOCK_L`
adjacent slices.  On the branch, it computes `BLOCK_P` pixel columns and `GROUPS` groups of `GROUP_SLICES` adjacent
slices.  Triton gives neighboring values of the last dimension to neighboring threads.  Each thread then computes one
slice of every group.

```diff
-    l_offs = tl.program_id(1) * BLOCK_L + tl.arange(0, BLOCK_L)     # (BLOCK_L,)
+    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)       # (GROUPS,)
+    l_offs = (first_slice + groups[:, None] * GROUP_SLICES
+              + tl.arange(0, GROUP_SLICES)[None, :])[:, None, :]    # (GROUPS, 1, GROUP_SLICES)
     ...
-    acc = tl.zeros((BLOCK_P, BLOCK_L), dtype=tl.float32)
+    acc = tl.zeros((GROUPS, BLOCK_P, GROUP_SLICES), dtype=tl.float32)
```

**The reads of the sinogram have no mask.**  Back change 1 limits the center row, so every address is inside the stored
sinogram.  A masked slice does not reach the output, because the kernel still masks the writes.

```diff
-                vals = tl.load((chan_ptr[:, None] + center_row) + (FIRST_ROW + tr),
-                               mask=tile_mask, other=0.0)
+                vals = tl.load((chan_ptr[None, :, None] + center_row) + (FIRST_ROW + tr))
```

**One line prevents Triton from detecting that the slices are adjacent in the output.**  If Triton knows this, it gives
4 adjacent slices to each thread in the whole kernel, as it does today.  The variable `step` always has the value 1, but
Triton does not know it.

```diff
+    step = (row_stride > 0).to(tl.int32)
+    out_ptrs = out_ptr + p_offs.to(tl.int64)[None, :, None] * band_len + l_offs * step
```

**The function `_back_slice_ranges` chooses the sizes of the programs.**  It follows these rules:

- A program computes at most 512 slices.  One thread computes at most 16 slices in cone beam and at most 8 in multi-axis
  parallel beam.  On an H100, a program of the multi-axis kernel therefore computes at most 256 slices.
- The threads of a warp compute at least 16 adjacent slices.
- If a footprint has more than 3 channels or more than 3 rows, one thread computes several slices only if it reads at
  most 72 values from each view.  With more values, the kernels take longer.  Large voxels have such footprints.
- If a launch computes fewer than 700,000 voxels, one thread computes at most 2 slices.  The GPU then runs most programs
  of the launch at the same time, and small programs finish sooner.
- If more than a quarter of a program's slices would be beyond the last slice, the function uses smaller programs for
  the last slices.  In a launch with fewer than 700,000 voxels, all programs have the same size, because a second launch
  would take more time than it saves.

The function returns one entry for each range of slices, and the launch function starts the kernel once for each entry.
In cone beam with the default voxel size, 1008 slices give one range with 2 programs.  1040 slices give two ranges.  The
first one has 2 programs, and the second one has 1 program.

```python
def _back_slice_ranges(num_slices, num_pixels, det_channel_radius, det_row_radius, num_warps,
                       max_groups):
...
    threads_per_warp = triton.runtime.driver.active.get_current_target().warp_size
    max_groups = min(max_groups, BACK_BLOCK_SLICES // threads_per_warp)
    if det_channel_radius > 1 or det_row_radius > 1:
        num_taps = (2 * int(det_channel_radius) + 1) * (2 * int(det_row_radius) + 1)
        max_groups = min(max_groups, max(1, BACK_MAX_LOADS // num_taps))
    small_launch = int(num_pixels) * num_slices < BACK_SMALL_LAUNCH_VOXELS
    if small_launch:
        max_groups = min(max_groups, BACK_SMALL_LAUNCH_MAX_GROUPS)
    max_groups = _next_pow2(max_groups + 1) // 2        # This is a power of two.
    block_slices = min(max_groups * threads_per_warp, _next_pow2(num_slices))
    ranges, first_slice = [], 0
    while first_slice < num_slices:
        full_programs = (num_slices - first_slice) / block_slices
        num_programs = (math.ceil(full_programs) if small_launch
                        else int(full_programs + BACK_EMPTY_FRACTION))
        if num_programs > 0:
            groups = min(max_groups, block_slices // BACK_MIN_GROUP_SLICES)
            group_slices = block_slices // groups
            block_p = num_warps * threads_per_warp // group_slices
            ranges.append((first_slice, num_programs,
                           dict(BLOCK_P=block_p, GROUPS=groups, GROUP_SLICES=group_slices)))
            first_slice += num_programs * block_slices
        block_slices //= 2
    return ranges
```

`experiments/time_block_sizes.md` describes the measurements behind these rules.

#### Back change 6: the center channel replaces a channel with a footprint weight of zero

This is the code of multi-axis parallel beam.  The variable `centers` holds the center channel of each pixel column, and
it can lie outside the detector.

```diff
+        center_chan = tl.minimum(tl.maximum(centers, 0), num_channels - 1)
         ...
-                n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
+                n_chan = tl.where(w_chan > 0.0, n_tap, center_chan)
```

The cone beam kernel has both versions of the last line.  The new argument `REUSE_CENTER` selects one of them, and
Triton compiles only this one.  The function `_is_mi200` returns True on the MI200 series:

```diff
+                if REUSE_CENTER:
+                    n_chan = tl.where(w_chan != 0.0, n_tap, center_chan)
+                else:
+                    n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
```

#### Back change 7: more registers for each warp on the MI200 series

Triton has the option `waves_per_eu` for the largest number of warps that run on a processor at the same time.  Triton
accepts it only for AMD GPUs.  The launch function of cone beam passes `options` to the kernel:

```diff
+        on_mi200 = _is_mi200()
         ...
+            options = {}
+            if on_mi200 and sizes['GROUPS'] >= CONE_BACK_MI200_MIN_GROUPS:
+                # Triton accepts this option only for AMD GPUs.
+                options['waves_per_eu'] = CONE_BACK_MI200_WAVES_PER_EU
```

The constant `CONE_BACK_MI200_WAVES_PER_EU` is 3, and `CONE_BACK_MI200_MIN_GROUPS` is 2.  If each thread computes only
one slice, the option helps large launches and slows down small ones (Section 1.4).

#### Forward change 1: shorter formulas for the slices

The kernel computes only the index of the center slice, and one comparison tests the range of the slices:

```diff
+    center_slice = k_center.to(tl.int32) - slice_start
     ...
-        k_ind = k_center + k_off
-        k_ind_i = k_ind.to(tl.int32)
         ...
-        in_band = (k_ind_i >= slice_start) & (k_ind_i < slice_start + band_len)
-        w_slice = tl.where(in_band, w_slice, 0.0)
+        in_band = (center_slice + tk).to(tl.uint32) < band_len
         ...
-        k_local = tl.minimum(tl.maximum(k_ind_i - slice_start, 0), band_len - 1)
-        vals = tl.load(values_ptr + p_offs.to(tl.int64)[:, None] * band_len
-                       + k_local, mask=tile_mask & in_band, other=0.0)
+        vals = tl.load((column_ptr + center_slice) + tk, mask=tile_mask & in_band,
+                       other=0.0)
```

The cone angle factor of a slice depends on the tangent of its cone angle.  On the branch, the kernel computes the
tangent at the center slice and adds the same step for each neighboring slice:

```diff
+    tan_step = (elevation_mag * inv_sdd * delta_voxel_slice)[:, None]
+    tan_slice_0 = (elevation_mag * inv_sdd
+                   * (z_offset - delta_voxel_slice * slice_center))[:, None]
+    tan_center = tan_slice_0 + tan_step * k_center
     ...
-        v_det = elevation_mag[:, None] * (delta_voxel_slice * (k_ind - slice_center)
-                                      + z_offset)
-        inv_cos_phi = _tl_sqrt(1.0 + (v_det * inv_sdd) * (v_det * inv_sdd))
+        tan_phi = tan_center + tan_step * tk
+        inv_cos_phi = _tl_sqrt(1.0 + tan_phi * tan_phi)
```

Commit 7b9e222 also contains two smaller changes.  First, the kernel multiplies by the inverse of `slope`, the number of
detector rows per slice, instead of dividing by it.  Second, the positions of a view use 32-bit integers, as in the back
kernels.  One 64-bit integer stays, which the kernel uses for the position of a pixel column in the volume.

```diff
-    k_m = (r_offs.to(tl.float32)[None, :] - m0[:, None]) / slope
+    k_m = (r_offs.to(tl.float32)[None, :] - m0[:, None]) * (1.0 / slope)
     ...
-    pix_base = v.to(tl.int64) * num_pixels + p_offs
+    pix_base = v * num_pixels + p_offs
     ...
-    out_view_ptr = out_ptr + v.to(tl.int64) * out_view_stride
+    out_view_ptr = out_ptr + v * out_view_stride
     ...
-        out_ptrs = (out_view_ptr + n_chan.to(tl.int64)[:, None] * row_stride
-                    + r_offs[None, :])
+        out_ptrs = (out_view_ptr + n_chan * row_stride)[:, None] + r_offs[None, :]
```

The multi-axis kernel has no cone angle.  Its launch function computes the number of slices in the volume once, so the
kernel needs no separate test for the slices that fill up the last block.

#### Forward change 2: no additions of zeros

```diff
         tl.atomic_add(out_ptrs, w_chan[:, None] * det_col, sem="relaxed",
-                      mask=tile_mask & ((n_tap >= 0)
-                                        & (n_tap < num_channels))[:, None])
+            _atomic_add(out_ptrs, w_chan[:, None] * det_col,
+                        tile_mask & ((n_tap >= 0) & (n_tap < num_channels)
+                                     & (w_chan != 0.0))[:, None], ADD_ASSEMBLY)
```

Forward change 6 describes the function `_atomic_add`.  **The test is `w_chan != 0.0` in cone beam, because a weight can
be negative there.**  A pixel column behind the source has negative weights.  This happens only if the volume reaches
beyond the source.  Today's version uses these weights, and so does the branch since commit 75eff4c.

#### Forward change 3: all detector rows in one program

The grid of the programs loses its dimension for the rows, and the kernel gets a loop over blocks of rows.  All steps
that depend on the row move into the loop:

```diff
-    r_offs = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)     # (BLOCK_R,)
-    v = tl.program_id(2)
+    v = tl.program_id(1)
     ...
+    for row_start in range(0, num_rows, BLOCK_R):
+        r_offs = row_start + tl.arange(0, BLOCK_R)                  # (BLOCK_R,)
```

#### Forward change 4: programs of 4 views run at about the same time

The constant `CONE_FWD_VIEW_GROUP` holds the number of views, which is 4.  If the number of views in a batch is not a
multiple of 4, some programs have no view, and they stop at once.

```diff
-    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)     # (BLOCK_P,)
-    v = tl.program_id(1)
+    v = tl.program_id(1) * VIEW_GROUP + tl.program_id(0) % VIEW_GROUP
+    if v >= num_views:                     # The last group can have fewer views.
+        return
+    p_offs = tl.program_id(0) // VIEW_GROUP * BLOCK_P + tl.arange(0, BLOCK_P)  # (BLOCK_P,)
```

**With very many pixel columns on an AMD GPU, the groups have only one view.**  HIP, the library that starts kernels on
AMD GPUs, does not support 2^32 or more threads in one dimension of a launch.  In our test, it reported no error, and
the projection was almost zero.  With groups of 4 views, a projection reaches this limit at 16.8 million pixel columns
in cone beam, and at 33.5 million in multi-axis parallel beam.  The function `_forward_grid` then uses groups of one
view, as today:

```python
def _forward_grid(num_pixels, num_views, block_p, view_group, num_warps):
...
    target = triton.runtime.driver.active.get_current_target()
    num_blocks = -(-int(num_pixels) // block_p)
    num_threads = num_blocks * view_group * num_warps * target.warp_size
    if target.backend == 'hip' and num_threads >= HIP_THREAD_LIMIT:
        view_group = 1
    return (num_blocks * view_group, -(-int(num_views) // view_group)), view_group
```

#### Forward change 5: fewer slices in multi-axis parallel beam

```diff
-    return int(math.floor((w_max + 1.0) / (2.0 * slope_min) + 0.5)) + 1
+    return int(math.floor((w_max + 1.0) / (2.0 * slope_min) + 0.5))
```

#### Forward change 6: one instruction for an atomic addition on AMD GPUs

**The new function `_atomic_add` replaces the atomic additions of cone beam and multi-axis parallel beam.**  Its
argument `ADD_ASSEMBLY` is True on the MI210, the MI250, and the MI250X.  Triton then compiles only the first branch.
On all other GPUs, it compiles only the second branch, which is the same addition as before.

```python
def _atomic_add(pointers, values, mask, ADD_ASSEMBLY: tl.constexpr):
...
    if ADD_ASSEMBLY:
        # The first two lines turn off the threads whose mask is False.  The last line turns
        # them on again.
        tl.inline_asm_elementwise(
            asm="v_cmp_ne_u32_e32 vcc, 0, $3\n"
                "s_and_saveexec_b64 $0, vcc\n"
                "global_atomic_add_f32 $1, $2, off\n"
                "s_mov_b64 exec, $0",
            constraints="=&s,v,v,v,~{vcc},~{scc},~{memory}",
            args=[pointers.to(tl.int64), values, mask.to(tl.int32)],
            dtype=tl.int64, is_pure=False, pack=1)
    else:
...
        tl.atomic_add(pointers, values, sem="relaxed", mask=mask)
```

**A program never has more threads than values.**  Otherwise, several threads would hold the same value, and each of
them would add it.  The launch functions choose the size of a program by the number of detector rows, as today.  The new
function `_forward_num_warps` then chooses the number of warps by the size of the program:

```python
def _forward_num_warps(cap, num_values):
...
    threads_per_warp = triton.runtime.driver.active.get_current_target().warp_size
    return min(int(cap), int(num_values) // threads_per_warp)
```

#### Forward change 7: a kernel without atomic additions

**The function `_pixels_by_channel` sorts the pixel columns of each view by the channel of their center.**  It returns
the pixel columns in this order and the position of the first pixel column of each channel.  The sort uses 16-bit
integers if the numbers of the channels allow it, because this is faster.

```python
def _pixels_by_channel(centers, num_channels, det_channel_radius):
...
    channels = centers.clamp(-int(det_channel_radius) - 1, last_bound).to(dtype)
    channels, order = torch.sort(channels, dim=1, stable=True)
...
    first = torch.searchsorted(channels, bounds.expand(len(centers), -1).contiguous(),
                               out_int32=True)
    return order.to(torch.int32), first
```

**A program goes through the centers that can project to its channels.**  The arrays `sums` hold the sums of the
channels around the current center.  Each step of the inner loop reads `BLOCK_P` pixel columns, and the function
`_add_to_channels` adds their voxels to the sums.  After the last pixel column of a center, the program writes the first
sum and moves the other sums by one channel:

```python
    zeros = tl.zeros((BLOCK_R,), dtype=tl.float32)
    sums = (zeros,) * (2 * DET_CHANNEL_RADIUS + 1)
    for center in range(first_center, end_center):
        end = tl.load(first_view_ptr + center + 1)
        for position in range(tl.load(first_view_ptr + center), end, BLOCK_P):
            positions = position + tl.arange(0, BLOCK_P)
            p_mask = positions < end
            p = tl.load(order_view_ptr + positions, mask=p_mask, other=0)
            vals = tl.load(values_ptr + p.to(tl.int64)[:, None] * num_cols + r_offs[None, :],
                           mask=p_mask[:, None] & r_mask[None, :], other=0.0)
            sums = _add_to_channels(sums, vals, tl.load(n_p_view_ptr + p) - center, w_p_c,
                                    DET_CHANNEL_RADIUS)
        channel = center - DET_CHANNEL_RADIUS
        out_ptrs = out_view_ptr + channel * num_cols + r_offs
        mask = r_mask & (channel >= first_channel)
        rows = weight_scale * sums[0]
        if ADD:
            rows += tl.load(out_ptrs, mask=mask, other=0.0)
        tl.store(out_ptrs, rows, mask=mask)
        sums = sums[1:] + (zeros,)
```

**The launch function chooses the number of pixel columns by the number of rows.**  `block_r` is the number of rows of a
program, which is a power of two from 16 to 256.  A dictionary gives the number of pixel columns for each of them:

```python
PARALLEL_SORTED_BLOCK_P = {16: 16, 32: 16, 64: 16, 128: 8, 256: 1}
...
        block_r = _tile_size(max(PARALLEL_SORTED_BLOCK_P), launch_cols,
                             min(PARALLEL_SORTED_BLOCK_P))
        block_p = PARALLEL_SORTED_BLOCK_P[block_r]
```

**The launch function has a new argument, `replace`.**  If it is True, the kernel replaces the values in the output and
does not add to them.  The loop over the batches of views passes it for a new sinogram.  The attribute `_can_replace` of
the launch function states that it has this argument:

```diff
-            if out is None:
+            if out is None and getattr(fwd_body, '_can_replace', False):
+                # The kernel writes every value of a new output, so the output needs no zeros.
+                out = kernel_order.empty(v1 - v0, band_values.device)
+                extra = {'replace': True}
+            elif out is None:
                 out = kernel_order.zeros(v1 - v0, band_values.device)
```

mbirtorch keeps a second forward kernel for ordinary parallel beam, which does not sort the pixel columns.  The setting
`MBIRTORCH_SORTED_FORWARD=0` still selects it.

#### The check of each kernel at its first use

mbirtorch compares each kernel with its torch code before it uses the kernel for the first time in a process.  Today,
the test problem has 10 detector rows.  The changed kernels then run only their small programs.  The test problem now
has 400 rows and 56 channels, so the check also runs the largest programs of all kernels, which a large scan needs:

```python
SELF_CHECK_SHAPE = (4, 400, 56)
```

The three numbers are the views, the detector rows, and the channels.  The larger test problem costs no measurable
time.  If the folder of compiled kernels is empty, the two checks of a geometry take at most 3.2 s, which is not longer
than with today's version.  If the folder is filled, they take at most 1.9 s in both versions
(`experiments/time_final_version.md`).

### 2.6 Memory

**VCD releases its array of ones after the Hessian diagonal:**

```diff
             fm_hessian = self.compute_hessian_diagonal(weights=hess_weights,
                                                        output_sharded=True,
                                                        indices=hess_indices)
+            hess_weights = None
```

**In the kernel order, the loop of a forward projection makes batches of equal size:**

```diff
+            num_batches = max(1, math.ceil((v1 - v0) / vb_size))
+            vb_size = max(1, math.ceil((v1 - v0) / num_batches))
```

**With the positivity constraint, VCD frees the first projection of an update before the second one:**

```diff
+                delta_sinogram = None
                 delta_sinogram = self.sparse_forward_project(
```

**mbirtorch's estimate of the peak GPU memory follows the changes.**  The function `plan_from_model` gets the order of
the VCD loop as an argument.  The estimate then counts the stored rows of the sinograms in the loop.  It counts the
array of ones only for the Hessian diagonal.

**The estimate for the usual order is slightly higher than today in cone beam and multi-axis parallel beam.**  On the
branch, each copy of a batch of views also contains rows of zeros.  For a peak above 1 GiB, the estimate rises by less
than 1%.  A reconstruction that runs today can therefore be refused only if its estimate is within 1% of the limit.

**The estimate for the kernel order counts two more arrays without `torch.compile`.**  The line search of VCD then makes
two temporary sinograms, or one in a reconstruction without weights.  Today's estimate leaves them out.  The estimate
for the usual order still does, because a larger estimate could refuse reconstructions that run today.

**The check for the kernel order subtracts only memory that the reconstruction uses again.**  The free memory of a GPU
does not include the caller's arrays that are already there.  The check therefore subtracts these arrays from the
estimate.  If VCD must copy an array, its memory does not help, and the check does not subtract it.  This concerns
weights and an error sinogram in the usual order, and the initial volume of a new reconstruction.

**The check finds the caller's arrays also on one GPU.**  A model for one GPU uses the device `cuda`, but its arrays
report the device `cuda:0`.  Commit 7fe8ee0 therefore looks up the number of the current GPU.

### 2.7 Tests

The branch adds tests to mbirtorch's test suite.  Commit 6bdcc9c removed some of them again.  The remaining tests check
for wrong results, crashes, and lost gains in speed or memory.

- **The kernel order** (`tests/test_vcd_sinograms.py`).  The tests compare projections and reconstructions in both
  orders, for all three geometries and on one and two GPUs.  Other tests count the copies of the VCD loop.  The loop
  makes none.  A restart does not copy the saved error sinogram, and it copies prepared weights once.
- **The choice of the order** (the same file).  VCD keeps the usual order in three cases: few detector rows, too little
  memory on one of the GPUs, and a replaced method (Section 2.4).  VCD also runs for a geometry without projection
  kernels of its own.  Another test checks that prepared weights need no more memory than today.
- **The 32-bit indices** (the same file).  One test allows fewer values in a batch and expects an error from each of the
  four launch functions.  It needs no GPU.
- **The back kernels** (`tests/test_triton_cone.py`, `tests/test_triton_multiaxis.py`, and
  `tests/test_triton_parallel.py`).  In the new tests, the volume extends past the detector rows or the detector
  channels at both ends.  One test uses a batch of views with more than 2^31 values.
- **The sizes of the programs** (`tests/test_triton_cone.py` and `tests/test_triton_multiaxis.py`).  Two tests compare
  the back kernels with mbirtorch's torch code for 40 to 600 slices.  They run the programs of launches with few voxels
  and those of launches with many voxels.  Two more tests compare the forward kernels with it for 12 to 150 detector
  rows.  Another test checks that the ranges contain each slice exactly once, for 32 and 64 threads in a warp and for
  several footprints.  Two tests check the number of warps and the number of threads of a forward projection.  One test
  checks that the check of the back kernel at its first use runs the largest programs.  These four tests need no GPU.
- **The forward kernels** (the same files).  The new tests project a part of the slices.  Other tests cover three
  special cases.  The detector has more rows than one block of a kernel, the slices are thin, or a slice at the edge has
  a footprint weight of exactly zero.  In cone beam, one test has pixel columns behind the source.
- **The new forward kernel of ordinary parallel beam** (`tests/test_triton_parallel.py`).  The detector has several
  blocks of channels, and some pixel columns project outside the detector.  Other tests replace the values of a stored
  sinogram and start the kernel twice.  Both starts must give identical results.  Two tests run with few and with many
  detector rows.  They cover programs that read 16 pixel columns at once and programs that read one.

The older tests of the kernels compare them with mbirtorch's torch code.  Most of them run without a change for the new
kernels.  The tests of today's forward kernel for ordinary parallel beam are gone, because they tested parts that the
new kernel does not have.
