"""Copy scattered rows of a large host array to a GPU, and add rows back into the host array.

A reconstruction in host memory has the shape (pixels, slices).  One row is the cylinder of voxels at one pixel.  A subset
of recon needs rows that are scattered over the whole array, so the CPU first collects them in a small buffer of pinned
memory.  The GPU then copies the buffer.  ``RowCopier`` does both for one GPU.

If the host array itself is page-locked, a GPU can read the scattered rows without the CPU.  ``PageLockedArray`` prepares a
host array for this.
"""
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

STAGING_BYTES = 64 * 2 ** 20     # size of each of the two pinned buffers of a GPU
REGISTER_FLAGS = 3               # cudaHostRegisterPortable and cudaHostRegisterMapped: every GPU can read the array


def available_cpus():
    """Return the number of CPU cores that this process may use."""
    return len(os.sched_getaffinity(0))


def host_zeros(shape):
    """Return a float32 tensor of zeros in host memory.

    Linux assigns physical memory to a page only when the page is first written.  Rows that are never written, such as the
    pixels outside the region of reconstruction, therefore need no memory.
    """
    return torch.from_numpy(np.zeros(shape, dtype=np.float32))


def split(length, parts):
    """Return at most ``parts`` slices that divide ``range(length)`` into pieces of nearly equal length."""
    bounds = np.linspace(0, length, min(parts, max(1, length)) + 1).astype(int)
    return [slice(int(start), int(stop)) for start, stop in zip(bounds[:-1], bounds[1:])]


class PageLockedArray:
    """Keep a host array in physical memory, so that the GPUs can read and write it themselves.

    Every page of the array gets physical memory, including the pixels outside the region of reconstruction.

    Args:
        array (tensor): A contiguous array in host memory.
        device (torch.device): A device that will use the array.  If it is not a CUDA device, nothing is locked.
    """

    def __init__(self, array, device):
        self.array, self.locked = array, False
        if torch.device(device).type == 'cuda':
            with torch.cuda.device(device):
                self._check(torch.cuda.cudart().cudaHostRegister(array.data_ptr(), array.numel() * array.element_size(),
                                                                 REGISTER_FLAGS))
            self.locked = True

    @staticmethod
    def _check(code):
        if int(code) != 0:
            raise RuntimeError(f'The CUDA driver could not lock or release the pages of the host array (error {int(code)}).')

    def on(self, device):
        """Return a tensor of the device that uses the memory of the host array."""
        # torch.as_tensor would copy the array to a device other than the one that locked the pages.
        tensor = torch.empty(0, dtype=self.array.dtype, device=device)
        # The device of the tensor has an index, such as cuda:0, and the storage needs the same one.
        storage = torch._C._construct_storage_from_data_pointer(
            self.array.data_ptr(), tensor.device, self.array.numel() * self.array.element_size())
        return tensor.set_(storage, 0, self.array.shape)

    def release(self):
        """Release the pages.  The tensors from ``on`` must not be used afterwards."""
        if self.locked:
            self._check(torch.cuda.cudart().cudaHostUnregister(self.array.data_ptr()))
            self.locked = False


class RowCopier:
    """Copy rows between host arrays and one device.

    Torch uses several CPU threads to collect rows.  Their number comes from ``torch.set_num_threads``, so the caller
    divides the cores among the GPUs with that function.

    Args:
        device (torch.device): The device.  On a device that is not a CUDA device, all copies are synchronous.
        width (int): The largest number of values in a row.
        staging_bytes (int): The size of each of the two pinned buffers.
        spread (bool): If True, several CPU threads write the pinned buffers first.  Linux places each page in the part of the
            memory that is nearest to the thread that first writes it, so the pages are then spread over several parts.
    """

    def __init__(self, device, width, staging_bytes=STAGING_BYTES, spread=False):
        self.device = torch.device(device)
        self.on_gpu = self.device.type == 'cuda'
        self.stream = torch.cuda.Stream(self.device) if self.on_gpu else None
        self.num_threads = torch.get_num_threads()
        self.pool = ThreadPoolExecutor(self.num_threads)
        self.staging_rows = max(1, staging_bytes // (4 * width))
        self.locked = []
        if spread:
            # A separate mapping of each buffer begins at a page, so two buffers never share a page.
            self.staging = [torch.frombuffer(mmap.mmap(-1, 4 * self.staging_rows * width), dtype=torch.float32).fill_(0.0)
                            for _ in range(2)]
            self.locked = [PageLockedArray(buffer, self.device) for buffer in self.staging]
        else:
            self.staging = [torch.empty(self.staging_rows * width, pin_memory=self.on_gpu) for _ in range(2)]
        self.copied = [None, None]       # event of the last copy that used each pinned buffer

    def close(self):
        """End the CPU threads and release the pages of the buffers.  All copies must be done."""
        self.pool.shutdown()
        for array in self.locked:
            array.release()

    def _pieces(self, num_rows, width):
        """Yield (piece, buffer, k) for pieces of ``range(num_rows)``.  The last copy from or to pinned buffer k is done."""
        for number, start in enumerate(range(0, num_rows, self.staging_rows)):
            k = number % 2
            if self.copied[k] is not None:
                self.copied[k].synchronize()
            stop = min(start + self.staging_rows, num_rows)
            yield slice(start, stop), self.staging[k][:(stop - start) * width].view(stop - start, width), k

    def _copy(self, target, source, k):
        """Copy between pinned buffer k and the device.  On a GPU, the copy runs in ``self.stream``."""
        if not self.on_gpu:
            target.copy_(source)
            return
        with torch.cuda.stream(self.stream):
            target.copy_(source, non_blocking=True)
            self.copied[k] = self.stream.record_event()

    def upload(self, source, rows, target):
        """Copy the rows ``rows`` of the host array ``source`` to the first rows of ``target`` on the device.

        The last copies can still be in progress when the method returns, so the caller's stream must wait for
        ``self.stream`` before it reads ``target``.
        """
        for piece, buffer, k in self._pieces(len(rows), source.shape[1]):
            torch.index_select(source, 0, rows[piece], out=buffer)
            self._copy(target[piece], buffer, k)

    def read_rows(self, source, rows, target):
        """Let the device copy the rows ``rows`` of ``source`` to the first rows of ``target``, without the CPU.

        ``source`` comes from ``PageLockedArray.on``.  The caller's stream must wait for ``self.stream``, as for ``upload``, and
        the host array must not change before the copy is done.
        """
        target = target[:len(rows)]
        if not self.on_gpu:
            torch.index_select(source, 0, rows, out=target)
            return
        with torch.cuda.stream(self.stream):
            torch.index_select(source, 0, rows.to(self.device), out=target)

    def wait_for(self, event):
        """Make later copies wait for an event of the device, such as the end of the kernel that writes the source."""
        if event is not None:
            self.stream.wait_event(event)

    def download(self, source, target, rows=None):
        """Copy the array ``source`` from the device to the host array ``target``.

        If ``rows`` is given, row k of ``source`` goes to the row ``rows[k]`` of ``target``.  Otherwise it goes to row k.
        """
        waiting = []

        def finish():
            piece, buffer, k = waiting.pop(0)
            if self.copied[k] is not None:
                self.copied[k].synchronize()
            if rows is None:
                target[piece] = buffer
            else:
                target.index_copy_(0, rows[piece], buffer)

        for piece, buffer, k in self._pieces(source.shape[0], source.shape[1]):
            if len(waiting) == 2:
                finish()                 # its buffer is the one that the next copy uses
            self._copy(buffer, source[piece], k)
            waiting.append((piece, buffer, k))
        while waiting:
            finish()

    def add_rows(self, target, rows, values, scale=1.0):
        """Add ``scale * values`` to the rows ``rows`` of the host array ``target``.  ``values`` is in host memory."""
        # index_add_ uses one thread, so each thread of the pool gets its own rows.
        list(self.pool.map(lambda piece: target.index_add_(0, rows[piece], values[piece], alpha=scale),
                           split(len(rows), self.num_threads)))

    def scale_rows(self, target, rows, factor):
        """Multiply the rows ``rows`` of the host array ``target`` by a number."""
        for start in range(0, len(rows), self.staging_rows):
            piece = rows[start:start + self.staging_rows]
            target.index_copy_(0, piece, target.index_select(0, piece).mul_(factor))

    def sum_of_magnitudes(self, source, rows):
        """Return the sum of |x| over the rows ``rows`` of a host array."""
        total = 0.0
        for start in range(0, len(rows), self.staging_rows):
            values = source.index_select(0, rows[start:start + self.staging_rows]).abs_()
            total += float(torch.sum(torch.sum(values, dim=1).double()))
        return total
