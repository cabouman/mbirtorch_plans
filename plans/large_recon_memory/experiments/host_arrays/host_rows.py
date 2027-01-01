"""Copy scattered rows of a large host array to a GPU, and add rows back into the host array.

A reconstruction in host memory has the shape (pixels, slices).  One row is the cylinder of voxels at one pixel.  A subset
of recon needs rows that are scattered over the whole array, so the CPU first collects them in a small buffer of pinned
memory.  The GPU then copies the buffer.  ``RowCopier`` does both for one GPU.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

STAGING_BYTES = 64 * 2 ** 20     # size of each of the two pinned buffers of a GPU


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


class RowCopier:
    """Copy rows between host arrays and one device.

    Torch uses several CPU threads to collect rows.  Their number comes from ``torch.set_num_threads``, so the caller
    divides the cores among the GPUs with that function.

    Args:
        device (torch.device): The device.  On a device that is not a CUDA device, all copies are synchronous.
        width (int): The largest number of values in a row.
    """

    def __init__(self, device, width):
        self.device = torch.device(device)
        self.on_gpu = self.device.type == 'cuda'
        self.stream = torch.cuda.Stream(self.device) if self.on_gpu else None
        self.num_threads = torch.get_num_threads()
        self.pool = ThreadPoolExecutor(self.num_threads)
        self.staging_rows = max(1, STAGING_BYTES // (4 * width))
        self.staging = [torch.empty(self.staging_rows * width, pin_memory=self.on_gpu) for _ in range(2)]
        self.copied = [None, None]       # event of the last copy that used each pinned buffer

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
