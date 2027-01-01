"""Record the five measurements of Section 3 of plan.md while a reconstruction runs.

Use it around any method that calls the projectors of an mbirtorch model:

    with Recorder(model, reference=reference, mask=mask) as recorder:
        recon, _ = model.recon(sinogram, weights=weights)
    record = recorder.result()

The class replaces a few methods of the model while the block runs.  The new methods call the original ones and write down
the time, the memory, the projection work, and the error.  The reconstruction itself does not change.
The module reads the host memory from /proc, so it runs on Linux only.
"""
import datetime
import functools
import os
import socket
import subprocess
import threading
import time

import numpy as np
import torch

import mbirtorch

GIB = 2 ** 30
HOST_SAMPLE_SECONDS = 0.2     # time between two samples of the host memory
ERROR_CHUNK_ROWS = 32         # image rows whose error is computed at a time
NAMED_STEPS = {               # methods of the model whose time and memory are recorded separately
    'recon_direct': 'direct reconstruction',
    '_initial_error_state': 'scaling and error sinogram',
    'compute_hessian_diagonal': 'Hessian diagonal',
}


def tensors_of(array):
    """Return the tensors of an array that is a single tensor or is divided among the GPUs."""
    return list(array.tensors) if hasattr(array, 'tensors') else [array]


def relative_error(flat_recon, reference, mask):
    """Return the RMS difference from the reference inside the mask, divided by the RMS of the reference there.

    ``flat_recon`` has the shape (pixels, slices), and it may be divided among the GPUs by slice.  ``reference`` and ``mask``
    have the shape (rows, columns, slices), and they may be memory maps.  The sums are computed in host memory, so the
    function needs no GPU memory.
    """
    num_rows, num_cols, num_slices = reference.shape
    shards = tensors_of(flat_recon)
    difference = total = 0.0
    for row in range(0, num_rows, ERROR_CHUNK_ROWS):
        rows = slice(row, min(row + ERROR_CHUNK_ROWS, num_rows))
        pixels = slice(rows.start * num_cols, rows.stop * num_cols)
        values = torch.cat([shard[pixels].cpu() for shard in shards], dim=1)[:, :num_slices]
        inside = torch.from_numpy(np.array(mask[rows], dtype=bool)).reshape(values.shape)
        expected = torch.from_numpy(np.array(reference[rows], dtype=np.float32)).reshape(values.shape)[inside]
        difference += float(torch.sum((values[inside] - expected).double() ** 2))
        total += float(torch.sum(expected.double() ** 2))
    return (difference / total) ** 0.5


class HostMemorySampler(threading.Thread):
    """Record the largest host memory of this process that is not a cached file."""

    def __init__(self):
        super().__init__(daemon=True)
        self.largest = 0
        self._stop_event = threading.Event()

    @staticmethod
    def current():
        """Return the present host memory in bytes.  It includes memory that is shared with the GPU driver."""
        kilobytes = 0
        with open('/proc/self/status') as status:
            for line in status:
                if line.startswith(('RssAnon:', 'RssShmem:')):
                    kilobytes += int(line.split()[1])
        return 1024 * kilobytes

    def run(self):
        while not self._stop_event.wait(HOST_SAMPLE_SECONDS):
            self.largest = max(self.largest, self.current())

    def stop(self):
        self._stop_event.set()
        self.join()


class Recorder:
    """Record the time, the memory, the projection work, and the error of a reconstruction.

    Args:
        model: The model of the whole scan.  One unit of projection work is one forward and one back projection of this model.
        reference (array, optional): A converged reconstruction.  If it is given, the error is recorded after each iteration.
        mask (array, optional): The voxels that count for the error, with the same shape as the reference.
    """

    def __init__(self, model, reference=None, mask=None):
        self.model = model
        self.reference, self.mask = reference, mask
        self.unit = 2 * self._projected(model, model.full_index_count())
        self.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.work = 0.0
        self.segments = []
        self.errors = []
        self._replaced = []

    @staticmethod
    def _projected(model, num_pixels):
        """Return the number of voxels times views in one projection of ``num_pixels`` cylinders."""
        return float(num_pixels) * model.get_params('recon_shape')[2] * model.get_params('sinogram_shape')[0]

    def __enter__(self):
        if self.num_gpus:
            torch.cuda.empty_cache()     # memory that torch kept from earlier work would count as reserved
        self.host = HostMemorySampler()
        self.host_at_start = self.host.current()
        self.watch(self.model)
        for name, step in NAMED_STEPS.items():
            self._replace(self.model, name, functools.partial(self._run_step, step))
        self._replace(self.model, '_iteration_stats', self._run_statistics)
        self.host.start()
        self._start_segment('preparation')
        self.start_time = self.segment_start
        return self

    def __exit__(self, *exception):
        self._end_segment()
        self.host.stop()
        for model, name in self._replaced:
            delattr(model, name)

    def watch(self, model):
        """Count the projection work of another model too, such as the model of a slab or of a coarse reconstruction."""
        for name in ('sparse_forward_project', 'sparse_back_project'):
            self._replace(model, name, functools.partial(self._run_projection, model))

    def _replace(self, model, name, run):
        """Replace a method of the model by a function that calls ``run`` with the original method and its arguments."""
        original = getattr(model, name)

        @functools.wraps(original)
        def replacement(*args, **kwargs):
            return run(original, *args, **kwargs)
        setattr(model, name, replacement)
        self._replaced.append((model, name))

    def _run_projection(self, model, original, array, pixel_indices, **kwargs):
        self.work += self._projected(model, len(pixel_indices)) / self.unit
        return original(array, pixel_indices, **kwargs)

    def _run_step(self, step, original, *args, **kwargs):
        self._end_segment()
        self._start_segment(step)
        result = original(*args, **kwargs)
        self._end_segment()
        self._start_segment('preparation')
        return result

    def _run_statistics(self, original, error_sinogram, flat_recon, *args):
        """End an iteration, and record its error.  The time for the error does not count."""
        result = original(error_sinogram, flat_recon, *args)
        self.segments[-1]['step'] = 'iteration'
        self._end_segment()
        if self.reference is not None:
            self.errors.append(relative_error(flat_recon, self.reference, self.mask))
        self._start_segment('output')
        return result

    def _wait_for_gpus(self):
        for gpu in range(self.num_gpus):
            torch.cuda.synchronize(gpu)

    def _start_segment(self, step):
        self._wait_for_gpus()
        for gpu in range(self.num_gpus):
            torch.cuda.reset_peak_memory_stats(gpu)
        self.segments.append({'step': step})
        self.segment_work = self.work
        self.segment_start = time.perf_counter()

    def _end_segment(self):
        self._wait_for_gpus()
        gpus = range(self.num_gpus)
        self.segments[-1].update(
            seconds=time.perf_counter() - self.segment_start,
            work=self.work - self.segment_work,
            gpu_allocated_gib=[torch.cuda.max_memory_allocated(gpu) / GIB for gpu in gpus],
            gpu_reserved_gib=[torch.cuda.max_memory_reserved(gpu) / GIB for gpu in gpus])

    def result(self):
        """Return all measurements as a dict that can be written to a JSON file."""
        return {
            'seconds': sum(segment['seconds'] for segment in self.segments),
            'work': self.work,
            'gpu_allocated_gib': max((max(s['gpu_allocated_gib'], default=0) for s in self.segments), default=0),
            'gpu_reserved_gib': max((max(s['gpu_reserved_gib'], default=0) for s in self.segments), default=0),
            'host_gib': self.host.largest / GIB,
            'host_gib_at_start': self.host_at_start / GIB,
            'error_after_each_iteration': self.errors,
            'segments': self.segments,
        }


def environment():
    """Return the versions and the computer of this run as a dict."""
    folder = os.path.dirname(mbirtorch.__file__)
    commit = subprocess.run(['git', '-C', folder, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True)
    gpus = [torch.cuda.get_device_name(gpu) for gpu in range(torch.cuda.device_count())]
    return {'date': datetime.datetime.now().isoformat(timespec='seconds'), 'node': socket.gethostname(),
            'job': os.environ.get('SLURM_JOB_ID'), 'gpus': gpus, 'torch': torch.__version__,
            'mbirtorch': mbirtorch.__version__, 'commit': commit.stdout.strip() or None}
