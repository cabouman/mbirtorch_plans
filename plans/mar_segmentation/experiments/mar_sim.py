"""Simulated beam hardened scans of plastic objects with metal parts.

The experiments in this folder use this module to test the segmentation step of metal artifact
reduction (MAR) in mbirtorch.  A phantom is a list of disks.  Each disk adds or removes one
material, such as PMMA or iron, in every slice.  A disk may move a little from slice to slice,
so that the slices differ.

The module makes a parallel-beam sinogram of a phantom in four steps:

1. It computes the length of each ray through each material in closed form.  Each detector
   channel is the average of several rays across its width.
2. It applies an X-ray spectrum to these lengths to get the transmitted intensity of each ray.
   It averages the intensities over the rays of a channel and takes the negative log.  This
   is the beam hardened sinogram without noise.
3. It draws Poisson counts to add noise.
4. It also makes an ideal sinogram, which a perfect metal artifact reduction would produce.
   The ideal sinogram keeps the beam hardening of the plastic and makes the metal attenuate
   linearly.  It has the same noise as the measured sinogram.

The module also returns the fraction of each material in each voxel.  These fractions give the
true segmentation and the true image.

Units: a length is a number of voxels, and an attenuation value is per voxel.  The
argument ``voxel_cm`` converts a voxel to centimeters.  Disk positions and radii are in
centimeters, measured from the center of the volume.  The x axis runs along the columns of
the reconstruction and the y axis along its rows.
"""
from dataclasses import dataclass

import numpy as np
import xraydb

# Each material is a chemical formula and a density in g/cm^3.
MATERIALS = {'PMMA': ('C5H8O2', 1.19),
             'water': ('H2O', 1.00),
             'Al': ('Al', 2.70),
             'Ti': ('Ti', 4.51),
             'Fe': ('Fe', 7.87)}

# The materials that count as metal.  Every other material counts as plastic.
METALS = ('Al', 'Ti', 'Fe')

# The side of a voxel in centimeters.
VOXEL_CM = 0.075


@dataclass
class Disk:
    """One disk of a phantom.  ``sign`` is +1 to add the material and -1 to remove it.  The
    center moves by ``shift_cm`` per slice, measured from the middle slice."""
    material: str
    x_cm: float
    y_cm: float
    radius_cm: float
    sign: int = 1
    shift_cm: tuple = (0.0, 0.0)

    def center(self, slice_index, num_slices):
        offset = slice_index - (num_slices - 1) / 2.0
        return self.x_cm + self.shift_cm[0] * offset, self.y_cm + self.shift_cm[1] * offset


def part_in(material, host, x_cm, y_cm, radius_cm, shift_cm=(0.0, 0.0)):
    """This function returns the two disks that put a part of ``material`` inside ``host``:
    a disk that adds the part and a disk that removes the same region from the host."""
    return [Disk(material, x_cm, y_cm, radius_cm, +1, shift_cm),
            Disk(host, x_cm, y_cm, radius_cm, -1, shift_cm)]


def _wire_ring(material, host, num_wires, ring_radius_cm, wire_radius_cm, shift_cm):
    """This function returns the disks of ``num_wires`` thin wires on a circle."""
    disks = []
    for k in range(num_wires):
        angle = 2 * np.pi * (k + 0.25) / num_wires
        disks += part_in(material, host, ring_radius_cm * np.cos(angle),
                         ring_radius_cm * np.sin(angle), wire_radius_cm, shift_cm)
    return disks


# The phantoms.  Each is a PMMA cylinder of radius 4 cm with holes and metal parts.
PHANTOMS = {
    # Two iron rods of 7 mm and 5 mm diameter and one air hole.
    'rods': dict(num_metal=1, disks=[
        Disk('PMMA', 0.0, 0.0, 4.0),
        Disk('PMMA', -1.6, 1.4, 0.8, -1),
        *part_in('Fe', 'PMMA', 1.6, 0.2, 0.35, shift_cm=(0.02, 0.0)),
        *part_in('Fe', 'PMMA', -0.9, -1.6, 0.25, shift_cm=(0.0, 0.02))]),
    # Eight iron wires of 1 mm diameter on a circle, as in the section of a spring, and one
    # iron rod of 3 mm diameter.
    'wires': dict(num_metal=1, disks=[
        Disk('PMMA', 0.0, 0.0, 4.0),
        Disk('PMMA', -0.5, 2.6, 0.5, -1),
        *_wire_ring('Fe', 'PMMA', 8, 2.0, 0.05, shift_cm=(0.015, 0.0)),
        *part_in('Fe', 'PMMA', 0.3, -0.2, 0.15, shift_cm=(0.0, 0.015))]),
    # An aluminum rod of 10 mm diameter and an iron rod of 5 mm diameter.
    'two_metals': dict(num_metal=2, disks=[
        Disk('PMMA', 0.0, 0.0, 4.0),
        Disk('PMMA', 0.2, 2.4, 0.6, -1),
        *part_in('Al', 'PMMA', 1.4, 0.6, 0.5, shift_cm=(0.02, 0.0)),
        *part_in('Fe', 'PMMA', -1.4, -0.7, 0.25, shift_cm=(0.0, 0.02))]),
    # An iron rod of 14 mm diameter and an iron rod of 4 mm diameter.
    'large_metal': dict(num_metal=1, disks=[
        Disk('PMMA', 0.0, 0.0, 4.0),
        Disk('PMMA', -1.8, 1.8, 0.6, -1),
        *part_in('Fe', 'PMMA', 0.6, 0.0, 0.7, shift_cm=(0.02, 0.0)),
        *part_in('Fe', 'PMMA', -2.2, -1.0, 0.2, shift_cm=(0.0, 0.02))]),
    # The 14 mm iron rod of large_metal and an aluminum rod of 10 mm diameter.  At 150 kV, the
    # bright streaks of the iron rod reach the attenuation of aluminum.
    'iron_aluminum': dict(num_metal=2, disks=[
        Disk('PMMA', 0.0, 0.0, 4.0),
        Disk('PMMA', -1.8, 1.8, 0.6, -1),
        *part_in('Fe', 'PMMA', 0.6, 0.0, 0.7, shift_cm=(0.02, 0.0)),
        *part_in('Al', 'PMMA', -1.6, -1.6, 0.5, shift_cm=(0.0, 0.02))]),
}

# The spectra: tube voltage in kV, filter material, and filter thickness in mm.
SPECTRA = {'200kV_Cu0.9mm': (200.0, 'Cu', 0.9),
           '150kV_Al1mm': (150.0, 'Al', 1.0)}


def spectrum(kv, filter_material, filter_mm, be_mm=1.0, csi_mm=0.6, num_energies=150):
    """This function returns the energies in keV and the detected weight of each energy.

    The model is the one of surveys/beam_hardening/experiments/bh_physics_sim.py: a Kramers
    bremsstrahlung spectrum without characteristic lines, filtered by beryllium and the added
    filter, and an energy-integrating CsI detector.  The weights sum to 1.
    """
    energies = np.linspace(8.0, kv - 0.5, num_energies)
    counts = (kv - energies) / energies
    counts *= np.exp(-xraydb.material_mu('Be', energies * 1e3, density=1.85) * be_mm / 10.0)
    counts *= np.exp(-xraydb.material_mu(filter_material, energies * 1e3) * filter_mm / 10.0)
    absorbed = 1.0 - np.exp(-xraydb.material_mu('CsI', energies * 1e3, density=4.51) * csi_mm / 10.0)
    weights = counts * energies * absorbed
    return energies, weights / weights.sum()


def attenuation_per_voxel(material, energies, voxel_cm):
    """This function returns the linear attenuation of ``material`` at each energy, per voxel."""
    formula, density = MATERIALS[material]
    return xraydb.material_mu(formula, energies * 1e3, density=density) * voxel_cm


def _chords(disk, angles, channel_positions, slice_index, num_slices, voxel_cm):
    """This function returns the length in voxels of each ray through one disk, with shape
    (num_views, num_positions).  The ray at view angle a and detector position u is the set of
    points (x, y) with x cos(a) - y sin(a) = u, which is the convention of mbirtorch's
    parallel-beam projector."""
    x_cm, y_cm = disk.center(slice_index, num_slices)
    x, y, radius = x_cm / voxel_cm, y_cm / voxel_cm, disk.radius_cm / voxel_cm
    u_center = x * np.cos(angles) - y * np.sin(angles)
    distance = channel_positions[None, :] - u_center[:, None]
    return 2.0 * np.sqrt(np.maximum(radius ** 2 - distance ** 2, 0.0))


def path_lengths(phantom, angles, num_channels, num_slices, voxel_cm, rays_per_channel=4):
    """This function returns a dict that maps each material to its ray lengths in voxels.

    Each array has shape (num_views, num_slices, num_channels, rays_per_channel).  The rays of
    one channel are spread evenly over its width.
    """
    channel_centers = np.arange(num_channels) - (num_channels - 1) / 2.0
    offsets = (np.arange(rays_per_channel) + 0.5) / rays_per_channel - 0.5
    positions = (channel_centers[:, None] + offsets[None, :]).ravel()
    lengths = {}
    for disk in phantom['disks']:
        if disk.material not in lengths:
            lengths[disk.material] = np.zeros((len(angles), num_slices, positions.size))
        for k in range(num_slices):
            lengths[disk.material][:, k] += disk.sign * _chords(disk, angles, positions, k,
                                                                num_slices, voxel_cm)
    shape = (len(angles), num_slices, num_channels, rays_per_channel)
    # Rounding can leave a tiny negative length where a hole meets the edge of its host.
    return {m: np.maximum(v, 0.0).reshape(shape) for m, v in lengths.items()}


def transmission(lengths, materials, energies, weights, voxel_cm, views_per_chunk=16,
                 average_logs=False):
    """This function returns the fraction of the detected energy that passes through
    ``materials``, averaged over the rays of each channel.  The shape is (num_views,
    num_slices, num_channels).  If ``average_logs`` is True, the average is the geometric mean,
    so that the negative log of the result is the mean of the negative logs of the rays.  The
    sinogram then has no nonlinear partial volume effect."""
    mus = {m: attenuation_per_voxel(m, energies, voxel_cm) for m in materials}
    first = lengths[materials[0]]
    out = np.zeros(first.shape[:3])
    for v0 in range(0, first.shape[0], views_per_chunk):
        exponent = np.zeros(first[v0:v0 + views_per_chunk].shape + (energies.size,))
        for m in materials:
            exponent += lengths[m][v0:v0 + views_per_chunk][..., None] * mus[m]
        per_ray = np.exp(-exponent) @ weights
        if average_logs:
            out[v0:v0 + views_per_chunk] = np.exp(np.log(per_ray).mean(axis=-1))
        else:
            out[v0:v0 + views_per_chunk] = per_ray.mean(axis=-1)
    return out


def effective_attenuation(lengths, material, energies, weights, voxel_cm):
    """This function returns the attenuation per voxel that best fits the beam hardened
    projections of ``material`` alone as a linear function of the ray length.  The fit is least
    squares through the origin over the rays of the phantom that meet the material."""
    single = {material: lengths[material]}
    y = -np.log(transmission(single, [material], energies, weights, voxel_cm))
    length = lengths[material].mean(axis=-1)
    hit = length > 0
    return float(np.sum(y[hit] * length[hit]) / np.sum(length[hit] ** 2))


def fractions(phantom, recon_shape, voxel_cm, samples_per_side=8):
    """This function returns a dict that maps each material to the fraction of each voxel that
    it fills, with the shape of the reconstruction (rows, columns, slices)."""
    num_rows, num_cols, num_slices = recon_shape
    sub = (np.arange(samples_per_side) + 0.5) / samples_per_side - 0.5
    # Sample points: x follows the column index and y the row index, both centered.
    xs = (np.arange(num_cols) - (num_cols - 1) / 2.0)[:, None] + sub[None, :]
    ys = (np.arange(num_rows) - (num_rows - 1) / 2.0)[:, None] + sub[None, :]
    x_grid = xs.ravel()[None, :]                                  # (1, cols * n)
    y_grid = ys.ravel()[:, None]                                  # (rows * n, 1)
    out = {}
    for disk in phantom['disks']:
        if disk.material not in out:
            out[disk.material] = np.zeros(recon_shape)
        for k in range(num_slices):
            x_cm, y_cm = disk.center(k, num_slices)
            inside = ((x_grid - x_cm / voxel_cm) ** 2 + (y_grid - y_cm / voxel_cm) ** 2
                      <= (disk.radius_cm / voxel_cm) ** 2)
            area = inside.reshape(num_rows, samples_per_side, num_cols, samples_per_side)
            out[disk.material][:, :, k] += disk.sign * area.mean(axis=(1, 3))
    return {m: np.clip(v, 0.0, 1.0) for m, v in out.items()}


def simulate(phantom_name, spectrum_name, num_views=256, num_channels=128, num_slices=8,
             voxel_cm=VOXEL_CM, photons=1e5, seed=0, rays_per_channel=4, average_logs=False):
    """This function simulates one scan.  ``photons`` is the mean count of a ray that meets
    nothing.  If it is None, the scan has no noise.  ``rays_per_channel`` is the number of rays
    averaged in each detector channel.  With one ray, the sinogram has no error from the
    averaging of intensities across the edge of a metal part.  If ``average_logs`` is True, the
    measured sinogram averages the negative logs of the rays of a channel instead of their
    intensities, so it has no nonlinear partial volume effect.  The function returns a dict
    with these entries:

    angles, measured (the noisy beam hardened sinogram), clean (the same without noise),
    ideal (the sinogram of a perfect metal artifact reduction, with the same noise),
    fractions (the material fractions of each voxel), plastics and metals (the material names
    of each kind, metals in order of increasing attenuation), attenuation (the effective
    attenuation per voxel of each material), true_image (the fractions times the effective
    attenuation), num_metal, plastic_part (the sinogram of the plastic alone, with its beam
    hardening and without noise), and plastic_linear (the sinogram of the plastic alone at its
    effective attenuation).
    """
    phantom = PHANTOMS[phantom_name]
    energies, weights = spectrum(*SPECTRA[spectrum_name])
    angles = np.linspace(0.0, np.pi, num_views, endpoint=False)
    lengths = path_lengths(phantom, angles, num_channels, num_slices, voxel_cm,
                           rays_per_channel=rays_per_channel)
    materials = list(lengths)
    plastics = [m for m in materials if m not in METALS]
    metals = [m for m in materials if m in METALS]

    attenuation = {m: effective_attenuation(lengths, m, energies, weights, voxel_cm)
                   for m in materials}
    metals.sort(key=lambda m: attenuation[m])

    transmitted = transmission(lengths, materials, energies, weights, voxel_cm,
                               average_logs=average_logs)
    clean = -np.log(transmitted)
    if photons is None:
        measured = clean
    else:
        rng = np.random.default_rng(seed)
        counts = np.maximum(rng.poisson(photons * transmitted), 1)
        measured = -np.log(counts / photons)

    # The ideal sinogram keeps the beam hardening of the plastic, because the plastic-metal
    # correction of mbirtorch does not model it.  The metal attenuates linearly at its
    # effective attenuation.  The noise of the measured sinogram is added.
    plastic_part = -np.log(transmission(lengths, plastics, energies, weights, voxel_cm))
    metal_part = sum(attenuation[m] * lengths[m].mean(axis=-1) for m in metals)
    plastic_linear = sum(attenuation[m] * lengths[m].mean(axis=-1) for m in plastics)
    ideal = plastic_part + metal_part + (measured - clean)

    recon_shape = (num_channels, num_channels, num_slices)
    frac = fractions(phantom, recon_shape, voxel_cm)
    true_image = sum(frac[m] * attenuation[m] for m in materials)
    return dict(angles=angles, measured=measured.astype(np.float32),
                clean=clean.astype(np.float32), ideal=ideal.astype(np.float32),
                fractions=frac, plastics=plastics, metals=metals, attenuation=attenuation,
                true_image=true_image.astype(np.float32), num_metal=phantom['num_metal'],
                energies=energies, spectrum_weights=weights,
                plastic_part=plastic_part.astype(np.float32),
                plastic_linear=plastic_linear.astype(np.float32))
