"""Simulated 4D scans of metal that moves inside a static plastic part.

This module extends mar_sim.py to metal that moves during the scan.  It uses the spectrum, the
materials, and the noise model of mar_sim.py.  Two objects are available:

    gear     an iron gear with ten teeth that turns in a round hole.
    spring   the section of an iron spring whose axis lies in the slice.  The spring compresses,
             so its wires move by different distances.

The outline of each metal part is a polygon, and its position is a function of time.  The
lengths of the rays through the polygons are computed in closed form.  Each view sees the metal
at its position at the time of that view.

All slices hold the same object, and each slice has its own noise.  The coordinates and units
are those of mar_sim.py.
"""
import numpy as np

import mar_sim

VOXEL_CM = 0.05
VIEWS_PER_ROTATION = 360

GEAR_CENTER_CM = (0.5, 0.3)
GEAR_ROOT_CM = 0.55       # The radius of the gear between the teeth.
GEAR_TIP_CM = 0.75        # The radius of the gear at the tip of the teeth.
GEAR_TEETH = 10

SPRING_START_CM = -1.2    # The x position of the wires at the fixed end of the spring.
SPRING_PITCH_CM = 0.5     # The distance between two wires before the compression.
SPRING_HALF_HEIGHT_CM = 0.6
SPRING_WIRES = 5          # The number of wires on each side of the axis.
WIRE_RADIUS_CM = 0.075


def _circle(x, y, radius, num_points=48):
    phi = 2 * np.pi * np.arange(num_points) / num_points
    # The polygon has the area of the circle.
    r = radius * np.sqrt(2 * np.pi / num_points / np.sin(2 * np.pi / num_points))
    return np.stack([x + r * np.cos(phi), y + r * np.sin(phi)], axis=1)


def _gear(angle):
    """This function returns the outline of the gear, turned by ``angle`` radians."""
    pitch = 2 * np.pi / GEAR_TEETH
    # Each tooth is a trapezoid.  The space between two teeth follows the root circle.
    corners = [(-0.25, GEAR_ROOT_CM), (-0.15, GEAR_TIP_CM), (0.15, GEAR_TIP_CM),
               (0.25, GEAR_ROOT_CM), (0.5, GEAR_ROOT_CM)]
    phi = np.array([(k + c) * pitch for k in range(GEAR_TEETH) for c, _ in corners]) + angle
    r = np.array([radius for _ in range(GEAR_TEETH) for _, radius in corners])
    return np.stack([GEAR_CENTER_CM[0] + r * np.cos(phi), GEAR_CENTER_CM[1] + r * np.sin(phi)],
                    axis=1)


def metal_outlines(name, displacement_cm):
    """This function returns the outlines of the metal parts as a list of arrays of shape
    (num_vertices, 2), in centimeters.  ``displacement_cm`` is the distance that the fastest
    point has moved since the start: the tip of a tooth, or the last wire of the spring."""
    if name == 'gear':
        return [_gear(displacement_cm / GEAR_TIP_CM)]
    if name == 'spring':
        pitch = SPRING_PITCH_CM - displacement_cm / (SPRING_WIRES - 1)
        return [_circle(SPRING_START_CM + k * pitch, side * SPRING_HALF_HEIGHT_CM, WIRE_RADIUS_CM)
                for k in range(SPRING_WIRES) for side in (-1, 1)]
    raise ValueError(f'unknown object {name!r}')


def plastic_disks(name):
    """This function returns the disks of the static plastic part.  The metal moves inside a
    hole of the part, so the plastic does not move."""
    body = [mar_sim.Disk('PMMA', 0.0, 0.0, 2.7), mar_sim.Disk('PMMA', -1.3, 1.6, 0.4, -1)]
    if name == 'gear':
        return body + [mar_sim.Disk('PMMA', *GEAR_CENTER_CM, 0.9, -1)]
    return body + [mar_sim.Disk('PMMA', -0.2, 0.0, 1.35, -1)]


def outline_lengths(outline, angles, positions):
    """This function returns the length of each ray inside a polygon, with shape (num_views,
    num_positions).  ``outline`` has shape (num_views, num_vertices, 2) and holds the polygon at
    the time of each view, in voxels.  The ray convention is that of mar_sim.py."""
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    u = outline[..., 0] * c - outline[..., 1] * s       # The detector position of each vertex.
    w = outline[..., 0] * s + outline[..., 1] * c       # The position along the ray.
    u2, w2 = np.roll(u, -1, axis=1), np.roll(w, -1, axis=1)
    total = np.zeros((len(angles), positions.size))
    for e in range(u.shape[1]):
        a, b, wa, wb = (v[:, e, None] for v in (u, u2, w, w2))
        crosses = (a <= positions) != (b <= positions)
        step = np.where(b == a, 1.0, b - a)
        total += np.where(crosses, np.sign(b - a) * (wa + (positions - a) / step * (wb - wa)), 0.0)
    return np.abs(total)


def outline_fraction(outline, num_rows, num_cols, samples=8):
    """This function returns the fraction of each voxel of one slice inside a polygon.  Each row
    of voxels is the mean of ``samples`` lines, and the coverage along each line is exact.
    ``outline`` has shape (num_vertices, 2), in voxels."""
    x, y = outline[:, 0], outline[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    lines = np.arange(num_rows * samples)
    lines = (lines + 0.5) / samples - 0.5 - (num_rows - 1) / 2.0
    edges = np.arange(num_cols + 1) - 0.5 - (num_cols - 1) / 2.0
    covered = np.zeros((lines.size, edges.size))        # The covered length left of each edge.
    for xa, ya, xb, yb in zip(x, y, x2, y2):
        hit = np.nonzero((ya <= lines) != (yb <= lines))[0]
        cross = xa + (lines[hit] - ya) / (yb - ya) * (xb - xa)
        covered[hit] += np.sign(yb - ya) * np.minimum(cross[:, None], edges[None, :])
    inside = np.abs(np.diff(covered, axis=1))
    return inside.reshape(num_rows, samples, num_cols).mean(axis=1)


def metal_fraction(name, displacement_cm, num_rows, num_cols):
    """This function returns the fraction of each voxel of one slice that metal fills."""
    return sum(outline_fraction(p / VOXEL_CM, num_rows, num_cols)
               for p in metal_outlines(name, displacement_cm))


def simulate(name, spectrum_name, voxels_per_frame, views_per_frame, num_views=540,
             num_channels=128, num_slices=8, photons=1e5, seed=0, rays_per_channel=4):
    """This function simulates one 4D scan.  ``voxels_per_frame`` is the distance, in voxels,
    that the fastest point of the metal moves during the ``views_per_frame`` views of one frame.
    The speed is constant.  The function returns a dict with these entries:

    angles; displacement_cm (the displacement of the fastest point at each view); measured (the
    noisy beam hardened sinogram); ideal (the plastic with its beam hardening, plus the moving
    metal with linear attenuation, plus the same noise); plastic_fraction (one slice);
    plastic_value and metal_value (the effective attenuation per voxel)."""
    energies, weights = mar_sim.spectrum(*mar_sim.SPECTRA[spectrum_name])
    angles = 2 * np.pi * np.arange(num_views) / VIEWS_PER_ROTATION
    displacement = voxels_per_frame * VOXEL_CM * np.arange(num_views) / views_per_frame

    phantom = dict(disks=plastic_disks(name))
    lengths = mar_sim.path_lengths(phantom, angles, num_channels, 1, VOXEL_CM, rays_per_channel)
    offsets = (np.arange(rays_per_channel) + 0.5) / rays_per_channel - 0.5
    positions = (np.arange(num_channels)[:, None] - (num_channels - 1) / 2.0 + offsets).ravel()
    parts = [np.stack(p) / VOXEL_CM for p in
             zip(*(metal_outlines(name, d) for d in displacement))]
    metal = sum(outline_lengths(p, angles, positions) for p in parts)
    lengths['Fe'] = metal.reshape(num_views, 1, num_channels, rays_per_channel)

    value = {m: mar_sim.effective_attenuation(lengths, m, energies, weights, VOXEL_CM)
             for m in ('PMMA', 'Fe')}
    transmitted = mar_sim.transmission(lengths, ['PMMA', 'Fe'], energies, weights, VOXEL_CM)
    plastic = -np.log(mar_sim.transmission(lengths, ['PMMA'], energies, weights, VOXEL_CM))
    shape = (num_views, num_slices, num_channels)
    counts = np.random.default_rng(seed).poisson(photons * np.broadcast_to(transmitted, shape))
    measured = -np.log(np.maximum(counts, 1) / photons)
    ideal = plastic + value['Fe'] * lengths['Fe'].mean(axis=-1) + (measured + np.log(transmitted))
    fraction = mar_sim.fractions(phantom, (num_channels, num_channels, 1), VOXEL_CM)['PMMA']
    return dict(angles=angles, displacement_cm=displacement, measured=measured.astype(np.float32),
                ideal=ideal.astype(np.float32), plastic_fraction=fraction[:, :, 0],
                plastic_value=value['PMMA'], metal_value=value['Fe'],
                min_transmission=float(transmitted.min()))
