"""Check the measures of measured_4d.py on a simulated spring, for which the true image is known.

Usage:
    python check_measured_4d.py <output_json> [--fixture_scale 3] --arms <arm> ...

The arms are those of measured_4d.py.  The simulated object is a plastic tube with a plastic rod in
its center, and an iron spring that expands between them.  The scan is small, so that one arm takes
about one minute on a CPU.  It has a cone beam, 16 views for each frame, beam hardening of the
metal, and photon noise.

With --fixture_scale, four plastic plates turn with the object outside the field of view, and
measured_4d.project_fixture estimates them in a volume of this width.

The script compares the held-out measures of each arm with the RMS error against the true image.
The error is given separately for the blocked voxels, whose rays nearly all meet the metal, and for
the other voxels.
"""
import argparse
import json
import tempfile

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import mbirtorch as mt
from mbirtorch.utilities import copy_ct_model

import measured_4d

VIEWS_PER_ROTATION, NUM_VIEWS = 48, 112
NUM_ROWS = NUM_CHANNELS = 48
PLASTIC_VALUE, METAL_VALUE = 0.02, 0.4   # In 1/mm.
THRESHOLDS = [0.01, 0.06]                # In 1/mm, for measured_4d.fixed_masks.
SATURATION = 1.2             # The largest attenuation that the metal can reach in a ray.
PHOTONS = 4000
ITERATIONS = 8
TUBE_RADII_MM, ROD_RADIUS_MM, HALF_LENGTH_MM = (8, 11), 2, 15
SPRING_RADIUS_MM, WIRE_RADIUS_MM, NUM_TURNS = 5, 0.6, 5
FIRST_LENGTH_MM = 10         # The length of the spring at rest.
START_ROTATION = 1.0         # The motion starts after this many rotations.
SPEED_MM = 5                 # The growth of the spring in one rotation.
PLATE_MM = (15, 23, 7)       # The inner and outer distance of the plates, and half of their width.
OBJECT_SCALE = 2.5           # The width of the volume that holds the plates.
DISTANCE = 1.5               # Voxels nearer to the metal than this count as metal.


def spring_model():
    """This function returns the cone beam model of the simulated scan."""
    angles = np.arange(NUM_VIEWS) * 2 * np.pi / VIEWS_PER_ROTATION
    model = mt.ConeBeamModel((NUM_VIEWS, NUM_ROWS, NUM_CHANNELS), angles,
                             source_detector_dist=600.0, source_iso_dist=350.0)
    model.set_params(no_warning=True, delta_det_channel=0.857, delta_det_row=0.857,
                     sharpness=measured_4d.SHARPNESS, positivity_flag=True, verbose=0)
    model.auto_set_recon_geometry(no_warning=True)
    return model


class Spring:
    """The true images of the plastic and of the spring."""

    def __init__(self, model):
        self.shape = tuple(model.get_params('recon_shape'))
        self.voxel_mm = model.get_params('delta_voxel')
        y, x, z = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * self.voxel_mm for n in self.shape],
                              indexing='ij')
        self.points = np.stack([y.ravel(), x.ravel(), z.ravel()], axis=1)
        self.radius = np.hypot(x, y)
        tube = (self.radius > TUBE_RADII_MM[0]) & (self.radius < TUBE_RADII_MM[1])
        inside = (tube | (self.radius < ROD_RADIUS_MM)) & (np.abs(z) < HALF_LENGTH_MM)
        self.plastic = (inside * PLASTIC_VALUE).astype(np.float32)

    def metal(self, view):
        """This function returns the image of the spring at one view."""
        length = FIRST_LENGTH_MM + SPEED_MM * max(0, view / VIEWS_PER_ROTATION - START_ROTATION)
        s = np.linspace(0, 1, 4000)
        turn = 2 * np.pi * NUM_TURNS * s
        wire = np.stack([SPRING_RADIUS_MM * np.sin(turn), SPRING_RADIUS_MM * np.cos(turn),
                         length * s - FIRST_LENGTH_MM], axis=1)
        distance, _ = cKDTree(wire).query(self.points, distance_upper_bound=2)
        share = np.clip((WIRE_RADIUS_MM - distance) / self.voxel_mm + 0.5, 0, 1)
        return (share * METAL_VALUE).reshape(self.shape).astype(np.float32)


def plate_sinogram(model):
    """This function returns the sinogram of the four plates."""
    wide = copy_ct_model(model, no_warning=True)
    wide.resize_recon_fov(OBJECT_SCALE, OBJECT_SCALE)
    voxel_mm, shape = wide.get_params(['delta_voxel', 'recon_shape'])
    y, x = np.meshgrid(*[np.abs(np.arange(n) - (n - 1) / 2) * voxel_mm for n in shape[:2]],
                       indexing='ij')
    inner, outer, half_width = PLATE_MM
    plates = np.zeros(shape, np.float32)
    for across, along in ((x, y), (y, x)):
        plates[(across > inner) & (across < outer) & (along < half_width)] = PLASTIC_VALUE
    return np.asarray(wide.forward_project(plates))


def simulate(model, spring, with_plates):
    """This function returns the measured sinogram.  Each view sees the spring at its own time."""
    angles = model.get_all_params()[0]['angles']
    sino = np.zeros((NUM_VIEWS, NUM_ROWS, NUM_CHANNELS), np.float32)
    for v in range(NUM_VIEWS):
        view_model = copy_ct_model(model, new_angles=angles[v:v + 1], no_warning=True)
        plastic = np.asarray(view_model.forward_project(spring.plastic))[0]
        metal = np.asarray(view_model.forward_project(spring.metal(v)))[0]
        sino[v] = plastic + SATURATION * (1 - np.exp(-metal / SATURATION))
    if with_plates:
        sino += plate_sinogram(model)
    counts = np.random.default_rng(measured_4d.SEED).poisson(PHOTONS * np.exp(-sino))
    return -np.log(np.maximum(counts, 1) / PHOTONS).astype(np.float32)


def true_errors(case, spring, recon, metal_mask):
    """This function returns the RMS error of the plastic in percent of its true value, for the
    blocked voxels and for the other ones, and the share of the blocked voxels."""
    squares, voxels = np.zeros(2), np.zeros(2)
    for t in range(1, len(case.slices) - 1):
        s = case.slices[t]
        metal = np.max([spring.metal(v) for v in (s.start, (s.start + s.stop) // 2, s.stop - 1)],
                       axis=0)
        free = ndimage.distance_transform_edt(metal == 0) > DISTANCE
        free &= spring.radius < TUBE_RADII_MM[1]
        free[:, :, :4] = free[:, :, -4:] = False
        misses = (case.project(t, metal_mask[t]) == 0).astype(np.float32)
        hits = np.asarray(case.projectors[t].back_project(misses))
        share = hits / np.asarray(case.projectors[t].back_project(np.ones_like(misses)))
        error = np.square(recon[t] - spring.plastic)
        for i, voxels_in in enumerate((free & (share < measured_4d.BLOCKED_SHARE),
                                       free & (share >= measured_4d.BLOCKED_SHARE))):
            squares[i] += error[voxels_in].sum()
            voxels[i] += voxels_in.sum()
    blocked, other = 100 * np.sqrt(squares / voxels) / PLASTIC_VALUE
    return dict(blocked=float(blocked), other=float(other),
                blocked_share=float(voxels[0] / voxels.sum()))


def main(output_json, arms, fixture_scale=None):
    model = spring_model()
    spring = Spring(model)
    sino, fixture = simulate(model, spring, fixture_scale is not None), None
    if fixture_scale is not None:
        fixture = measured_4d.project_fixture(sino, model, fixture_scale)
        fixture = fixture[np.arange(NUM_VIEWS) % VIEWS_PER_ROTATION]
        sino = sino - fixture
    measured_4d.EDGE_MM = 1.0    # The simulated scan is shorter than the measured one.
    case = measured_4d.MeasuredCase(sino, model, fixture, iterations=ITERATIONS)
    case.mace.set_params(no_warning=True, verbose=0)
    with tempfile.TemporaryDirectory() as folder:
        out = measured_4d.compare_arms(case, THRESHOLDS, arms, folder + '/recon')
        recons = {arm: np.load(f'{folder}/recon_{arm}.npy') for arm in out['measures']}
    _, metal = measured_4d.fixed_masks(recons['no_mar'], THRESHOLDS, case.margins)
    rows = {}
    for arm, recon in recons.items():
        measures = out['measures'][arm]
        rows[arm] = dict(true_errors(case, spring, recon, metal),
                         **{k: measured_4d.percent_rms(measures[k])
                            for k in ('free_smooth', 'near_smooth', 'metal_fitted')})
        print(arm, {k: round(v, 2) for k, v in rows[arm].items()}, flush=True)
    with open(output_json, 'w') as f:
        json.dump(rows, f, indent=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output_json')
    parser.add_argument('--fixture_scale', type=float, default=None)
    parser.add_argument('--arms', nargs='+', default=[])
    args = parser.parse_args()
    main(args.output_json, args.arms, args.fixture_scale)
