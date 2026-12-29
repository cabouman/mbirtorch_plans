"""Check that the model of a measured 4D scan predicts its rays, and find the fixture around it.

Usage:
    python diagnose_measured_4d.py <dataset_dir> <output_json> --downsampling 2 --num_rows 520

The script uses only the first rotation, in which nothing moves, so a 3D reconstruction by MBIR is
enough.  It holds out views as measured_4d.py does, and it reports the errors at the rays that miss
the metal, for the views of the fit and for the held-out views.

The first step subtracts the fixture that measured_4d.project_fixture finds from all views, for each
scale in FIXTURE_SCALES.  The scale 0 means that the fixture stays in the scan.  The script prints
the scale with the smallest held-out error.  The second step uses this scale and changes one
property of the model in each case:

    reversed          the rotation has the opposite direction.
    channel_<d>       the detector is shifted by <d> pixels along its channels.

The output file holds these errors, the mean residual for each view angle and for groups of
channels, and the mean attenuation at the edges of the detector.
"""
import argparse
import json

import numpy as np
from scipy import ndimage

import mbirtorch as mt
from mbirtorch.utilities import copy_ct_model

from measured_4d import (HELD_OUT_STEP, OBJECT_RAY, SMOOTHING_PIXELS, fill_held_out, load_scan,
                         project_fixture, rms, views_per_rotation)

METAL_THRESHOLD = 0.06       # In 1/mm, as in measured_4d.py.
ITERATIONS = 20
FIXTURE_SCALES = (0, 2, 3, 4, 5, 6, 8)
CASES = ('reversed', 'channel_-2', 'channel_-1', 'channel_1', 'channel_2')
NUM_ANGLE_GROUPS = 12
NUM_CHANNEL_GROUPS = 26


def model_of_case(ct_model, angles, case):
    """This function returns the model of one case for the given angles."""
    model = copy_ct_model(ct_model, new_angles=-angles if case == 'reversed' else angles,
                          no_warning=True)
    # The solver converges better without positivity.  See positivity_divergence.py.
    model.set_params(no_warning=True, verbose=1, positivity_flag=False)
    kind, _, value = case.partition('_')
    if kind == 'channel':
        offset, pitch = model.get_params(['det_channel_offset', 'delta_det_channel'])
        model.set_params(no_warning=True, det_channel_offset=offset + float(value) * pitch)
    return model


def group_means(values, rays, axis, num_groups):
    """This function returns the mean over the chosen rays in equal groups along one axis."""
    pairs = zip(np.array_split(np.moveaxis(values, axis, 0), num_groups),
                np.array_split(np.moveaxis(rays, axis, 0), num_groups))
    return [float(v[r].mean()) if r.any() else None for v, r in pairs]


def test_case(model, sino, held_out):
    """This function reconstructs one rotation and returns the errors of the predicted rays."""
    filled = fill_held_out(sino, held_out)
    weights = np.array(mt.gen_weights(filled, weight_type='transmission_root'))
    weights[held_out] = 0
    recon, _ = model.recon(filled, weights=weights, max_iterations=ITERATIONS,
                           stop_threshold_change_pct=0, print_logs=False)
    recon = np.asarray(recon)
    residual = np.asarray(model.forward_project(recon)) - sino
    metal = ndimage.binary_dilation(recon > METAL_THRESHOLD).astype(np.float32)
    misses = np.asarray(model.forward_project(metal)) == 0
    rays = misses & (ndimage.uniform_filter(sino, (0, SMOOTHING_PIXELS, SMOOTHING_PIXELS))
                     > OBJECT_RAY)
    if not rays.any():
        raise ValueError('No ray misses the metal.  The reconstruction has probably diverged.')
    scale = 100 / float(sino[rays].mean())
    return dict(recon_shape=recon.shape, mean_attenuation=float(sino[rays].mean()),
                fit_error_pct=scale * rms(residual[~held_out][rays[~held_out]]),
                held_out_error_pct=scale * rms(residual[held_out][rays[held_out]]),
                held_out_error=rms(residual[held_out][rays[held_out]]),
                all_rays_error_pct=100 * rms(residual) / float(sino.mean()),
                largest_value=float(recon.max()),
                residual_by_angle=group_means(residual, rays, 0, NUM_ANGLE_GROUPS),
                attenuation_by_angle=group_means(sino, rays, 0, NUM_ANGLE_GROUPS),
                residual_by_channel=group_means(residual, rays, 2, NUM_CHANNEL_GROUPS))


def edge_attenuation(sino):
    """This function describes the attenuation at the edges of the detector.  An object that lies
    inside the field of view has no attenuation there."""
    by_angle = np.array_split(sino, NUM_ANGLE_GROUPS)
    return dict(mean_by_channel=sino.mean(axis=(0, 1)).tolist(),
                mean_by_row_group=[float(g.mean()) for g in np.array_split(sino, 28, axis=1)],
                share_of_object_rays_first_channel=float(np.mean(sino[:, :, 0] > OBJECT_RAY)),
                share_of_object_rays_last_channel=float(np.mean(sino[:, :, -1] > OBJECT_RAY)),
                first_channel_by_angle=[float(g[:, :, 0].mean()) for g in by_angle],
                last_channel_by_angle=[float(g[:, :, -1].mean()) for g in by_angle])


def diagnose(sino, ct_model, scales=FIXTURE_SCALES, cases=CASES):
    """This function runs both steps on the first rotation of a scan."""
    views = views_per_rotation(ct_model)
    sino, angles = sino[:views], np.asarray(ct_model.get_all_params()[0]['angles'])[:views]
    held_out = np.arange(views) % HELD_OUT_STEP == HELD_OUT_STEP // 2
    out = dict(edges=edge_attenuation(sino), scales={}, cases={})
    print('edges', {k: np.round(v, 3).tolist() for k, v in out['edges'].items()}, flush=True)

    def run(case, name, data, group):
        result = test_case(model_of_case(ct_model, angles, case), data, held_out)
        group[name] = result
        print(name, {k: np.round(v, 3).tolist() for k, v in result.items()
                     if not (isinstance(v, list) and None in v)}, flush=True)
        # The percentages of two scales do not compare, because the mean attenuation differs.
        return result['held_out_error']

    # The estimate of the fixture uses all views, as in measured_4d.py.  The later rotations have
    # the same angles, so the comparison of the arms never needs the fixture at an unseen angle.
    cleaned = {scale: sino - project_fixture(sino, ct_model, scale) if scale else sino
               for scale in scales}
    errors = {scale: run('as_loaded', f'fixture_{scale:g}', cleaned[scale], out['scales'])
              for scale in scales}
    out['best_scale'] = min(errors, key=errors.get)
    print('best fixture scale', out['best_scale'], flush=True)
    for case in cases:
        run(case, case, cleaned[out['best_scale']], out['cases'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset_dir')
    parser.add_argument('output_json')
    parser.add_argument('--downsampling', type=int, default=2)
    parser.add_argument('--num_rows', type=int, default=None)
    args = parser.parse_args()
    print('library under test:', mt.__file__, flush=True)
    sino, ct_model, _ = load_scan(args.dataset_dir, args.downsampling, args.num_rows)
    print({k: v for k, v in ct_model.get_all_params()[1].items() if np.size(v) < 10}, flush=True)
    out = diagnose(sino, ct_model)
    with open(args.output_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', args.output_json, flush=True)


if __name__ == '__main__':
    main()
