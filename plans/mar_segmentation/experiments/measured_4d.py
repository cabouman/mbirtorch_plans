"""Compare metal artifact reduction methods on a measured 4D scan of the NSI scanner.

Usage:
    python measured_4d.py overview <dataset_dir> <output_dir> --downsampling 2
    python measured_4d.py arms <dataset_dir> <output_dir> --first_frame 6 --num_frames 24 \
        --plastic_value 0.02 --arms no_mar otsu weights_fixed_10

The script needs the mbirtorch branch 4dbhc, which has the beam hardening correction for 4D scans.
It writes numbers to <output_dir>/<command>_<tag>.json, and it writes no image.

The command overview reconstructs all time frames without metal artifact reduction (MAR).  It
reports when the scan changes, the values in the reconstruction, how far the metal moves, and how
much of the metal Otsu's method finds.

The command arms compares reconstructions by MACE4DModel, which differ only in the sinogram or in
the weights.  Every arm uses transmission-root weights unless its name starts with weights:

    no_mar             the measured sinogram.
    otsu               the correction of the branch, with Otsu's masks of the no_mar arm.
    fixed              the same correction, with the masks of fixed_masks below.
    weights_none       the measured sinogram with transmission weights and no use of the metal.
    weights_otsu_<g>   the measured sinogram with the weights of gen_weights_mar for gamma = <g>.
                       The metal rays come from Otsu's mask of each frame of the no_mar arm.
    weights_fixed_<g>  the same, with the metal mask of fixed_masks.
    both_fixed_<g>     the sinogram of the arm fixed with the weights of the arm weights_fixed_<g>.

A measured scan has no true image, so the script leaves out every HELD_OUT_STEP-th view.  Each arm
then predicts these views, and the script compares the prediction with the measurement.  It uses two
measures, and the rays of each measure are the same for all arms:

    rays that miss the metal   These rays have little beam hardening, so an error there comes from
                               artifacts, from motion within the frame, or from noise.  This
                               measure does not see the voxels that lie behind metal in almost all
                               views.
    rays through the metal     The measured value of such a ray is a smooth function of its plastic
                               and metal attenuation.  The script fits this function to each arm.
                               The rest of the error comes from a wrong metal shape or from wrong
                               values of the voxels behind the metal.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy import ndimage

import mbirtorch as mt
import mbirtorch.preprocess as mtp
import mbirtorch.preprocess.beam_hardening_4d as bh4
from mbirtorch.preprocess.recon_utils import apply_cylindrical_mask, multi_threshold_otsu
from mbirtorch.utilities import construct_time_frame_models, copy_ct_model

SEED = 0
SHARPNESS = 1.0              # The setting of Lilly_recon_4d.py.
MAX_ITERATIONS = 10          # The default of MACE4DModel.recon.
MAR_WEIGHTS_BETA = 1.0       # The default of gen_weights_mar.
# The settings of the fit are the defaults of correct_sino_plastic_metal_4d.
FIT_SETTINGS = dict(order=3, alpha=1, beta=0.002, gamma=0.1, num_constraint_update_iter=10)

METAL_OVER_PLASTIC = 3.0     # The metal threshold of fixed_masks, over the plastic value.
OBJECT_OVER_PLASTIC = 0.5    # The threshold between air and plastic, over the plastic value.

HELD_OUT_STEP = 8            # One view in eight is held out.
OBJECT_RAY = 0.05            # A ray with a larger attenuation meets the object.
NEAR_METAL_MM = 1.5          # The width of the band of rays next to the metal, at the isocenter.
SMOOTHING_PIXELS = 5         # The width of the average that reduces the noise of the residual.
BLOCKED_SHARE = 0.1          # A voxel is blocked if a smaller share of its rays misses the metal.

HISTOGRAM_STEP = 0.0025      # The bin width of the value histogram, in 1/mm.
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def load_scan(dataset_dir, downsampling):
    """This function returns the sinogram of an NSI scan and its cone beam model."""
    sino, ct_model = mtp.nsi.get_sino_and_model(
        dataset_dir, downsample_factor=(downsampling, downsampling), auto_crop=True)
    ct_model.set_params(sharpness=SHARPNESS, positivity_flag=True, verbose=0)
    return np.asarray(sino, dtype=np.float32), ct_model


def rms(values):
    """This function returns the root mean square of an array, or None for an empty array."""
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64)))) if values.size else None


def fixed_masks(recon, plastic_value, margins):
    """This function returns the plastic mask and the metal mask of a 4D reconstruction.  Metal is
    every voxel above METAL_OVER_PLASTIC times the plastic value, and every voxel that shares a
    face with one.  Plastic is every other voxel above OBJECT_OVER_PLASTIC times the plastic
    value."""
    plastic, metal = np.zeros(recon.shape, bool), np.zeros(recon.shape, bool)
    for t, volume in enumerate(recon):
        masked = apply_cylindrical_mask(volume, **margins)
        metal[t] = ndimage.binary_dilation(masked > METAL_OVER_PLASTIC * plastic_value)
        plastic[t] = (masked > OBJECT_OVER_PLASTIC * plastic_value) & ~metal[t]
    return plastic, metal


def segmentation_margins(recon_shape):
    """This function returns the default margins of segment_plastic_metal_4d."""
    num_rows, num_cols, num_slices = recon_shape
    end = max(2, min(10, num_slices // 25))
    return dict(radial_margin=max(2, min(10, min(num_rows, num_cols) // 25)),
                top_margin=end, bottom_margin=end)


class MeasuredCase:
    """A range of time frames of a measured scan, with the models and settings that all arms share.

    Attributes: sino (the sinogram of the range), mace (the 4D model), slices (the views of each
    frame), projectors (one model for each frame, used only to project images), and
    views_per_rotation.
    """

    def __init__(self, sino, ct_model, first_frame=0, num_frames=None):
        _, slices = construct_time_frame_models(ct_model)
        last = len(slices) if num_frames is None else min(len(slices), first_frame + num_frames)
        views = slice(slices[first_frame].start, slices[last - 1].stop)
        angles = np.asarray(ct_model.get_all_params()[0]['angles'])[views]
        self.sino = sino[views]
        self.mace = mt.MACE4DModel(copy_ct_model(ct_model, new_angles=angles))
        self.mace.set_params(no_warning=True, verbose=1)
        self.slices = self.mace.view_slices
        self.projectors, _ = construct_time_frame_models(self.mace.ct_model)
        self.views_per_rotation = int(round(2 * np.pi / np.median(np.abs(np.diff(angles)))))
        self.voxel_mm = float(ct_model.get_params('delta_voxel'))
        self.margins = segmentation_margins(self.mace.recon_shape)
        print(f'{len(self.slices)} frames of {self.slices[0].stop - self.slices[0].start} views, '
              f'sinogram {self.sino.shape}, volume {self.mace.recon_shape}, '
              f'voxel {self.voxel_mm:.4f} mm', flush=True)

    def reconstruct(self, frames, weights, held_out=None):
        """This function returns the 4D reconstruction of a list with one sinogram for each frame.
        ``weights`` holds the weights of each frame.  The function gives the views in
        ``held_out`` the weight zero."""
        for t, model in enumerate(self.mace.model_list):
            model.set_params(no_warning=True, auto_regularize_flag=True)
            model.auto_set_regularization_params(self.sino[self.slices[t]], weights[t])
            model.set_params(no_warning=True, auto_regularize_flag=False)
        if held_out is not None:
            weights = [w * ~held_out[s][:, None, None] for w, s in zip(weights, self.slices)]
        start = time.time()
        recon, info = self.mace._recon_frames(frames, weights, max_iterations=MAX_ITERATIONS,
                                              stop_threshold_change_pct=0, seed=SEED)
        print(f'  {time.time() - start:.0f} s, last change '
              f"{info['timing'][-1]['consensus_change_pct']:.2f}%", flush=True)
        return recon, info

    def fix_denoiser(self, info):
        """This function keeps the denoiser settings of a finished reconstruction for all later
        ones."""
        settings = info['recon_params']
        self.mace.set_params(no_warning=True,
                             sigma_noise=float(settings['denoiser sigma (global)']),
                             sigma_x=float(settings['denoiser sigma_x']),
                             auto_regularize_flag=False)

    def project(self, t, volume):
        """This function projects a volume onto the views of frame t."""
        return np.asarray(self.projectors[t].forward_project(np.asarray(volume, np.float32)))

    def in_frames(self, sinogram):
        """This function returns a list with the views of each frame."""
        return [sinogram[s] for s in self.slices]


def scan_changes(case):
    """This function compares each view with the view one rotation later, which has the same angle.
    It returns the RMS difference in each step between frames, in percent of the RMS attenuation.
    A constant value means that only noise differs."""
    lag, step = case.views_per_rotation, case.slices[1].start - case.slices[0].start
    size = rms(case.sino)
    return [100 * rms(case.sino[v + lag:v + lag + step] - case.sino[v:v + step]) / size
            for v in range(0, len(case.sino) - lag - step + 1, step)]


def metal_motion(recon, metal, voxel_mm):
    """This function describes the motion of the metal along the rotation axis.  For each frame it
    finds the slices below which the shares QUANTILES of the metal lie.  Two frames apart, frames
    share no view, so the change of these slices over two frames is the motion during one frame."""
    positions, content = [], []
    for volume, mask in zip(recon, metal):
        profile = np.where(mask, volume, 0).sum(axis=(0, 1), dtype=np.float64)
        content.append(float(profile.sum()) * voxel_mm ** 3)
        share = np.cumsum(profile) / max(profile.sum(), 1e-30)
        positions.append([float(np.interp(q, share, np.arange(len(share)))) for q in QUANTILES])
    overlap = [float(2 * np.sum(a & b) / max(a.sum() + b.sum(), 1))
               for a, b in zip(metal[:-2], metal[2:])]
    return dict(quantiles=QUANTILES, slice_of_quantile=positions,
                motion_in_one_frame_voxels=(np.array(positions[2:]) - positions[:-2]).tolist(),
                mask_overlap_after_one_frame=overlap, metal_content=content)


def value_histogram(recon, margins):
    """This function returns the number of voxels in each bin of width HISTOGRAM_STEP, over all
    frames.  Bin 0 starts at zero."""
    top = float(recon.max())
    counts = np.zeros(int(top / HISTOGRAM_STEP) + 1, np.int64)
    for volume in recon:
        masked = apply_cylindrical_mask(volume, **margins)
        counts += np.bincount((masked[masked > 0] / HISTOGRAM_STEP).astype(int),
                              minlength=len(counts))
    return counts.tolist()


def otsu_thresholds(recon, margins, num_metal=1):
    """This function returns the thresholds of segment_plastic_metal_4d."""
    masked = np.stack([apply_cylindrical_mask(v, **margins) for v in recon])
    return [float(t) for t in multi_threshold_otsu(masked, classes=num_metal + 2)]


def compare_masks(recon, otsu_metal, fixed_metal):
    """This function returns the share of the metal of fixed_masks that Otsu's masks hold, by
    attenuation, and the ratio of the two volumes."""
    in_fixed = float(recon[fixed_metal].sum(dtype=np.float64))
    in_both = float(recon[fixed_metal & otsu_metal].sum(dtype=np.float64))
    return dict(share_of_fixed_in_otsu=in_both / max(in_fixed, 1e-30),
                volume_otsu_over_fixed=float(otsu_metal.sum() / max(fixed_metal.sum(), 1)))


def overview(case, plastic_value):
    """This function reconstructs all frames without MAR and returns the numbers of the command
    overview."""
    weights = np.asarray(mt.gen_weights(case.sino, weight_type='transmission_root'))
    out = dict(scan_changes_pct=scan_changes(case))
    recon, info = case.reconstruct(case.in_frames(case.sino), case.in_frames(weights))
    out['last_change_pct'] = info['timing'][-1]['consensus_change_pct']
    out['histogram'] = value_histogram(recon, case.margins)
    out['otsu_thresholds'] = {n: otsu_thresholds(recon, case.margins, n) for n in (1, 2)}
    _, metal = fixed_masks(recon, plastic_value, case.margins)
    otsu_metal = bh4.segment_plastic_metal_4d(recon, 1)[1][0]
    out['masks'] = compare_masks(recon, otsu_metal, metal)
    out['motion'] = metal_motion(recon, metal, case.voxel_mm)
    out['motion_otsu'] = metal_motion(recon, otsu_metal, case.voxel_mm)
    out['metal_ray_share'] = [float(np.mean(case.project(t, m) > 0)) for t, m in enumerate(metal)]
    out['largest_attenuation'] = float(case.sino.max())
    return out, recon


def fill_held_out(sino, held_out):
    """This function replaces each held-out view with the mean of its two neighbors.  The direct
    reconstruction that starts each arm uses all views, so it must not see the held-out ones."""
    filled = sino.copy()
    for v in np.flatnonzero(held_out):
        neighbors = [n for n in (v - 1, v + 1) if 0 <= n < len(sino)]
        filled[v] = np.mean(sino[neighbors], axis=0)
    return filled


def fit_hardening(plastic_part, metal_part, measured):
    """This function fits the measured attenuation of rays through metal by a polynomial in their
    plastic and metal attenuation.  It returns the fitted attenuation of each ray."""
    p, m = plastic_part.astype(np.float64), metal_part.astype(np.float64)
    terms = np.stack([p, m, m ** 2, m ** 3, p * m, p * m ** 2], axis=1)
    coefficients = np.linalg.lstsq(terms.T @ terms, terms.T @ measured, rcond=None)[0]
    return terms @ coefficients


class HeldOutRays:
    """The measured rays of the held-out views, and the classes of rays that the measures use."""

    def __init__(self, case, held_out, metal):
        self.case, self.metal = case, metal
        self.views, self.measured, self.classes = {}, {}, {}
        near = NEAR_METAL_MM / case.voxel_mm
        # The first and last frames have a neighbor on one side only, so they are left out.
        for t in range(1, len(case.slices) - 1):
            s = case.slices[t]
            # Each view belongs to two frames.  The frame with the nearer center predicts it.
            quarter = (s.stop - s.start) // 4
            middle = np.arange(s.start + quarter, s.stop - quarter)
            views = middle[held_out[middle]] - s.start
            shadow = case.project(t, metal[t])[views] > 0
            measured = case.sino[s][views]
            smooth = ndimage.uniform_filter(measured, (0, SMOOTHING_PIXELS, SMOOTHING_PIXELS))
            meets_object = smooth > OBJECT_RAY
            distance = np.stack([ndimage.distance_transform_edt(~v) if v.any()
                                 else np.full(v.shape, np.inf) for v in shadow])
            free = meets_object & (distance > 1.5)
            self.views[t], self.measured[t] = views, measured
            self.classes[t] = dict(free=free, near=free & (distance <= near), metal=shadow)

    @staticmethod
    def smooth(residual, rays):
        """This function averages the residual over the rays of a class in a small square around
        each ray."""
        size = (0, SMOOTHING_PIXELS, SMOOTHING_PIXELS)
        weight = ndimage.uniform_filter(rays.astype(np.float32), size)
        total = ndimage.uniform_filter(np.where(rays, residual, 0).astype(np.float32), size)
        return total[rays] / weight[rays]

    def measure(self, recon):
        """This function returns the errors of a reconstruction at the held-out rays, in percent of
        the mean attenuation of the class of rays.  It also returns the predicted over the measured
        attenuation at the rays that meet the metal."""
        squares, scale, metal_rays = {}, [], []
        for t, views in self.views.items():
            metal_part = self.case.project(t, np.where(self.metal[t], recon[t], 0))[views]
            plastic_part = self.case.project(t, np.where(self.metal[t], 0, recon[t]))[views]
            predicted = metal_part + plastic_part
            residual, classes = predicted - self.measured[t], self.classes[t]
            scale.append((self.measured[t][classes['free']].sum(dtype=np.float64),
                          classes['free'].sum()))
            for name in ('free', 'near'):
                rays = classes[name]
                squares.setdefault(name, []).append(
                    (np.square(residual[rays], dtype=np.float64).sum(), rays.sum()))
                smooth = np.square(self.smooth(residual, rays), dtype=np.float64)
                squares.setdefault(name + '_smooth', []).append((smooth.sum(), rays.sum()))
            metal_rays.append([a[classes['metal']]
                               for a in (plastic_part, metal_part, self.measured[t])])
        total, count = np.sum(scale, axis=0)
        percent = 100 * count / total
        out = {k: float(percent * np.sqrt(np.sum(v, axis=0)[0] / max(np.sum(v, axis=0)[1], 1)))
               for k, v in squares.items()}
        for name in ('free_smooth', 'near_smooth'):
            out[name + '_per_frame'] = [float(percent * np.sqrt(a / max(n, 1)))
                                        for a, n in squares[name]]
        plastic_part, metal_part, measured = [np.concatenate(a) for a in zip(*metal_rays)]
        out['metal_rays_predicted_over_measured'] = float((plastic_part + metal_part).sum()
                                                          / measured.sum())
        out['metal_rays_fitted'] = 100 * (rms(measured - fit_hardening(plastic_part, metal_part,
                                                                       measured))
                                          / float(measured.mean()))
        return out

    def repeat_difference(self):
        """This function measures the noise floor.  It compares each held-out view with the view
        one rotation later on the rays that miss the metal in both.  The result has the units of
        ``measure``.  It is too large where the object moved in between."""
        case, squares, total, count = self.case, [], 0.0, 0
        for t, views in self.views.items():
            later = views + case.slices[t].start + case.views_per_rotation
            other = next((u for u in self.views if case.slices[u].start
                          == case.slices[t].start + case.views_per_rotation), None)
            if other is None:
                continue
            rays = self.classes[t]['free'] & self.classes[other]['free']
            difference = (case.sino[later] - self.measured[t]) / np.sqrt(2)
            squares.append(rms(self.smooth(difference, rays)))
            total += self.measured[t][self.classes[t]['free']].sum(dtype=np.float64)
            count += self.classes[t]['free'].sum()
        return [100 * s * count / total for s in squares if s is not None]


def rays_without_metal(case, plastic, metal):
    """This function finds, for each plastic voxel, the share of the views in which the ray through
    the voxel misses the metal.  It returns the median share of each frame, and the part of the
    plastic voxels whose share is below BLOCKED_SHARE."""
    out = dict(median_share=[], blocked_part=[])
    for t in range(1, len(case.slices) - 1):
        misses = (case.project(t, metal[t]) == 0).astype(np.float32)
        hits = np.asarray(case.projectors[t].back_project(misses))
        everything = np.asarray(case.projectors[t].back_project(np.ones_like(misses)))
        share = hits[plastic[t]] / everything[plastic[t]]
        out['median_share'].append(float(np.median(share)))
        out['blocked_part'].append(float(np.mean(share < BLOCKED_SHARE)))
    return out


def mar_weights(case, sino, metal, gamma):
    """This function returns the weights of gen_weights_mar for each frame.  Without a mask, no ray
    counts as a metal ray."""
    weights = []
    for t, s in enumerate(case.slices):
        hit = 0 if metal is None else case.project(t, metal[t]) > 0
        weights.append(np.exp(-sino[s] * (1 + gamma * hit) / MAR_WEIGHTS_BETA).astype(np.float32))
    return weights


def correct_with_masks(case, sino, recon, plastic, metal):
    """This function applies the correction of the branch 4dbhc with given masks.  It returns one
    corrected sinogram for each frame."""
    plastic_sinograms, metal_sinograms = bh4._frame_material_sinograms(
        recon, case.projectors, plastic, [metal], float(recon[plastic].mean()))
    return [bh4._fit_and_correct(sino[s], plastic_sinograms[t], metal_sinograms[t],
                                 device=case.mace.devices[0], **FIT_SETTINGS)[0]
            for t, s in enumerate(case.slices)]


def compare_arms(case, plastic_value, arms, save_stem=None):
    """This function reconstructs the arms and returns the numbers of the command arms.  The no_mar
    arm always runs first, because its reconstruction gives all masks."""
    held_out = np.arange(len(case.sino)) % HELD_OUT_STEP == HELD_OUT_STEP // 2
    sino = fill_held_out(case.sino, held_out)
    root = case.in_frames(np.asarray(mt.gen_weights(sino, weight_type='transmission_root')))

    no_mar, info = case.reconstruct(case.in_frames(sino), root, held_out)
    case.fix_denoiser(info)
    plastic, metal = fixed_masks(no_mar, plastic_value, case.margins)
    otsu_plastic, otsu_metals, _, _ = bh4.segment_plastic_metal_4d(no_mar, 1)
    otsu_metal = otsu_metals[0]
    rays = HeldOutRays(case, held_out, metal)
    out = dict(plastic_value=plastic_value, otsu_thresholds=otsu_thresholds(no_mar, case.margins),
               masks=compare_masks(no_mar, otsu_metal, metal),
               motion=metal_motion(no_mar, metal, case.voxel_mm),
               rays_without_metal=rays_without_metal(case, plastic, metal),
               noise_per_frame=rays.repeat_difference(), measures={})

    def report(arm, recon, info):
        measures = rays.measure(recon)
        measures['last_change_pct'] = info['timing'][-1]['consensus_change_pct']
        # The mean value in the metal shows how much of the metal an arm loses.
        measures['mean_in_metal'] = float(recon[metal].mean())
        measures['mean_in_plastic'] = float(recon[plastic].mean())
        out['measures'][arm] = measures
        print(arm, {k: round(v, 3) for k, v in measures.items() if not isinstance(v, list)},
              flush=True)
        if save_stem:
            np.save(f'{save_stem}_{arm}.npy', recon)

    report('no_mar', no_mar, info)
    for arm in arms:
        if arm == 'no_mar':
            continue
        frames, weights = case.in_frames(sino), root
        kind, _, rest = arm.partition('_')
        if kind == 'otsu':
            frames = correct_with_masks(case, sino, no_mar, otsu_plastic, otsu_metal)
        elif kind in ('fixed', 'both'):
            frames = correct_with_masks(case, sino, no_mar, plastic, metal)
        if arm == 'weights_none':
            weights = mar_weights(case, sino, None, 0)
        elif kind in ('weights', 'both'):
            mask_name, gamma = rest.split('_')
            mask = {'otsu': otsu_metal, 'fixed': metal}[mask_name]
            weights = mar_weights(case, sino, mask, float(gamma))
        report(arm, *case.reconstruct(frames, weights, held_out))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['overview', 'arms'])
    parser.add_argument('dataset_dir')
    parser.add_argument('output_dir')
    parser.add_argument('--downsampling', type=int, default=1)
    parser.add_argument('--first_frame', type=int, default=0)
    parser.add_argument('--num_frames', type=int, default=None)
    parser.add_argument('--plastic_value', type=float, default=0.02,
                        help='The attenuation of the plastic in 1/mm.')
    parser.add_argument('--arms', nargs='+', default=['no_mar'])
    parser.add_argument('--tag', default='')
    args = parser.parse_args()

    print('library under test:', mt.__file__, flush=True)
    assert torch.cuda.is_available(), 'This run needs a GPU.'
    os.makedirs(args.output_dir, exist_ok=True)
    case = MeasuredCase(*load_scan(args.dataset_dir, args.downsampling), args.first_frame,
                        args.num_frames)
    stem = f'{args.output_dir}/{args.command}_ds{args.downsampling}{args.tag}'
    if args.command == 'overview':
        out, recon = overview(case, args.plastic_value)
        np.save(stem + '_no_mar.npy', recon)
    else:
        out = compare_arms(case, args.plastic_value, args.arms, stem)
    out.update(settings=vars(args), voxel_mm=case.voxel_mm, sinogram_shape=case.sino.shape,
               recon_shape=case.mace.recon_shape, views_per_rotation=case.views_per_rotation)
    with open(stem + '.json', 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', stem + '.json', flush=True)


if __name__ == '__main__':
    main()
