"""Measure the MAR error from metal that moves within a frame of a 4D scan.

Usage:
    python motion_vs_frame_mask.py <object> <spectrum> <voxels_per_frame> <output_dir> [measure]

With the word measure, the script repeats only the measures, on the saved reconstructions.

<object> is gear or spring (see motion_sim.py).  <voxels_per_frame> is the distance that the
fastest point of the metal moves during one frame.  The script needs the mbirtorch branch 4dbhc,
which has the beam hardening correction for 4D scans.

The 4D correction projects one metal mask for each frame onto all views of the frame.  The script
compares this with a correction that knows the position of the metal at each view.  Every arm is
a reconstruction by MACE4DModel, and the arms differ only in the sinogram or the weights:

    no_mar       the measured sinogram.
    otsu         the correction of the branch, with Otsu's masks of the no_mar reconstruction.
    true_center  the correction with the true metal, at its position in the middle of the frame.
    true_mean    the correction with the mean of the true metal over the views of the frame.
    true_view    the correction with the true metal, at its position at each view.
    weights      the measured sinogram with the weights of gen_weights_mar.  The metal rays come
                 from Otsu's mask of each frame of the no_mar reconstruction.
    ideal        the ideal sinogram of motion_sim.py, in which the moving metal attenuates
                 linearly.  It is the reference of the other arms.
    weights_ideal  the ideal sinogram with the weights of the weights arm.  It is the reference
                 of the weights arm.

The three true arms use the same true plastic, and the metal is the true fraction of each voxel
times the effective attenuation.  So they differ only in the assumed position of the metal.  All
arms use the regularization that MACE4DModel estimates from the measured sinogram.

The ideal arm has the same motion as the measured scan.  The artifact measures therefore leave out
the artifacts that motion causes in any reconstruction.  The error of the ideal arm against the
true image shows those artifacts.

The output is <output_dir>/<object>_<spectrum>_<voxels_per_frame>.json with the measures, and an
npz file of the same name with the reconstructions.
summarize_motion.py makes the tables.
"""
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

import mbirtorch as mt
import mbirtorch.preprocess.beam_hardening_4d as bh4
from mbirtorch.preprocess.recon_utils import apply_cylindrical_mask

import motion_sim

SEED = 0
FRAMES_PER_ROTATION = 6      # The defaults of MACE4DModel.
FRAME_OVERLAP_FACTOR = 2.0
MAX_ITERATIONS = 10          # The default of MACE4DModel.recon.
MAR_WEIGHTS_BETA = 1.0       # The settings of gen_weights_mar in otsu_vs_true.py.
MAR_WEIGHTS_GAMMA = 3.0
MARGIN = 2                   # The slices that segment_plastic_metal_4d leaves out at each end.
BOUNDARY_DISTANCE = 2.0      # As in mar_measures.py.
# The settings of the fit are the defaults of correct_sino_plastic_metal_4d.
FIT_SETTINGS = dict(order=3, alpha=1, beta=0.002, gamma=0.1, num_constraint_update_iter=10)


def project_slice(image, angles):
    """This function projects one slice onto the given views.  The result has shape (num_views,
    num_channels)."""
    model = mt.ParallelBeamModel((len(angles), 1, image.shape[1]), angles)
    model.set_params(no_warning=True, verbose=0)
    return np.asarray(model.forward_project(image[:, :, None].astype(np.float32)))[:, 0, :]


def true_metal_images(name, sim):
    """This function returns the true metal at each view, with shape (num_views, num_rows,
    num_cols)."""
    num_channels = sim['measured'].shape[2]
    return np.stack([motion_sim.metal_fraction(name, d, num_channels, num_channels)
                     for d in sim['displacement_cm']]) * sim['metal_value']


def true_metal_sinograms(name, sim, images, view_slices):
    """This function returns three lists with the metal sinogram of each frame, for the metal in
    the middle of the frame, for its mean over the frame, and for its position at each view.
    ``images`` is the output of ``true_metal_images``."""
    num_channels = sim['measured'].shape[2]
    each_view = np.concatenate([project_slice(images[v], sim['angles'][v:v + 1])
                                for v in range(len(images))])
    center, mean = [], []
    for s in view_slices:
        middle = sim['metal_value'] * motion_sim.metal_fraction(
            name, sim['displacement_cm'][s].mean(), num_channels, num_channels)
        center.append(project_slice(middle, sim['angles'][s]))
        mean.append(project_slice(images[s].mean(axis=0), sim['angles'][s]))
    return center, mean, [each_view[s] for s in view_slices]


def in_labeled_slices(sinogram, num_slices):
    """This function copies a one-slice sinogram to all slices, and sets it to zero in the
    slices that segment_plastic_metal_4d leaves out."""
    out = np.repeat(sinogram[:, None, :], num_slices, axis=1).astype(np.float32)
    out[:, :MARGIN] = 0
    out[:, num_slices - MARGIN:] = 0
    return out


class MovingMetalCase:
    """One simulated 4D scan, its MACE4DModel, and the settings that all arms share.

    Attributes: sim (the output of motion_sim.simulate), metal_images (the true metal at each
    view), mace, slices (the views of each frame), and root_weights (the weights of the views of
    each frame).
    """

    def __init__(self, name, spectrum_name, voxels_per_frame):
        views_per_frame = int(round(motion_sim.VIEWS_PER_ROTATION * FRAME_OVERLAP_FACTOR
                                    / FRAMES_PER_ROTATION))
        self.name, self.voxels_per_frame = name, voxels_per_frame
        self.sim = motion_sim.simulate(name, spectrum_name, voxels_per_frame, views_per_frame)
        self.metal_images = true_metal_images(name, self.sim)
        measured = self.sim['measured']
        ct_model = mt.ParallelBeamModel(measured.shape, self.sim['angles'])
        ct_model.set_params(no_warning=True, sharpness=1.0, positivity_flag=True, verbose=0)
        self.mace = mt.MACE4DModel(ct_model, frames_per_rotation=FRAMES_PER_ROTATION,
                                   frame_overlap_factor=FRAME_OVERLAP_FACTOR)
        self.mace.set_params(no_warning=True, verbose=0)
        self.slices = self.mace.view_slices
        weights = np.asarray(mt.gen_weights(measured, weight_type='transmission_root'))
        self.root_weights = [weights[s] for s in self.slices]
        # Every arm uses the regularization of the measured sinogram, as recon_plastic_metal does.
        for t, model in enumerate(self.mace.model_list):
            model.auto_set_regularization_params(measured[self.slices[t]], self.root_weights[t])
            model.set_params(no_warning=True, auto_regularize_flag=False)

    def reconstruct(self, frames, weights, max_iterations=MAX_ITERATIONS):
        """This function returns the 4D reconstruction of a list with one sinogram per frame, and
        the information that MACE4DModel returns with it."""
        start = time.time()
        recon, info = self.mace._recon_frames(frames, weights, max_iterations=max_iterations,
                                              seed=SEED)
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

    def correct(self, plastic, metal):
        """This function returns the corrected sinogram of each frame.  ``plastic`` and ``metal``
        are lists with the sinogram of the plastic and of the metal in each frame."""
        return [bh4._fit_and_correct(self.sim['measured'][s], plastic[t], [metal[t]],
                                     device=self.mace.devices[0], **FIT_SETTINGS)[0]
                for t, s in enumerate(self.slices)]

    def mar_weights(self, metal_mask):
        """This function returns the weights of gen_weights_mar for each frame.  ``metal_mask``
        holds the metal mask of each frame."""
        weights = []
        for t, s in enumerate(self.slices):
            hit = np.asarray(self.mace.model_list[t].forward_project(
                metal_mask[t].astype(np.float32))) > 0
            weights.append(np.exp(-self.sim['measured'][s] * (1 + MAR_WEIGHTS_GAMMA * hit)
                                  / MAR_WEIGHTS_BETA).astype(np.float32))
        return weights

    def measure(self, recon, reference):
        """This function returns the artifact and the error of one reconstruction, in percent of
        the plastic attenuation.  It also returns the metal content, which is the sum of the
        reconstruction over the voxels that hold metal at some view of the frame and their
        neighbors, in percent of the true sum."""
        num_slices, num_channels = self.sim['measured'].shape[1:]
        keep = slice(MARGIN, num_slices - MARGIN)
        disk = apply_cylindrical_mask(np.ones((num_channels, num_channels, num_slices), np.float32),
                                      radial_margin=5)[:, :, MARGIN] > 0
        hole = motion_sim.plastic_disks(self.name)[-1]
        y, x = np.mgrid[:num_channels, :num_channels] - (num_channels - 1) / 2.0
        in_hole = ((x * motion_sim.VOXEL_CM - hole.x_cm) ** 2
                   + (y * motion_sim.VOXEL_CM - hole.y_cm) ** 2 <= hole.radius_cm ** 2)
        scale = 100.0 / self.sim['plastic_value']
        truth = (self.sim['plastic_fraction'] * self.sim['plastic_value'])[..., None]
        sums, content = {}, []
        # The first and last frames have a neighbor on one side only, so they are left out.
        for t in range(1, len(self.slices) - 1):
            images = self.metal_images[self.slices[t]]
            distance = ndimage.distance_transform_edt((images == 0).all(axis=0))
            beside = in_hole & (distance > BOUNDARY_DISTANCE)
            for region, mask in (('part', disk & ~in_hole), ('hole', beside)):
                sums.setdefault(f'artifact_{region}', []).append(
                    np.mean((recon[t] - reference[t])[mask][:, keep] ** 2))
                sums.setdefault(f'error_{region}', []).append(
                    np.mean((recon[t] - truth)[mask][:, keep] ** 2))
            found = recon[t][distance < BOUNDARY_DISTANCE][:, keep].mean(axis=1).sum()
            content.append(found / images.mean(axis=0).sum())
        measures = {k: float(np.sqrt(np.mean(v)) * scale) for k, v in sums.items()}
        return dict(measures, metal_content=100 * float(np.mean(content)))


def reconstruct_arms(case):
    """This function returns a dict with the reconstruction of each arm."""
    sim, mace, slices, root_weights = case.sim, case.mace, case.slices, case.root_weights
    measured, ideal = sim['measured'], sim['ideal']
    num_slices = measured.shape[1]

    recons = {}
    recons['no_mar'], info = case.reconstruct([measured[s] for s in slices], root_weights)
    case.fix_denoiser(info)
    recons['ideal'], _ = case.reconstruct([ideal[s] for s in slices], root_weights)

    corrected = bh4.correct_sino_plastic_metal_4d(mace, measured, recons['no_mar'], num_metal=1)
    recons['otsu'], _ = case.reconstruct(corrected, root_weights)

    center, mean, each_view = true_metal_sinograms(case.name, sim, case.metal_images, slices)
    plastic_image = sim['plastic_fraction'] * sim['plastic_value']
    plastic = [in_labeled_slices(project_slice(plastic_image, sim['angles'][s]), num_slices)
               for s in slices]
    true_arms = [('true_center', center), ('true_mean', mean), ('true_view', each_view)]
    # Without motion, the three arms are the same.
    for arm, metal in true_arms if case.voxels_per_frame > 0 else true_arms[:1]:
        corrected = case.correct(plastic, [in_labeled_slices(m, num_slices) for m in metal])
        recons[arm], _ = case.reconstruct(corrected, root_weights)
    if case.voxels_per_frame == 0:
        recons['true_mean'] = recons['true_view'] = recons['true_center']

    _, metal_masks, _, _ = bh4.segment_plastic_metal_4d(recons['no_mar'], 1)
    mar_weights = case.mar_weights(metal_masks[0])
    recons['weights'], _ = case.reconstruct([measured[s] for s in slices], mar_weights)
    recons['weights_ideal'], _ = case.reconstruct([ideal[s] for s in slices], mar_weights)
    return recons


def main(name, spectrum_name, voxels_per_frame, output_dir, measure_only=False):
    case = MovingMetalCase(name, spectrum_name, voxels_per_frame)
    sim = case.sim
    stem = f'{output_dir}/{name}_{spectrum_name}_{voxels_per_frame:g}'
    out = {}
    if measure_only:
        recons = dict(np.load(stem + '.npz'))
        if os.path.exists(stem + '.json'):
            with open(stem + '.json') as f:
                out = json.load(f)
    else:
        recons = reconstruct_arms(case)
        np.savez_compressed(stem + '.npz', **{k: v.astype(np.float32) for k, v in recons.items()})
    measures = {arm: case.measure(recon, recons['weights_ideal' if arm.startswith('weights')
                                                else 'ideal'])
                for arm, recon in recons.items()}
    out.update(object=name, spectrum=spectrum_name, voxels_per_frame=voxels_per_frame,
               num_frames=len(case.slices),
               metal_over_plastic=sim['metal_value'] / sim['plastic_value'],
               min_transmission=sim['min_transmission'])
    out.setdefault('measures', {}).update(measures)
    with open(stem + '.json', 'w') as f:
        json.dump(out, f, indent=1)
    for arm, m in measures.items():
        print(arm, {k: round(v, 2) for k, v in m.items()}, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5:] == ['measure'])
