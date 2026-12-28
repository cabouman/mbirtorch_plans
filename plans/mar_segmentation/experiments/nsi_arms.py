"""Compare segmentations and weights in the metal artifact reduction of the measured NSI scan.

Usage:
    python nsi_arms.py <work folder> <arm> [<arm> ...]

The work folder holds the files of nsi_scan_pair.py.  Each arm reconstructs the scan with metal
once, and the script writes the result to <work folder>/arm_<arm>.npz.  The script reuses the
arms of otsu_vs_true.py.  The empty pockets of the scan without metal take the place of the true
metal:

    otsu               recon_plastic_metal with its default, Otsu's segmentation.
    otsu_seed1         otsu with another seed for the random voxel partitions of the solver.
    otsu_grown         Otsu's segmentation with the metal mask grown by one voxel.
    otsu_grown2        the same, grown by two voxels.
    pocket             recon_plastic_metal with the pockets as the metal mask, and the plastic of
                       the scan without metal as the plastic mask.  A voxel belongs to the pocket
                       if the pocket fills most of it.
    pocket_soft        the fraction of each voxel that a pocket fills, in place of the masks.
    pocket_grown       pocket with the metal mask grown by one voxel.
    pocket_shrunk      pocket with the metal mask shrunk by one voxel.
    otsu_mar_weights   otsu with the weights of gen_weights_mar.
    otsu_grown_mar_weights        otsu_grown with the same weights as otsu_mar_weights.
    pocket_mar_weights            pocket with the same weights as otsu_mar_weights.
    no_correction_mar_weights     the same, but the correction returns the measured sinogram.  The
                       passes then only restart the solver, as they do in otsu_mar_weights.
    direct             the direct reconstruction, without metal artifact reduction.
    mbir               MBIR without metal artifact reduction.
    mbir_mar_weights   MBIR with the weights of gen_weights_mar and no correction.
    mbir_mar_weights_gamma1, mbir_mar_weights_gamma10, mbir_mar_weights_gamma30
                       mbir_mar_weights with gamma 1, 10, or 30 in place of 3.  A larger gamma
                       lowers the weights of the rays through metal.
    mbir_mar_weights_pocket       mbir_mar_weights with the pockets as the metal mask.
    mbir_mar_weights_gamma10_pocket, mbir_mar_weights_gamma10_pocket_shrunk
                       mbir_mar_weights_gamma10 with the pockets as the metal mask, and with the
                       pockets shrunk by one voxel.
    mbir_mar_weights_otsu_start   mbir_mar_weights with the result of otsu as the start image, in
                       place of the direct reconstruction.  The arm otsu must have run.
    mbir_transmission  MBIR with transmission weights, exp(-y) for the sinogram value y.  These
                       are the weights of gen_weights_mar without a metal mask.

All other arms use transmission-root weights, exp(-y/2).  The masks grow and shrink in all three
directions, because the disks are tilted against the slices.

An arm name can end in _no_positivity.  The arm then runs without the positivity constraint.
"""
import os
import sys
import time

import numpy as np

import mbirtorch as mt

import nsi_scan_pair
import otsu_vs_true as ovt

# The name in otsu_vs_true.py of each arm that changes the segmentation.
MAR_ARMS = {'otsu': 'otsu', 'otsu_seed1': 'otsu_seed1', 'otsu_grown': 'otsu_dilated',
            'otsu_grown2': 'otsu_dilated2', 'pocket': 'true_binary', 'pocket_soft': 'true_soft',
            'pocket_grown': 'dilated', 'pocket_shrunk': 'eroded', 'otsu_mar_weights': 'otsu',
            'otsu_grown_mar_weights': 'otsu_dilated', 'pocket_mar_weights': 'true_binary',
            'no_correction_mar_weights': 'no_correction'}
OTHER_ARMS = ['direct', 'mbir', 'mbir_mar_weights', 'mbir_mar_weights_gamma1',
              'mbir_mar_weights_gamma10', 'mbir_mar_weights_gamma30', 'mbir_mar_weights_pocket',
              'mbir_mar_weights_gamma10_pocket', 'mbir_mar_weights_gamma10_pocket_shrunk',
              'mbir_mar_weights_otsu_start', 'mbir_transmission']
# The gamma of gen_weights_mar in the arms that change it.
GAMMA = {'mbir_mar_weights_gamma1': 1.0, 'mbir_mar_weights_gamma10': 10.0,
         'mbir_mar_weights_gamma30': 30.0, 'mbir_mar_weights_gamma10_pocket': 10.0,
         'mbir_mar_weights_gamma10_pocket_shrunk': 10.0}
# The metal mask of the weights, as a source of otsu_vs_true.mar_weights, in the arms that do not
# use Otsu's mask.
WEIGHTS_MASK = {'mbir_mar_weights_pocket': 'true', 'mbir_mar_weights_gamma10_pocket': 'true',
                'mbir_mar_weights_gamma10_pocket_shrunk': 'true_shrunk'}

# The ending of the name of an arm that runs without the positivity constraint.
NO_POSITIVITY = '_no_positivity'

# A voxel and its six neighbors.
CROSS_3D = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                     [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                     [[0, 0, 0], [0, 1, 0], [0, 0, 0]]], dtype=bool)


def measured_scan(work):
    """This function returns the model of the scan with metal, and the dict that the functions of
    otsu_vs_true.py expect.  The fractions of metal come from the pockets, and the fractions of
    plastic come from the scan without metal."""
    sino, model = nsi_scan_pair.load_scan(work, 'metal')
    pair = nsi_scan_pair.load_pair(work)
    metal = pair['pocket_fraction']
    plastic = np.clip(pair['reference'] / float(pair['plastic']), 0, 1)
    fractions = {'plastic': np.where(metal > 0, 1 - metal, plastic).astype(np.float32),
                 'metal': metal}
    return model, dict(measured=sino, fractions=fractions, plastics=['plastic'],
                       metals=['metal'], num_metal=1, growth_shape=CROSS_3D)


def arm_weights(model, sim, arm):
    """This function returns the weights of the rays for one arm."""
    if 'mar_weights' in arm:
        return ovt.mar_weights(model, sim, WEIGHTS_MASK.get(arm, 'otsu'),
                               GAMMA.get(arm, ovt.MAR_WEIGHTS_GAMMA))
    weight_type = 'transmission' if arm == 'mbir_transmission' else 'transmission_root'
    return mt.gen_weights(sim['measured'], weight_type=weight_type)


def run_arm(work, model, sim, arm):
    """This function returns the reconstruction of one arm, and the record of the segmentation of
    each pass.  The record is empty for an arm without a correction."""
    sino = sim['measured']
    if arm == 'direct':
        return np.asarray(model.recon_direct(sino), dtype=np.float32), []
    weights = arm_weights(model, sim, arm)
    if arm in MAR_ARMS:
        return ovt.run_mar_arm(model, sim, weights, MAR_ARMS[arm])
    start = None
    if arm.endswith('otsu_start'):
        start = np.load(os.path.join(work, 'arm_otsu.npz'))['recon']
    return nsi_scan_pair.mbir(model, sino, weights, start), []


def main(work, arms):
    model, sim = measured_scan(work)
    for arm in arms:
        base = arm.removesuffix(NO_POSITIVITY)
        if base not in MAR_ARMS and base not in OTHER_ARMS:
            sys.exit(f'unknown arm {arm}')
        start = time.time()
        model.set_params(positivity_flag=base == arm)
        recon, record = run_arm(work, model, sim, base)
        save = {'recon': recon}
        for i, entry in enumerate(record):
            for key, value in entry.items():
                save[f'{key}_pass{i}'] = value
        np.savez_compressed(os.path.join(work, f'arm_{arm}.npz'), **save)
        print(f'finished {arm}: {time.time() - start:.0f} s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
