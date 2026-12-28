"""Compute the error measures of the runs of otsu_vs_true.py.

Usage:
    python measure_otsu_vs_true.py <npz file> [<npz file> ...]

For each file, the script prints tables in Markdown:

1. the measures of Otsu's segmentation in each pass of the otsu arm;
2. the same measures for the masks of the best_thresholds arm;
3. the same measures for Otsu's segmentation of four volumes, which shows what beam hardening does
   to the segmentation;
4. the values inside each metal in chosen reconstructions;
5. the image measures of each reconstruction: the artifact measures against the ideal arm, and the
   error against the true image.

The measures are defined in mar_measures.py.  The streak region comes from the direct
reconstruction of the measured sinogram minus the ideal sinogram.
"""
import os
import sys

import numpy as np

import mbirtorch as mt
from mbirtorch.preprocess.recon_utils import segment_plastic_metal

import mar_measures
from otsu_vs_true import labeled_region

IMAGE_ARMS = ['fbp', 'mbir', 'transmission', 'weights_otsu', 'weights_otsu_gamma10',
              'weights_otsu_gamma30', 'weights_true', 'otsu_mar_weights', 'otsu', 'otsu_seed1',
              'otsu_dilated', 'otsu_dilated2', 'best_thresholds', 'otsu_metal_true_plastic',
              'true_metal_otsu_plastic', 'true_binary', 'dilated', 'eroded', 'true_soft',
              'true_values', 'ideal']

# The volumes of the table of Otsu's segmentation with and without beam hardening.
OTSU_VOLUMES = [('recon_fbp', 'direct, measured sinogram'),
                ('recon_fbp_ideal', 'direct, ideal sinogram'),
                ('recon_ideal', 'MBIR, ideal sinogram'), ('true_image', 'true image')]

# The reconstructions of the table of the values inside each metal.
VALUE_ARMS = ['fbp', 'mbir', 'otsu', 'true_soft', 'true_values', 'ideal', 'transmission',
              'weights_otsu', 'weights_otsu_gamma10', 'weights_otsu_gamma30', 'otsu_mar_weights']

# A voxel holds only one metal if the fraction of that metal exceeds this value.
FULL_FRACTION = 0.999


def load(path):
    """This function reads an npz file of otsu_vs_true.py and returns its contents as a dict."""
    data = dict(np.load(path, allow_pickle=False))
    materials = [str(m) for m in data['materials']]
    data['fractions'] = {m: data[f'fraction_{m}'] for m in materials}
    data['attenuation_of'] = dict(zip(materials, data['attenuation']))
    data['plastics'] = [str(m) for m in data['plastics']]
    data['metals'] = [str(m) for m in data['metals']]
    data['num_metal'] = int(data['num_metal'])
    return data


def streak_image(data):
    """This function returns the direct reconstruction of the measured sinogram minus the ideal
    sinogram.  The two sinograms have the same noise, so the image shows only the streaks of beam
    hardening and of the nonlinear partial volume effect."""
    model = mt.ParallelBeamModel(data['measured'].shape, data['angles'])
    return np.asarray(model.recon_direct(data['measured'] - data['ideal']), dtype=np.float32)


def evaluation_setup(data):
    """This function returns the labeled region, the evaluation slices, the masks of the image
    measures, and the true labels.  It also adds recon_fbp_ideal to ``data`` if the file holds
    recon_fbp.  recon_fbp_ideal is the direct reconstruction of the ideal sinogram."""
    shape = data['true_image'].shape
    region = labeled_region(shape)
    slices = [k for k in range(shape[2]) if region[:, :, k].any()]
    distance = mar_measures.metal_distance(data['fractions'], data['metals'])
    plastic_value = data['attenuation_of'][data['plastics'][0]]
    streak = streak_image(data)
    streaks = mar_measures.streak_voxels(streak, plastic_value)
    if 'recon_fbp' in data:
        # The direct reconstruction is linear, so this is the direct reconstruction of the ideal
        # sinogram.
        data['recon_fbp_ideal'] = data['recon_fbp'] - streak
    masks = mar_measures.evaluation_masks(region, distance, slices, streaks)
    truth = mar_measures.true_labels(data['fractions'], data['plastics'], data['metals'])
    data['metal_image'] = sum(data['fractions'][m] * data['attenuation_of'][m]
                              for m in data['metals'])
    return region, slices, masks, truth


def otsu_scores(volume, data, region, slices, truth, masks):
    """This function segments a volume with mbirtorch's segment_plastic_metal and returns the
    segmentation measures of the labels."""
    plastic_mask, metal_masks, _, _ = segment_plastic_metal(np.asarray(volume, dtype=np.float32),
                                                            data['num_metal'])
    labels = mar_measures.labels_from_masks(np.asarray(plastic_mask),
                                            [np.asarray(m) for m in metal_masks])
    return mar_measures.segmentation_scores(labels, truth, region, slices, data['num_metal'],
                                            masks, data['metal_image'])


def metal_values(data, region, slices):
    """This function returns a dict with the true value of each metal, and the mean value and the
    standard deviation of each reconstruction in VALUE_ARMS over the voxels that hold only that
    metal.  The values are divided by the attenuation of the plastic."""
    plastic_value = data['attenuation_of'][data['plastics'][0]]
    in_slices = np.zeros(region.shape, dtype=bool)
    in_slices[:, :, slices] = True
    values = {}
    for m in data['metals']:
        filled = region & in_slices & (data['fractions'][m] > FULL_FRACTION)
        values[m] = {'true': data['attenuation_of'][m] / plastic_value}
        for arm in VALUE_ARMS:
            if f'recon_{arm}' in data:
                v = data[f'recon_{arm}'][filled] / plastic_value
                values[m][arm] = (float(v.mean()), float(v.std()))
    return values


def segmentation_table(data, region, slices, truth, masks, arm='otsu', kind='otsu'):
    """This function returns a table of the segmentation of each pass of an arm.  ``kind`` is
    'otsu' for Otsu's segmentation of the arm's reconstruction, or 'arm' for the masks that the
    arm used."""
    rows = []
    for i in range(10):
        key = f'{kind}_labels_{arm}_pass{i}'
        if key not in data:
            break
        s = mar_measures.segmentation_scores(data[key], truth, region, slices, data['num_metal'],
                                             masks, data['metal_image'])
        thresholds = data.get(f'{kind}_thresholds_{arm}_pass{i}',
                              data[f'thresholds_{arm}_pass{i}'])
        plastic_value = data['attenuation_of'][data['plastics'][0]]
        rows.append((i + 1, s, thresholds / plastic_value))
    if not rows:
        return ''
    num_metal = data['num_metal']
    head = ('| pass | thresholds / plastic | Dice plastic | '
            + ' | '.join(f'Dice metal {k + 1}' for k in range(num_metal))
            + ' | false metal, edge | false metal, far | missed metal, edge | '
              'missed metal, inner | true metal voxels | missed metal content (%) | '
              'wrong, in streaks | wrong, outside streaks |')
    lines = [head, '|' + '---|' * (head.count('|') - 1)]
    for p, s, t in rows:
        metal_dice = ' | '.join(f"{s[f'dice_metal_{k}']:.3f}" for k in range(num_metal))
        lines.append(f"| {p} | {', '.join(f'{v:.2f}' for v in t)} | {s['dice_plastic']:.3f} | "
                     f"{metal_dice} | {s['false_metal_edge']} | {s['false_metal_far']} | "
                     f"{s['missed_metal_edge']} | {s['missed_metal_inner']} | "
                     f"{s['true_metal']} | {s['missed_metal_content']:.1f} | "
                     f"{s['wrong_in_streaks']} | "
                     f"{s['wrong_outside_streaks']} |")
    return '\n'.join(lines)


def otsu_volume_table(data, region, slices, truth, masks):
    """This function returns a table of Otsu's segmentation of each volume in OTSU_VOLUMES."""
    num_metal = data['num_metal']
    lines = ['| volume | ' + ' | '.join(f'Dice metal {k + 1}' for k in range(num_metal))
             + ' | false metal | false metal beyond 2 voxels | missed metal | '
               'missed metal content (%) | wrong, in streaks | wrong, outside streaks |',
             '|---|' + '---|' * (num_metal + 6)]
    for key, name in OTSU_VOLUMES:
        if key not in data:
            continue
        s = otsu_scores(data[key], data, region, slices, truth, masks)
        dice = ' | '.join(f"{s[f'dice_metal_{k}']:.3f}" for k in range(num_metal))
        lines.append(f"| {name} | {dice} | {s['false_metal_edge'] + s['false_metal_far']} | "
                     f"{s['false_metal_beyond']} | "
                     f"{s['missed_metal_edge'] + s['missed_metal_inner']} | "
                     f"{s['missed_metal_content']:.1f} | {s['wrong_in_streaks']} | "
                     f"{s['wrong_outside_streaks']} |")
    return '\n'.join(lines)


def metal_value_table(data, region, slices):
    """This function returns a table of the values inside each metal."""
    values = metal_values(data, region, slices)
    lines = ['| metal | true value | ' + ' | '.join(VALUE_ARMS) + ' |',
             '|---|---|' + '---|' * len(VALUE_ARMS)]
    for m, v in values.items():
        cells = [f'{v[arm][0]:.1f} ({v[arm][1]:.1f})' if arm in v else '' for arm in VALUE_ARMS]
        lines.append(f"| {m} | {v['true']:.1f} | " + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def image_table(data, masks):
    """This function returns a table of the image measures of each reconstruction."""
    plastic_value = data['attenuation_of'][data['plastics'][0]]
    reference = data['recon_ideal']
    head = ('| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | '
            'artifact, streaks (%) | bias, near (%) | error vs truth (%) | '
            'error vs truth, edge (%) |')
    lines = [head, '|---|---|---|---|---|---|---|---|']
    for arm in IMAGE_ARMS:
        key = f'recon_{arm}'
        if key not in data:
            continue
        # An MBIR reference has its own ideal reconstruction with the same weights.
        own = data.get(f'recon_{arm}_ideal', reference)
        s = mar_measures.image_scores(data[key], own, data['true_image'], plastic_value, masks)
        lines.append(f"| {arm} | {s['artifact_all']:.2f} | {s['artifact_near']:.2f} | "
                     f"{s['artifact_far']:.2f} | {s['artifact_streaks']:.2f} | "
                     f"{s['bias_near']:+.2f} | {s['error_all']:.2f} | {s['error_edge']:.2f} |")
    return '\n'.join(lines)


def main(paths):
    for path in paths:
        data = load(path)
        region, slices, masks, truth = evaluation_setup(data)
        name = os.path.splitext(os.path.basename(path))[0]
        print(f'## {name}\n')
        print(f"Evaluation voxels: all {masks['all'].sum()}, near {masks['near'].sum()}, "
              f"far {masks['far'].sum()}, streaks {masks['streaks'].sum()}; "
              f"slices {slices}.\n")
        table = segmentation_table(data, region, slices, truth, masks)
        if table:
            print('Otsu segmentation in each pass of the otsu arm:\n')
            print(table + '\n')
        table = segmentation_table(data, region, slices, truth, masks, 'best_thresholds', 'arm')
        if table:
            print('Segmentation with the best global thresholds in each pass of the '
                  'best_thresholds arm:\n')
            print(table + '\n')
        print("Otsu's segmentation of the first reconstruction and of three volumes without beam "
              'hardening:\n')
        print(otsu_volume_table(data, region, slices, truth, masks) + '\n')
        print('Mean value (standard deviation) in the voxels that hold only one metal, divided by '
              'the plastic attenuation:\n')
        print(metal_value_table(data, region, slices) + '\n')
        print('Image measures, in percent of the plastic attenuation:\n')
        print(image_table(data, masks) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:])
