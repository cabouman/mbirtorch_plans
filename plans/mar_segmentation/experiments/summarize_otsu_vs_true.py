"""Collect the measures of all runs of otsu_vs_true.py into summary tables.

Usage:
    python summarize_otsu_vs_true.py <output_dir> [measure]

The script reads every <phantom>_<spectrum>_<photons>.npz file in <output_dir>.  It prints one
Markdown table with one row per run and one column per arm.  Each entry is the image measure
``measure`` of mar_measures.image_scores, which defaults to artifact_all.  A second table gives
the Dice coefficient of Otsu's metal mask in each pass of the otsu arm.  A third table gives the
errors of Otsu's labels in the first and the last pass of the otsu arm.  A fourth table gives the
metal content outside the metal masks of each arm in its last pass.  A fifth table compares Otsu's
labels of the direct reconstruction with and without beam hardening.  A sixth table gives the mean
value inside each metal, in percent of its true value.
"""
import glob
import os
import sys

import mar_measures
from measure_otsu_vs_true import VALUE_ARMS, evaluation_setup, load, metal_values, otsu_scores

# The arms whose masks are binary, for the table of the metal content outside the metal masks.
MASK_COLUMNS = ['otsu', 'otsu_dilated', 'otsu_dilated2', 'best_thresholds',
                'otsu_metal_true_plastic', 'true_metal_otsu_plastic', 'true_binary', 'dilated',
                'eroded']

COLUMNS = [('mbir', 'MBIR, no MAR'), ('otsu', 'Otsu'), ('otsu_seed1', 'Otsu, seed 1'),
           ('otsu_dilated', 'Otsu, metal dilated'), ('otsu_dilated2', 'Otsu, metal dilated 2'),
           ('best_thresholds', 'best thresholds'),
           ('otsu_metal_true_plastic', 'Otsu metal, true plastic'),
           ('true_metal_otsu_plastic', 'true metal, Otsu plastic'),
           ('true_binary', 'true labels'), ('dilated', 'true, metal dilated'),
           ('eroded', 'true, metal eroded'), ('true_soft', 'true fractions'),
           ('true_values', 'true fractions and metal values'),
           ('transmission', 'transmission weights'),
           ('weights_otsu', 'MAR weights, Otsu'),
           ('weights_otsu_gamma10', 'MAR weights, gamma 10'),
           ('weights_otsu_gamma30', 'MAR weights, gamma 30'),
           ('weights_true', 'MAR weights, true'),
           ('otsu_mar_weights', 'Otsu with MAR weights')]

# The counts of the table that compares the first segmentation with and without beam hardening.
FIRST_COUNTS = {
    'false metal': lambda s: s['false_metal_edge'] + s['false_metal_far'],
    'false metal beyond 2 voxels': lambda s: s['false_metal_beyond'],
    'missed metal': lambda s: s['missed_metal_edge'] + s['missed_metal_inner'],
    'wrong, in streaks': lambda s: s['wrong_in_streaks'],
    'wrong, outside streaks': lambda s: s['wrong_outside_streaks']}


def main(directory, measure='artifact_all'):
    paths = sorted(glob.glob(os.path.join(directory, '*_*_*.npz')))
    rows, dice_rows, error_rows, content_rows, first_rows, value_rows = [], [], [], [], [], []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        data = load(path)
        if 'recon_ideal' not in data:
            continue
        region, slices, masks, truth = evaluation_setup(data)
        plastic = data['attenuation_of'][data['plastics'][0]]
        values = []
        for arm, _ in COLUMNS:
            key = f'recon_{arm}'
            if key in data:
                reference = data.get(f'recon_{arm}_ideal', data['recon_ideal'])
                s = mar_measures.image_scores(data[key], reference, data['true_image'], plastic,
                                              masks)
                values.append(f'{s[measure]:.2f}')
            else:
                values.append('')
        rows.append(f"| {name} | " + ' | '.join(values) + ' |')
        content = []
        for arm in MASK_COLUMNS:
            key = (f'otsu_labels_{arm}_pass2' if arm == 'otsu'
                   else f'arm_labels_{arm}_pass2')
            if key in data and f'recon_{arm}' in data:
                s = mar_measures.segmentation_scores(data[key], truth, region, slices,
                                                     data['num_metal'], masks, data['metal_image'])
                content.append(f"{s['missed_metal_content']:.1f}")
            else:
                content.append('')
        content_rows.append(f"| {name} | " + ' | '.join(content) + ' |')
        first = [otsu_scores(data[key], data, region, slices, truth, masks)
                 for key in ('recon_fbp', 'recon_fbp_ideal')]
        first_rows.append(f"| {name} | {first[0]['true_metal']} | " + ' | '.join(
            f'{count(first[0])} | {count(first[1])}' for count in FIRST_COUNTS.values()) + ' |')
        for metal, v in metal_values(data, region, slices).items():
            cells = [f"{100 * v[arm][0] / v['true']:.0f}" if arm in v else '' for arm in VALUE_ARMS]
            value_rows.append(f'| {name} | {metal} | ' + ' | '.join(cells) + ' |')
        dice, errors = [], []
        for i in range(3):
            key = f'otsu_labels_otsu_pass{i}'
            if key in data:
                s = mar_measures.segmentation_scores(data[key], truth, region, slices,
                                                     data['num_metal'], masks)
                dice.append(', '.join(f"{s[f'dice_metal_{k}']:.2f}"
                                      for k in range(data['num_metal'])))
                if i in (0, 2):
                    errors += [str(s['missed_metal_edge'] + s['missed_metal_inner']),
                               str(s['false_metal_edge']), str(s['false_metal_far']),
                               str(s['wrong_in_streaks']), str(s['wrong_outside_streaks'])]
        dice_rows.append(f"| {name} | " + ' | '.join(dice) + ' |')
        error_rows.append(f"| {name} | {s['true_metal']} | {masks['streaks'].sum()} | "
                          + ' | '.join(errors) + ' |')
    print(f'{measure}, in percent of the plastic attenuation:\n')
    print('| run | ' + ' | '.join(title for _, title in COLUMNS) + ' |')
    print('|---|' + '---|' * len(COLUMNS))
    print('\n'.join(rows))
    print('\nDice coefficient of the metal masks of Otsu in each pass of the otsu arm:\n')
    print('| run | pass 1 | pass 2 | pass 3 |')
    print('|---|---|---|---|')
    print('\n'.join(dice_rows))
    print('\nErrors of the labels of Otsu in passes 1 and 3 of the otsu arm, in voxels.  Wrong '
          'labels count voxels more than 2 voxels from metal:\n')
    columns = ['missed metal', 'false metal, edge', 'false metal, far', 'wrong, in streaks',
               'wrong, outside streaks']
    print('| run | true metal | streak region | '
          + ' | '.join(f'{c}, pass {p}' for p in (1, 3) for c in columns) + ' |')
    print('|---|---|---|' + '---|' * 2 * len(columns))
    print('\n'.join(error_rows))
    titles = dict(COLUMNS)
    print('\nMetal content outside the metal masks in the last pass, in percent of the total '
          'metal content:\n')
    print('| run | ' + ' | '.join(titles[arm] for arm in MASK_COLUMNS) + ' |')
    print('|---|' + '---|' * len(MASK_COLUMNS))
    print('\n'.join(content_rows))
    print("\nOtsu's labels of the direct reconstruction of the measured sinogram and of the ideal "
          'sinogram, in voxels:\n')
    print('| run | true metal | '
          + ' | '.join(f'{c}, measured | {c}, ideal' for c in FIRST_COUNTS) + ' |')
    print('|---|---|' + '---|' * 2 * len(FIRST_COUNTS))
    print('\n'.join(first_rows))
    print('\nMean value in the voxels that hold only one metal, in percent of the true value:\n')
    print('| run | metal | ' + ' | '.join(VALUE_ARMS) + ' |')
    print('|---|---|' + '---|' * len(VALUE_ARMS))
    print('\n'.join(value_rows))


if __name__ == '__main__':
    main(*sys.argv[1:])
