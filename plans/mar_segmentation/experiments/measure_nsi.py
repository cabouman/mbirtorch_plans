"""Compute the error measures of the arms of nsi_arms.py.

Usage:
    python measure_nsi.py <work folder>

The work folder holds the files of nsi_scan_pair.py and nsi_arms.py.  The reference is the MBIR
reconstruction of the scan without metal, moved to the voxel grid of the scan with metal.  The
script prints tables in Markdown:

1. the values of the direct reconstruction in the plastic, near metal and away from it;
2. the segmentation of each pass of each arm, compared with the pockets, with Otsu's thresholds;
3. the RMS difference between each reconstruction and the reference, in percent of the plastic
   attenuation;
4. the same difference for ranges of the distance from metal in mm, which allows a comparison of
   reconstructions with different voxel sizes;
5. the mean value inside each metal part, divided by the plastic attenuation;
6. the volume and the shape of each metal part, compared with its pocket;
7. Otsu's segmentation of each reconstruction, compared with the pockets.

The measures use the plastic voxels that lie farther than EDGE_DISTANCE voxels from air and
farther than BOUNDARY_DISTANCE voxels (mar_measures.py) from metal.  The two scans differ in
noise, in view sampling, and in the angle of the phantom, so the difference is not zero for a
perfect correction.  The unaffected region measures this floor.  It holds the voxels that no ray
through metal meets.  The air region is a separate region.  It holds the voxels of air inside the
segmented cylinder that lie farther than EDGE_DISTANCE voxels from plastic.
"""
import os
import sys

import numpy as np
from scipy import ndimage

from mbirtorch.preprocess.recon_utils import segment_plastic_metal

import mar_measures
import nsi_arms
import nsi_scan_pair
from otsu_vs_true import labeled_region

ARMS = ['direct', 'mbir', 'otsu', 'otsu_seed1', 'otsu_grown', 'otsu_grown2', 'pocket',
        'pocket_soft', 'pocket_grown', 'pocket_shrunk', 'mbir_transmission',
        'mbir_mar_weights_gamma1', 'mbir_mar_weights', 'mbir_mar_weights_gamma10',
        'mbir_mar_weights_gamma30', 'mbir_mar_weights_gamma10_pocket',
        'mbir_mar_weights_gamma10_pocket_shrunk',
        'mbir_mar_weights_pocket', 'mbir_mar_weights_otsu_start', 'no_correction_mar_weights',
        'otsu_mar_weights', 'otsu_grown_mar_weights', 'pocket_mar_weights',
        'mbir_no_positivity', 'otsu_no_positivity', 'mbir_mar_weights_no_positivity']

# Voxels within this many voxels of the surface between plastic and air are left out.
EDGE_DISTANCE = 2
# The values inside a metal part are averaged over the voxels farther than this many voxels from
# the voxels outside the part.
CORE_DISTANCE = 1
# The metal of a part is looked for within this distance of its pocket, in mm.
METAL_SEARCH_MM = 2.4
# The ranges of distance from a pocket, in voxels, in the table of the direct reconstruction.
SHELLS = [(1, 2), (2, 3)]
PERCENTILES = [0, 0.1, 1, 50, 99, 99.9, 100]
# The ranges of distance from a pocket, in mm, in the table for the comparison of voxel sizes.  The
# table leaves out the voxels within AIR_DISTANCE_MM of air.  The value 1.2 mm is 2 voxels of the
# coarser voxel size.
DISTANCE_RANGES_MM = [(1.2, 20), (1.2, 2.4), (2.4, 5), (5, 20)]
AIR_DISTANCE_MM = 1.2


def grown(mask, steps):
    """This function grows a mask by ``steps`` voxels in all three directions."""
    return ndimage.binary_dilation(mask, structure=nsi_arms.CROSS_3D, iterations=steps)


def regions(model, sim, pair, direct):
    """This function returns the masks of the image measures as a dict, and the share of the
    views in which the ray through each voxel meets no metal.

    plastic: every voxel of the measures;
    near and far: the voxels at most and more than NEAR_DISTANCE voxels from metal;
    part 1 to part 4: the near voxels closest to that metal part;
    streaks: the voxels where the direct reconstruction differs from the reference by more than
    STREAK_LEVEL percent of the plastic attenuation;
    unaffected: the voxels that no ray through metal meets;
    edge: the plastic voxels at most BOUNDARY_DISTANCE voxels from metal, which the other regions
    leave out;
    air: the voxels of air, which the other regions leave out.
    """
    label, reference, plastic = pair['pocket_label'], pair['reference'], float(pair['plastic'])
    # The voxels next to a pocket can also hold some metal.
    holds_metal = grown(label > 0, 1)
    distance, nearest = ndimage.distance_transform_edt(~holds_metal, return_indices=True)
    air = (reference < 0.5 * plastic) & (label == 0)
    inside = labeled_region(label.shape) & ~grown(air, EDGE_DISTANCE)
    base = inside & (distance > mar_measures.BOUNDARY_DISTANCE)
    trace = np.asarray(model.forward_project(holds_metal.astype(np.float32))) > 0
    through_metal = np.asarray(model.back_project(trace.astype(np.float32)))
    all_rays = np.asarray(model.back_project(np.ones(trace.shape, dtype=np.float32)))
    free_share = 1 - through_metal / np.maximum(all_rays, 1e-6)
    meets_metal = through_metal > 0
    near = base & (distance <= mar_measures.NEAR_DISTANCE)
    part_labels = label.copy()
    for k in range(1, label.max() + 1):
        part_labels[grown(label == k, 1) & (part_labels == 0)] = k
    nearest_part = part_labels[tuple(nearest)]
    masks = {'plastic': base, 'near': near, 'far': base & ~near}
    for k in range(1, label.max() + 1):
        masks[f'part {k}'] = near & (nearest_part == k)
    masks['streaks'] = base & mar_measures.streak_voxels(direct - reference, plastic)
    masks['unaffected'] = base & ~meets_metal
    masks['edge'] = inside & (distance > 0) & (distance <= mar_measures.BOUNDARY_DISTANCE)
    masks['air'] = (labeled_region(label.shape) & air & ~grown(~air, EDGE_DISTANCE)
                    & (distance > mar_measures.BOUNDARY_DISTANCE))
    return masks, free_share


def value_table(direct, pair, base):
    """This function returns the table of the values of the direct reconstruction in the plastic.
    ``base`` is the mask of the plastic voxels of the measures."""
    plastic = float(pair['plastic'])
    distance = ndimage.distance_transform_edt(pair['pocket_label'] == 0)
    solid = pair['reference'] > 0.5 * plastic
    rows = {f'{a} to {b} voxels from a pocket': solid & (distance > a) & (distance <= b)
            for a, b in SHELLS}
    rows['the voxels of the measures'] = base
    lines = ['| plastic voxels | count | ' + ' | '.join(f'{p}%' for p in PERCENTILES) + ' |',
             '|---|---|' + '---|' * len(PERCENTILES)]
    for name, mask in rows.items():
        values = np.percentile(direct[mask] / plastic, PERCENTILES)
        lines.append(f'| {name} | {int(mask.sum())} | '
                     + ' | '.join(f'{v:.2f}' for v in values) + ' |')
    label = pair['pocket_label']
    medians = [f'{np.median(direct[label == k]) / plastic:.1f}' for k in range(1, label.max() + 1)]
    return '\n'.join(lines), medians


def rms_table(arms, reference, plastic, masks):
    """This function returns the table of the RMS difference from the reference."""
    lines = ['| arm | ' + ' | '.join(masks) + ' | mean difference, near |',
             '|---|' + '---|' * (len(masks) + 1)]
    for arm, data in arms.items():
        difference = 100 * (data['recon'] - reference) / plastic
        cells = [f'{np.sqrt(np.mean(difference[m] ** 2)):.2f}' for m in masks.values()]
        lines.append(f'| {arm} | ' + ' | '.join(cells)
                     + f" | {difference[masks['near']].mean():+.2f} |")
    return '\n'.join(lines)


def distance_table(arms, pair, voxel):
    """This function returns the table of the RMS difference from the reference for ranges of the
    distance from metal.  ``voxel`` is the voxel size in mm."""
    label, reference, plastic = pair['pocket_label'], pair['reference'], float(pair['plastic'])
    distance = voxel * ndimage.distance_transform_edt(label == 0)
    solid = (reference >= 0.5 * plastic) | (label > 0)
    inside = (labeled_region(label.shape)
              & (voxel * ndimage.distance_transform_edt(solid) > AIR_DISTANCE_MM))
    masks = [inside & (distance > a) & (distance <= b) for a, b in DISTANCE_RANGES_MM]
    lines = ['| arm | ' + ' | '.join(f'{a} to {b} mm' for a, b in DISTANCE_RANGES_MM) + ' |',
             '|---|' + '---|' * len(masks)]
    for arm, data in arms.items():
        difference = 100 * (data['recon'] - reference) / plastic
        lines.append(f'| {arm} | '
                     + ' | '.join(f'{np.sqrt(np.mean(difference[m] ** 2)):.2f}' for m in masks)
                     + ' |')
    return '\n'.join(lines), [int(m.sum()) for m in masks]


def segmentation_table(arms, sim, masks, plastic):
    """This function returns the table of the segmentation of each pass, compared with the
    pockets.  A pass has two rows if the arm does not use Otsu's masks as they are."""
    region = labeled_region(sim['fractions']['metal'].shape)
    slices = [k for k in range(region.shape[2]) if region[:, :, k].any()]
    truth = mar_measures.true_labels(sim['fractions'], sim['plastics'], sim['metals'])
    streaks = {'all': masks['plastic'], 'streaks': masks['streaks'],
               'no_streaks': masks['plastic'] & ~masks['streaks']}
    lines = ['| arm | pass | masks | thresholds / plastic | false metal | false metal beyond '
             f'{mar_measures.BOUNDARY_DISTANCE:.0f} voxels | missed metal | '
             'metal content outside the mask (%) | plastic voxels with a wrong label, in streaks '
             '| the same, outside streaks |', '|---' * 10 + '|']
    for arm, data in arms.items():
        i = 0
        while f'otsu_labels_pass{i}' in data:
            for kind in ('otsu', 'arm'):
                if f'{kind}_labels_pass{i}' not in data:
                    continue
                s = mar_measures.segmentation_scores(
                    data[f'{kind}_labels_pass{i}'], truth, region, slices, 1, streaks,
                    sim['fractions']['metal'])
                limits = (', '.join(f'{v / plastic:.2f}' for v in data[f'thresholds_pass{i}'])
                          if kind == 'otsu' else '')
                lines.append(
                    f"| {arm} | {i + 1} | {'Otsu' if kind == 'otsu' else 'used'} | {limits} | "
                    f"{s['false_metal_edge'] + s['false_metal_far']} | {s['false_metal_beyond']} "
                    f"| {s['missed_metal_edge'] + s['missed_metal_inner']} | "
                    f"{s['missed_metal_content']:.1f} | {s['wrong_in_streaks']} | "
                    f"{s['wrong_outside_streaks']} |")
            i += 1
    return '\n'.join(lines), int((truth >= 2).sum())


def metal_table(arms, label, plastic):
    """This function returns the table of the mean value inside each metal part."""
    count = label.max()
    cores = [ndimage.distance_transform_edt(label == k) > CORE_DISTANCE
             for k in range(1, count + 1)]
    lines = ['| arm | ' + ' | '.join(f'part {k + 1}' for k in range(count)) + ' |',
             '|---|' + '---|' * count]
    for arm, data in arms.items():
        cells = [f"{data['recon'][c].mean() / plastic:.1f} "
                 f"({data['recon'][c].std() / plastic:.1f})" for c in cores]
        lines.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines), [int(c.sum()) for c in cores]


def volume_table(arms, pair, voxel):
    """This function returns the table of the size of each metal part.  A cell gives the volume of
    the part divided by the volume of its pocket, and in parentheses the Dice coefficient of the
    part and the pocket.  A voxel belongs to the part if its value is above the middle between the
    value of the plastic and the mean value inside the part.  ``voxel`` is the voxel size in mm."""
    label, plastic = pair['pocket_label'], float(pair['plastic'])
    distance, nearest = ndimage.distance_transform_edt(label == 0, return_indices=True)
    closest = np.where(voxel * distance <= METAL_SEARCH_MM, label[tuple(nearest)], 0)
    parts = range(1, label.max() + 1)
    lines = ['| arm | ' + ' | '.join(f'part {k}' for k in parts) + ' |',
             '|---|' + '---|' * len(parts)]
    for arm, data in arms.items():
        cells = []
        for k in parts:
            pocket = label == k
            core = ndimage.distance_transform_edt(pocket) > CORE_DISTANCE
            level = 0.5 * (plastic + data['recon'][core].mean())
            metal = (closest == k) & (data['recon'] > level)
            volume = metal.sum() / pair['pocket_fraction'][closest == k].sum()
            dice = 2 * (metal & pocket).sum() / (metal.sum() + pocket.sum())
            cells.append(f'{volume:.2f} ({dice:.2f})')
        lines.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def shape_table(arms, sim):
    """This function returns the table of Otsu's metal mask of each final reconstruction."""
    region = labeled_region(sim['fractions']['metal'].shape)
    slices = [k for k in range(region.shape[2]) if region[:, :, k].any()]
    truth = mar_measures.true_labels(sim['fractions'], sim['plastics'], sim['metals'])
    lines = ['| arm | Dice coefficient of the metal | false metal | missed metal | '
             'metal content outside the mask (%) |', '|---|---|---|---|---|']
    for arm, data in arms.items():
        plastic_mask, metal_masks, _, _ = segment_plastic_metal(data['recon'], 1)
        labels = mar_measures.labels_from_masks(np.asarray(plastic_mask),
                                                [np.asarray(m) for m in metal_masks])
        s = mar_measures.segmentation_scores(labels, truth, region, slices, 1, None,
                                             sim['fractions']['metal'])
        lines.append(f"| {arm} | {s['dice_metal_0']:.3f} | "
                     f"{s['false_metal_edge'] + s['false_metal_far']} | "
                     f"{s['missed_metal_edge'] + s['missed_metal_inner']} | "
                     f"{s['missed_metal_content']:.1f} |")
    return '\n'.join(lines)


def main(work):
    model, sim = nsi_arms.measured_scan(work)
    pair = nsi_scan_pair.load_pair(work)
    plastic, reference = float(pair['plastic']), pair['reference']
    direct = np.load(os.path.join(work, 'metal_direct.npy'))
    masks, free_share = regions(model, sim, pair, direct)
    arms = {}
    for arm in ARMS:
        path = os.path.join(work, f'arm_{arm}.npz')
        if os.path.exists(path):
            arms[arm] = dict(np.load(path))

    print(f'Plastic attenuation: {plastic:.5f} per mm.')
    print('Voxels of each region: '
          + ', '.join(f'{name} {int(m.sum())}' for name, m in masks.items()) + '.\n')
    sizes = [int((pair['pocket_label'] == k).sum())
             for k in range(1, pair['pocket_label'].max() + 1)]
    print(f'Voxels of each pocket: {sizes}.\n')
    print('Share of the views in which the ray through a voxel meets no metal:\n')
    print('| region | minimum | 10th percentile | median |')
    print('|---|---|---|---|')
    for name in ('plastic', 'near', 'edge'):
        shares = np.percentile(free_share[masks[name]], [0, 10, 50])
        print(f'| {name} | ' + ' | '.join(f'{v:.2f}' for v in shares) + ' |')
    print()

    table, medians = value_table(direct, pair, masks['plastic'])
    print('Percentiles of the direct reconstruction in the plastic, divided by the plastic '
          'attenuation:\n')
    print(table + '\n')
    print('Median value of the direct reconstruction in each pocket, divided by the plastic '
          f"attenuation: {', '.join(medians)}.\n")

    table, count = segmentation_table(arms, sim, masks, plastic)
    print(f'Segmentation of each pass, compared with the {count} voxels of the pockets:\n')
    print(table + '\n')
    print('RMS difference from the scan without metal, in percent of the plastic attenuation:\n')
    print(rms_table(arms, reference, plastic, masks) + '\n')
    voxel = float(model.get_params('delta_voxel'))
    table, counts = distance_table(arms, pair, voxel)
    print('The same difference for ranges of the distance from metal, for the voxels farther than '
          f'{AIR_DISTANCE_MM} mm from air, over {counts} voxels:\n')
    print(table + '\n')
    table, counts = metal_table(arms, pair['pocket_label'], plastic)
    print('Mean value (standard deviation) inside each metal part, divided by the plastic '
          f'attenuation, over {counts} voxels:\n')
    print(table + '\n')
    print('Volume of each metal part divided by the volume of its pocket (Dice coefficient of the '
          'two):\n')
    print(volume_table(arms, pair, voxel) + '\n')
    print("Otsu's segmentation of each reconstruction, compared with the pockets:\n")
    print(shape_table(arms, sim))


if __name__ == '__main__':
    main(sys.argv[1])
