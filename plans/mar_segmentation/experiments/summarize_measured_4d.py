"""Make the tables of measured_4d.md from the output of measured_4d.py.

Usage:
    python summarize_measured_4d.py <arms_json> ...

The script prints one section of Markdown tables for each file of the command arms.  The groups of
frames in GROUPS belong to the scan Tella_15cP.  A frame is at rest if none of its views sees the
motion.
"""
import json
import sys

import numpy as np

from measured_4d import percent_rms

GROUPS = {'at rest': range(1, 9), 'start of motion': range(9, 14), 'motion': range(14, 23)}
MEASURES = {'free_smooth': 'Rays that miss the metal',
            'near_smooth': 'Rays that miss the metal, next to the metal',
            'metal_fitted': 'Rays through the metal'}
FRAMES_PER_ROTATION = 6      # The default of MACE4DModel.


def positions(frames, group):
    """This function returns the positions of the frames of a group in a list of frames."""
    return [i for i, t in enumerate(frames) if t in group]


def error_table(measures, key, noise=None):
    """This function returns the error of each arm in each group of frames, for one measure."""
    lines = ['| Arm | ' + ' | '.join(GROUPS) + ' |', '|' + '---|' * (len(GROUPS) + 1)]
    rows = {arm: [percent_rms(m[key], positions(m['frames'], g)) for g in GROUPS.values()]
            for arm, m in measures.items()}
    if noise is not None:
        # Both frames of a comparison must be in the group.
        rows['difference after one rotation'] = [
            percent_rms(noise, [i for i in positions(noise['frames'], g)
                                if noise['frames'][i] + FRAMES_PER_ROTATION in g])
            for g in GROUPS.values()]
    for arm, cells in rows.items():
        lines.append(f'| {arm} | ' + ' | '.join('-' if c is None else f'{c:.1f}' for c in cells)
                     + ' |')
    return lines


def value_table(measures):
    """This function returns the values that describe the metal of each arm."""
    lines = ['| Arm | Predicted over measured attenuation, metal rays | Mean value in the metal, 1/mm '
             '| Mean value in the plastic, 1/mm | Change in the last iteration, % |',
             '|---|---|---|---|---|']
    for arm, m in measures.items():
        lines.append(f"| {arm} | {m['predicted_over_measured']:.3f} | {m['mean_in_metal']:.4f} | "
                     f"{m['mean_in_plastic']:.4f} | {m['last_change_pct']:.2f} |")
    return lines


def frame_table(out):
    """This function returns the measures of the masks for each group of frames."""
    frames = out['measures']['no_mar']['frames']
    motion = np.abs(out['motion']['motion_in_one_frame_voxels']) * out['voxel_mm']
    middle = out['motion']['quantiles'].index(0.5)
    lines = ['| Frames | Motion of the median metal slice in one frame, mm | Overlap of the metal masks '
             'after one frame | Median share of views that miss the metal | Blocked part of the '
             'plastic, % |', '|---|---|---|---|---|']
    for name, group in GROUPS.items():
        # Entry t of the motion lists compares the frames t and t + 2.
        pairs = [t for t in range(len(motion)) if t in group and t + 2 in group]
        inside = positions(frames, group)
        lines.append(
            f"| {name} | {motion[pairs, middle].mean():.2f} | "
            f"{np.mean([out['motion']['mask_overlap_after_one_frame'][t] for t in pairs]):.2f} | "
            f"{np.mean([out['rays_without_metal']['median_share'][i] for i in inside]):.2f} | "
            f"{100 * np.mean([out['rays_without_metal']['blocked_part'][i] for i in inside]):.1f} |")
    return lines


def main(paths):
    for path in paths:
        with open(path) as f:
            out = json.load(f)
        settings = out['settings']
        first = settings['first_frame']
        print(f"## Voxels of {out['voxel_mm']:.2f} mm, {settings['iterations']} iterations, "
              f"frames {first} to {first + settings['num_frames'] - 1}\n")
        print(f"Sinogram {out['sinogram_shape']}, volume {out['recon_shape']}.  Thresholds of "
              f"fixed_masks {out['thresholds']} 1/mm.  Otsu's thresholds "
              f"{[round(t, 4) for t in out['otsu_thresholds']]} 1/mm.  Otsu's masks hold "
              f"{100 * out['masks']['share_of_fixed_in_otsu']:.0f}% of the attenuation in the fixed "
              f"masks and {100 * out['masks']['volume_otsu_over_fixed']:.0f}% of their volume.\n")
        print('The errors are RMS values in percent of the mean attenuation of the rays.\n')
        for key, title in MEASURES.items():
            print(f'### {title}\n')
            print('\n'.join(error_table(out['measures'], key,
                                        out['noise'] if key == 'free_smooth' else None)) + '\n')
        print('### Metal\n')
        for table in (value_table(out['measures']), frame_table(out)):
            print('\n'.join(table) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:])
