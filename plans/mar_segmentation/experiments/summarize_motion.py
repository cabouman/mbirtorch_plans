"""Make the tables of motion_vs_frame_mask.py and motion_thresholds.py.

Usage:
    python summarize_motion.py <json file> [<json file> ...]

The tables are Markdown.  The first holds the artifact of each arm in the static plastic part.  The
second holds the artifact in the hole around the metal.  The third holds the error against the
true image in the static plastic part.  Every value is an RMS over the middle frames, in percent
of the plastic attenuation.  The fourth holds the metal content, in percent of the true content.
The fifth describes the segmentations of motion_thresholds.py.
A dash marks an arm that did not run.
"""
import json
import sys

ARMS = [('no_mar', 'no MAR'), ('otsu', 'Otsu'),
        ('kittler', 'lower thresholds'),
        ('true_center', 'true metal, middle of frame'), ('true_mean', 'true metal, mean over frame'),
        ('true_view', 'true metal, each view'), ('weights', 'ray weights, no correction'),
        ('kittler_weights', 'ray weights with lower thresholds, no correction')]
SEGMENTATIONS = {'otsu': 'Otsu', 'kittler': 'lower thresholds', 'fixed': 'fixed threshold',
                 'fixed_grown': 'fixed threshold, grown by one voxel'}
TABLES = [('artifact_part', 'Artifact in the plastic part', ARMS),
          ('artifact_hole', 'Artifact in the hole, more than 2 voxels from the metal', ARMS),
          ('metal_content', 'Metal content',
           ARMS + [('ideal', 'ideal sinogram'),
                   ('weights_ideal', 'ideal sinogram, ray weights')]),
          ('error_part', 'Error against the true image in the plastic part',
           ARMS + [('ideal', 'ideal sinogram'),
                   ('weights_ideal', 'ideal sinogram, ray weights')])]


def main(paths):
    runs = []
    for path in paths:
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: (r['object'], r['spectrum'], r['voxels_per_frame']))
    for key, title, arms in TABLES:
        print(f'## {title}\n')
        print('| object | spectrum | voxels per frame | ' + ' | '.join(n for _, n in arms) + ' |')
        print('|---' * (3 + len(arms)) + '|')
        for r in runs:
            cells = ' | '.join(f"{r['measures'][a][key]:.2f}" if a in r['measures'] else '-'
                               for a, _ in arms)
            print(f"| {r['object']} | {r['spectrum']} | {r['voxels_per_frame']:g} | {cells} |")
        print()
    print('## Segmentation of the reconstruction without MAR\n')
    print('| object | spectrum | voxels per frame | method | first threshold / plastic value | '
          'second threshold / plastic value | true metal inside the metal mask |')
    print('|---' * 7 + '|')
    for r in runs:
        for method, found in r.get('segmentation', {}).items():
            low, high = ['-' if t is None else f'{t:.2f}' for t in found['thresholds']]
            print(f"| {r['object']} | {r['spectrum']} | {r['voxels_per_frame']:g} | "
                  f"{SEGMENTATIONS[method]} | {low} | {high} | "
                  f"{100 * found['share_of_metal_in_mask']:.0f}% |")


if __name__ == '__main__':
    main(sys.argv[1:])
