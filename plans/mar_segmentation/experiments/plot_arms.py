"""Plot the artifact RMS of the main arms for every noisy case.

Usage:
    python plot_arms.py <png file>

The script reads the first table of results/otsu_vs_true_summary.md.  Each row of the plot is one
simulated scan.  The markers show MBIR without metal artifact reduction (MAR), MAR with Otsu's
segmentation, MAR with the best of the nine other segmentations, and MAR with the true fractions and
the true metal values.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SUMMARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results',
                       'otsu_vs_true_summary.md')

# The columns of the arms that change only the masks.
SEGMENTATIONS = ['Otsu, metal dilated', 'Otsu, metal dilated 2', 'best thresholds',
                 'Otsu metal, true plastic', 'true metal, Otsu plastic', 'true labels',
                 'true, metal dilated', 'true, metal eroded', 'true fractions']
NAMES = {'rods': 'iron rods, 7 and 5 mm', 'wires': 'iron wires, 1 mm, and rod, 3 mm',
         'two_metals': 'aluminum, 10 mm, and iron, 5 mm', 'large_metal': 'iron rods, 14 and 4 mm',
         'iron_aluminum': 'iron, 14 mm, and aluminum, 10 mm'}
SPECTRA = {'200kV_Cu0.9mm': '200 kV', '150kV_Al1mm': '150 kV'}
INK, SECONDARY, GRID = '#191919', '#666666', '#e4e4e4'

# The title counts the scans in which the best segmentation gains less than this percentage.
SMALL_GAIN = 10


def read_table(path):
    """This function returns the first table of the summary file as {run: {column: value}}."""
    lines = open(path).read().split('\n')
    start = next(i for i, line in enumerate(lines) if line.startswith('| run |'))
    columns = [c.strip() for c in lines[start].strip('|').split('|')][1:]
    table = {}
    for line in lines[start + 2:]:
        if not line.startswith('|'):
            break
        cells = [c.strip() for c in line.strip('|').split('|')]
        table[cells[0]] = {c: float(v) for c, v in zip(columns, cells[1:]) if v}
    return table


def main(png_path):
    rows = []
    for run, v in read_table(SUMMARY).items():
        if not run.endswith('_1e5'):
            continue
        phantom = next(p for p in NAMES if run.startswith(p + '_'))
        spectrum = run[len(phantom) + 1:-len('_1e5')]
        rows.append((v['Otsu'], f'{NAMES[phantom]}, {SPECTRA[spectrum]}', v['MBIR, no MAR'],
                     min(v[s] for s in SEGMENTATIONS), v['true fractions and metal values']))
    rows.sort()

    series = [('MBIR, no MAR', 2, dict(marker='o', facecolors='#ffffff', edgecolors='#8a8a8a')),
              ('MAR, Otsu', 0, dict(marker='o', color='#257de0', edgecolors='#ffffff')),
              ('MAR, best of nine other segmentations', 3,
               dict(marker='D', color='#f47230', edgecolors='#ffffff')),
              ('MAR, true fractions and true metal values', 4,
               dict(marker='^', color='#00b894', edgecolors='#ffffff'))]
    # The three MAR markers of a row are drawn on lines of their own, so that they do not overlap.
    offsets = {2: 0.0, 0: 0.24, 3: 0.0, 4: -0.24}
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for y in range(len(rows)):
        ax.axhspan(y - 0.5, y + 0.5, color='#f7f7f7' if y % 2 else '#ffffff', zorder=0)
    for name, column, style in series:
        ax.scatter([r[column] for r in rows], [y + offsets[column] for y in range(len(rows))],
                   s=58, linewidths=1.2, label=name, zorder=3, **style)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=9.5, color=INK)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(0, 16.5)
    ax.set_xlabel('artifact RMS, percent of the plastic attenuation', fontsize=9.5, color=SECONDARY)
    ax.tick_params(axis='both', length=0, labelcolor=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=1)
    for side in ax.spines.values():
        side.set_visible(False)
    # Columns 0 and 3 of a row hold the values of Otsu and of the best other segmentation.
    small = sum(r[3] > (1 - SMALL_GAIN / 100) * r[0] for r in rows)
    fig.suptitle(f'A better segmentation lowers the artifact by less than {SMALL_GAIN}% in {small} of '
                 f'{len(rows)} scans', fontsize=13, fontweight='bold', color=INK, x=0.02, ha='left',
                 y=0.985)
    fig.text(0.02, 0.918, 'Simulated scans of metal parts in plastic.  Each row is one scan.',
             fontsize=9.5, color=SECONDARY)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0.01, 0.912), ncol=2,
               frameon=False, fontsize=9.5, handletextpad=0.3, columnspacing=1.5)
    fig.subplots_adjust(left=0.37, right=0.98, top=0.80, bottom=0.10)
    fig.savefig(png_path, dpi=200, facecolor='#ffffff')


if __name__ == '__main__':
    main(sys.argv[1])
