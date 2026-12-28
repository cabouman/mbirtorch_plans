"""Make a figure of one run of otsu_vs_true.py.

Usage:
    python figure_otsu_vs_true.py <npz file> <png file> [slice]

The top row shows one slice of the true image and of eight reconstructions.  The bottom row
shows Otsu's labels in the first pass of the otsu arm, and the difference between each
reconstruction and its ideal reconstruction.  The ideal reconstruction of a MAR arm is the
reconstruction of the ideal arm.  The FBP and MBIR references have ideal reconstructions of their
own.  All images come from simulated data.
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from measure_otsu_vs_true import evaluation_setup, load

# A diverging map: blue for negative, a neutral gray at zero, red for positive.
DIFFERENCE_MAP = LinearSegmentedColormap.from_list(
    'blue_gray_red', ['#0e3d7e', '#257de0', '#efefef', '#ec4647', '#8e1b1c'])
# Label colors: air, plastic, metal 1, metal 2.
LABEL_MAP = ListedColormap(['#191919', '#9a9a9a', '#f2a600', '#ffffff'])

PANELS = [('fbp', 'FBP'), ('mbir', 'MBIR, no MAR'), ('otsu', 'MAR, Otsu'),
          ('otsu_dilated', 'MAR, Otsu, metal\ngrown by 1 voxel'), ('true_binary', 'MAR, true labels'),
          ('dilated', 'MAR, true labels, metal\ngrown by 1 voxel'),
          ('true_values', 'MAR, true fractions\nand metal values'), ('ideal', 'MAR, ideal correction')]


def main(npz_path, png_path, slice_index=None):
    data = load(npz_path)
    evaluation_setup(data)
    plastic = data['attenuation_of'][data['plastics'][0]]
    k = data['true_image'].shape[2] // 2 if slice_index is None else int(slice_index)
    fig, axes = plt.subplots(2, len(PANELS) + 1, figsize=(2.1 * (len(PANELS) + 1), 4.8),
                             constrained_layout=True)
    image_window = dict(cmap='gray', vmin=-0.3 * plastic, vmax=2.0 * plastic)
    axes[0, 0].imshow(data['true_image'][:, :, k], **image_window)
    axes[0, 0].set_title('true image', fontsize=8)
    labels = data.get('otsu_labels_otsu_pass0')
    if labels is not None:
        axes[1, 0].imshow(labels[:, :, k], cmap=LABEL_MAP, vmin=-0.5, vmax=3.5,
                          interpolation='nearest')
        axes[1, 0].set_title('Otsu labels, pass 1', fontsize=8)
    for j, (arm, title) in enumerate(PANELS, start=1):
        key = f'recon_{arm}'
        if key not in data:
            axes[0, j].set_visible(False)
            axes[1, j].set_visible(False)
            continue
        axes[0, j].imshow(data[key][:, :, k], **image_window)
        axes[0, j].set_title(title, fontsize=8)
        reference = data.get(f'recon_{arm}_ideal', data['recon_ideal'])[:, :, k]
        shown = axes[1, j].imshow((data[key][:, :, k] - reference) / plastic * 100,
                                  cmap=DIFFERENCE_MAP, vmin=-20, vmax=20)
        axes[1, j].set_title('minus ideal', fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    bar = fig.colorbar(shown, ax=axes[1, :], shrink=0.8, aspect=30)
    bar.set_label('difference, % of plastic attenuation', fontsize=8)
    bar.ax.tick_params(labelsize=7)
    fig.suptitle(f'{npz_path.split("/")[-1][:-4]}: simulated scan, slice {k}.  '
                 f'Gray window -0.3 to 2.0 times the plastic attenuation.', fontsize=9)
    fig.savefig(png_path, dpi=150)


if __name__ == '__main__':
    main(*sys.argv[1:])
