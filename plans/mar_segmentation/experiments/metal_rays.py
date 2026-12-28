"""Show how strongly gen_weights_mar lowers the weights of the rays through metal in each scan.

Usage:
    python metal_rays.py <folder of the npz files of otsu_vs_true.py> [<work folder> ...]

Each work folder holds the files of nsi_scan_pair.py.  gen_weights_mar multiplies the weight of a
ray through metal by exp(-gamma y), where y is the sinogram value of the ray.  So the effect of a
given gamma depends on the sinogram values.  The script prints a table in Markdown.  Each row
gives one scan: the share of the rays that meet metal, percentiles of their sinogram values, and
this factor with gamma 3 and with gamma 10 at the 10th percentile and at the median of y.  The
metal mask is that of gen_weights_mar, which is Otsu's segmentation of the direct reconstruction.
"""
import glob
import os
import sys

import numpy as np

import mbirtorch as mt
from mbirtorch.preprocess.recon_utils import multi_threshold_otsu

import nsi_scan_pair
from measure_otsu_vs_true import load

PERCENTILES = [10, 50, 90, 100]
GAMMAS = [3, 10]


def table_row(name, model, sino, direct):
    """This function returns the row of one scan."""
    metal_threshold = multi_threshold_otsu(direct, classes=3)[1]
    mask = (direct > metal_threshold).astype(np.float32)
    values = sino[np.asarray(model.forward_project(mask)) > 0]
    cells = [f'{100 * values.size / sino.size:.1f}']
    cells += [f'{v:.2f}' for v in np.percentile(values, PERCENTILES)]
    cells += [f'{np.exp(-gamma * np.percentile(values, p)):.1e}' for gamma in GAMMAS
              for p in (10, 50)]
    return f'| {name} | ' + ' | '.join(cells) + ' |'


def main(folder, works):
    print('| scan | rays through metal (%) | '
          + ' | '.join(f'y, {p}%' for p in PERCENTILES) + ' | '
          + ' | '.join(f'factor, gamma {g}, y at {p}%' for g in GAMMAS for p in (10, 50)) + ' |')
    print('|---|' + '---|' * (1 + len(PERCENTILES) + 2 * len(GAMMAS)))
    for work in works:
        sino, model = nsi_scan_pair.load_scan(work, 'metal')
        voxel = float(model.get_params('delta_voxel'))
        direct = np.load(os.path.join(work, 'metal_direct.npy'))
        print(table_row(f'NSI scan, {voxel:.2f} mm', model, sino, direct))
    for path in sorted(glob.glob(os.path.join(folder, '*_1e5.npz'))):
        data = load(path)
        model = mt.ParallelBeamModel(data['measured'].shape, data['angles'])
        print(table_row(os.path.splitext(os.path.basename(path))[0], model, data['measured'],
                        data['recon_fbp']))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
