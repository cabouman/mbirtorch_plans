"""Find the sigma_x that makes a coarse reconstruction agree with the converged reconstruction on the full grid.

    python match_regularization.py small --folder out --factors 2 4 --sigma-x-factors 0.25 0.5 1.0

The script averages the converged reference over blocks of voxels, and it records the error of the coarse reconstruction against
these averages after each iteration.  See run_starts.md.
"""
import argparse
import json
import os

import numpy as np

import coarse_recon
import run_starts              # it also adds the folder of the two shared modules to the search path
import measure
import test_scans

MASK_LEVEL = 0.999             # a coarse voxel counts if at least this fraction of it is in the mask of the reference


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scan', choices=[*test_scans.SIMULATED_SHAPES, *test_scans.MEASURED])
    parser.add_argument('--source', help='file of a measured scan; see test_scans.load')
    parser.add_argument('--folder', required=True, help='folder of the reference')
    parser.add_argument('--results', help='folder of the results (default: the folder of the reference)')
    parser.add_argument('--factors', type=int, nargs='+', default=[2, 4])
    parser.add_argument('--sigma-x-factors', type=float, nargs='+', default=[0.125, 0.25, 0.5, 1.0, 1.41],
                        help='factors between sigma_x of a grid and sigma_x of a grid with voxels half as large')
    parser.add_argument('--schedule', choices=coarse_recon.SCHEDULES, default='default')
    parser.add_argument('--iterations', type=int, default=run_starts.NUM_ITERATIONS)
    args = parser.parse_args()

    results = args.results or args.folder
    os.makedirs(results, exist_ok=True)
    model, sinogram, weights = test_scans.load(args.scan, args.source, args.folder)
    model.auto_set_regularization_params(sinogram, weights=weights)
    model.configure_devices(num_devices=1)
    device = model.torch_device
    reference, mask = (np.asarray(array) for array in test_scans.load_reference(args.scan, args.folder))
    records = []
    for factor in args.factors:
        data = coarse_recon.bin_detector(sinogram, weights, factor, device)
        shape = coarse_recon.coarse_model(model, factor).get_params('recon_shape')
        means = coarse_recon.average_blocks(reference, factor, shape, device)
        inside = coarse_recon.average_blocks(mask.astype(np.float32), factor, shape, device) >= MASK_LEVEL
        for sigma_x_factor in args.sigma_x_factors:
            coarse = coarse_recon.coarse_model(model, factor, sigma_x_factor ** np.log2(factor))
            record, _ = run_starts.run(coarse, *data, 0, means, inside, schedule=args.schedule, num_iterations=args.iterations)
            records.append({'factor': factor, 'sigma_x_factor': sigma_x_factor, 'schedule': args.schedule, **record})
            errors = [f'{error["total"]:.4f}' for error in record['error_after_each_iteration']]
            print(f'factor {factor}, sigma_x factor {sigma_x_factor}: {record["seconds"]:.1f} s, errors {" ".join(errors)}',
                  flush=True)
            name = f'regularization_{args.scan}_{args.schedule}_{os.environ.get("SLURM_JOB_ID", "local")}.json'
            with open(os.path.join(results, name), 'w') as file:
                json.dump({'environment': measure.environment(), 'scan': args.scan, 'runs': records}, file, indent=1)


if __name__ == '__main__':
    main()
