"""This script measures how many iterations each pass of recon_plastic_metal runs, and what the
early stops cost.

Usage:
    python early_stops.py <phantom> <spectrum> <photons> <npz file of otsu_vs_true.py>

recon_plastic_metal calls recon once per pass, with the default stop threshold of 0.2%.  Each call
starts the solver's sequence of voxel partitions again.  The script runs chosen arms of
otsu_vs_true.py twice: with the default stop threshold, and with every pass at 15 iterations.  It
prints the iterations of each pass, the artifact RMS against the ideal arm of the same run, and the
error against the true image.  The npz file gives the true image and the evaluation masks.

The script also reconstructs the ideal sinogram with the weights of gen_weights_mar in three ways:
three passes that each continue the partition sequence of the previous pass, and one call of up to
45 iterations from each of two start images.

Results for large_metal 150kV_Al1mm 1e5 (2026-12-28, mbirtorch 0.2.1):
    With the default stop threshold, passes 2 and 3 of the ideal arm run 1 iteration each, with
    transmission-root weights and with the weights of gen_weights_mar.  With every pass at 15
    iterations, the artifact RMS of otsu changes from 9.95 to 9.93% and that of true_values from
    10.24 to 10.53%.  With the weights of gen_weights_mar, the error of the ideal arm falls from
    11.25 to 9.15%.  It falls to 9.48% if each pass continues the partition sequence.  One call of
    up to 45 iterations reaches 9.47% from the direct reconstruction of the measured sinogram and
    7.92% from that of the ideal sinogram.
"""
import sys

import numpy as np

import mbirtorch as mt
import mar_measures
import mar_sim
import otsu_vs_true as ovt
from measure_otsu_vs_true import evaluation_setup, load

# Each run is (arm of otsu_vs_true.py, weights).  The ideal arm of each kind of weights is the
# reference of the artifact RMS of the other arm with the same weights.
RUNS = [('ideal', 'transmission_root'), ('otsu', 'transmission_root'),
        ('true_values', 'transmission_root'), ('ideal', 'mar'), ('otsu', 'mar')]


def main(phantom, spectrum, photons, path):
    sim = mar_sim.simulate(phantom, spectrum, photons=None if photons == 'none' else float(photons))
    data = load(path)
    if not np.array_equal(data['measured'], sim['measured']):
        raise ValueError(f'{path} does not hold the scan {phantom} {spectrum} {photons}')
    region, slices, masks, truth = evaluation_setup(data)
    plastic_value = data['attenuation_of'][data['plastics'][0]]

    model = mt.ParallelBeamModel(sim['measured'].shape, sim['angles'])
    model.set_params(sharpness=1.0, positivity_flag=True, verbose=0)
    weights = {'transmission_root': mt.gen_weights(sim['measured'], weight_type='transmission_root'),
               'mar': ovt.mar_weights(model, sim, 'otsu')}

    # The recon calls of each pass are counted through a wrapper of model.recon.
    original_recon = model.recon
    original_mar = model.recon_plastic_metal
    counts = []

    def counting_recon(*args, **kwargs):
        recon, recon_dict = original_recon(*args, **kwargs)
        counts.append(recon_dict['recon_params']['num_iterations'])
        return recon, recon_dict

    def scores(recon, reference):
        return mar_measures.image_scores(np.asarray(recon), reference, data['true_image'],
                                         plastic_value, masks)

    print(f'## {phantom} {spectrum} {photons}\n')
    print('| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | '
          'error vs truth (%) |')
    print('|---|---|---|---|---|---|')
    for stop in (None, 0.0):
        if stop is not None:
            model.recon_plastic_metal = (lambda *args, **kwargs:
                                         original_mar(*args, stop_threshold_change_pct=stop, **kwargs))
        model.recon = counting_recon
        ideal = {}
        for arm, kind in RUNS:
            counts.clear()
            recon, _ = ovt.run_mar_arm(model, sim, weights[kind], arm)
            if arm == 'ideal':
                ideal[kind] = recon
            s = scores(recon, ideal[kind])
            artifact = '-' if arm == 'ideal' else f"{s['artifact_all']:.2f}"
            print(f"| {arm} | {kind} | {0.2 if stop is None else stop} | "
                  f"{', '.join(str(c) for c in counts)} | {artifact} | {s['error_all']:.2f} |",
                  flush=True)
        model.recon = original_recon
        model.recon_plastic_metal = original_mar

    print('\nThe ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:\n')
    print('| start image | passes | iterations | error vs truth (%) |')
    print('|---|---|---|---|')
    start = np.asarray(model.recon_direct(sim['measured']))
    np.random.seed(ovt.SEED)
    recon, done = start, 0
    for _ in range(ovt.NUM_PASSES):
        recon, recon_dict = model.recon(sim['ideal'], weights=weights['mar'], init_recon=recon,
                                        max_iterations=done + ovt.ITERATIONS_PER_PASS,
                                        first_iteration=done, logfile_path=None, print_logs=False)
        recon = np.asarray(recon)
        done += recon_dict['recon_params']['num_iterations']
    print(f"| direct reconstruction of the measured sinogram | {ovt.NUM_PASSES}, each continuing "
          f"the partition sequence | {done} | {scores(recon, ideal['mar'])['error_all']:.2f} |")
    total = ovt.NUM_PASSES * ovt.ITERATIONS_PER_PASS
    for name, init in (('direct reconstruction of the measured sinogram', start),
                       ('direct reconstruction of the ideal sinogram', None)):
        np.random.seed(ovt.SEED)
        recon, recon_dict = model.recon(sim['ideal'], weights=weights['mar'], init_recon=init,
                                        max_iterations=total, logfile_path=None, print_logs=False)
        print(f"| {name} | 1 | {recon_dict['recon_params']['num_iterations']} | "
              f"{scores(recon, ideal['mar'])['error_all']:.2f} |", flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:5])
