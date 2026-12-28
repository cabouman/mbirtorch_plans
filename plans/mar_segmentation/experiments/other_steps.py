"""Measure what limits recon_plastic_metal when its segmentation is perfect.

Usage:
    python other_steps.py [--settings name,name,...] <phantom> <spectrum> [<phantom> <spectrum> ...]

For each phantom and spectrum, the script simulates a scan without noise.  It runs
recon_plastic_metal with the true fractions and the true metal values, as the true_values arm of
otsu_vs_true.py does.  Each setting changes one thing from the base setting:

    base            the scan of mar_sim.py and the defaults of recon_plastic_metal: degree 3,
                    beta 0.002, and 3 passes.
    one_ray         each detector channel holds 1 ray instead of the average of 4.  The sinogram
                    then has no nonlinear partial volume effect at the edges of the metal, but
                    it samples each channel at one point.
    no_partial_volume   each channel averages the negative logs of its 4 rays instead of their
                    intensities.  The sinogram then has no nonlinear partial volume effect.
    projector_data  the path lengths are the projections of the voxel fractions with mbirtorch's
                    projector.  The sinogram then has no nonlinear partial volume effect, and the
                    metal agrees with its voxel image on every ray.
    linear_plastic  the beam hardening of the plastic alone is removed from the sinogram and from
                    the ideal sinogram.  recon_plastic_metal does not model it.
    projector_linear_plastic   projector_data and linear_plastic together.
    degree_5        polynomial degree 5 (the argument order of recon_plastic_metal).
    beta_small      ridge strength beta 0.0002.
    passes_6        6 passes of correction and reconstruction.

The script prints the artifact measures of mar_measures.py as a Markdown table.  Each setting
is measured against the reconstruction of its own ideal sinogram with the same number of passes.
The option --settings runs only the named settings.
"""
import sys

import numpy as np

import mbirtorch as mt
import mbirtorch.preprocess.beam_hardening as bh

import mar_measures
import mar_sim
import otsu_vs_true as otv

# Each setting is (name, scan, keyword arguments of recon_plastic_metal).  A scan is (source,
# rays per channel, linear plastic).  The source is 'analytic' for the scan of mar_sim.py,
# 'analytic_logs' for the same scan with the negative logs averaged over the rays of a channel,
# or 'projector' for path lengths from mbirtorch's projector.
BASE_SCAN = ('analytic', 4, False)
SETTINGS = [('base', BASE_SCAN, {}),
            ('one_ray', ('analytic', 1, False), {}),
            ('no_partial_volume', ('analytic_logs', 4, False), {}),
            ('projector_data', ('projector', 4, False), {}),
            ('linear_plastic', ('analytic', 4, True), {}),
            ('projector_linear_plastic', ('projector', 4, True), {}),
            ('degree_5', BASE_SCAN, {'order': 5}),
            ('beta_small', BASE_SCAN, {'beta': 2e-4}),
            ('passes_6', BASE_SCAN, {'num_BH_iterations': 6})]


def projector_scan(sim, model):
    """This function returns a copy of ``sim`` whose sinograms use the projections of the voxel
    fractions as path lengths.  The sinograms have no noise."""
    materials = list(sim['fractions'])
    lengths = {m: np.asarray(model.forward_project(sim['fractions'][m].astype(np.float32)),
                             dtype=np.float64)[..., None] for m in materials}

    def log_transmission(names):
        return -np.log(mar_sim.transmission(lengths, names, sim['energies'],
                                            sim['spectrum_weights'], mar_sim.VOXEL_CM))

    out = dict(sim)
    out['measured'] = log_transmission(materials).astype(np.float32)
    out['plastic_part'] = log_transmission(sim['plastics']).astype(np.float32)
    out['plastic_linear'] = sum(sim['attenuation'][m] * lengths[m][..., 0]
                                for m in sim['plastics']).astype(np.float32)
    metal_part = sum(sim['attenuation'][m] * lengths[m][..., 0] for m in sim['metals'])
    out['ideal'] = (out['plastic_part'] + metal_part).astype(np.float32)
    return out


def make_scan(phantom, spectrum, scan, model, cache):
    """This function returns the simulated scan of one setting.  ``cache`` holds the analytic
    scans by their number of rays."""
    source, rays, linear_plastic = scan
    if rays not in cache:
        cache[rays] = mar_sim.simulate(phantom, spectrum, photons=None, rays_per_channel=rays)
    if source == 'analytic':
        sim = cache[rays]
    elif source == 'analytic_logs':
        sim = mar_sim.simulate(phantom, spectrum, photons=None, rays_per_channel=rays,
                               average_logs=True)
    else:
        sim = projector_scan(cache[rays], model)
    if linear_plastic:
        shift = sim['plastic_part'] - sim['plastic_linear']
        sim = dict(sim, measured=sim['measured'] - shift, ideal=sim['ideal'] - shift)
    return sim


def run(model, sim, ideal, **kwargs):
    """This function runs recon_plastic_metal with the true fractions and true metal values, or
    with the ideal correction if ``ideal`` is True."""
    settings = dict(num_BH_iterations=otv.NUM_PASSES, max_iterations=otv.ITERATIONS_PER_PASS,
                    num_metal=sim['num_metal'], verbose=0, logfile_path=None)
    settings.update(kwargs)
    weights = mt.gen_weights(sim['measured'], weight_type='transmission_root')
    bh.segment_plastic_metal = otv.Segmenter(sim, 'true_values', [])
    if ideal:
        bh.correct_sino_plastic_metal = lambda *args, **kw: sim['ideal'].copy()
    else:
        bh._est_plastic_metal_sinos_from_recon = otv.estimate_with_true_metal(
            sim, otv.labeled_region(sim['true_image'].shape))
    try:
        np.random.seed(otv.SEED)
        recon, _ = model.recon_plastic_metal(sim['measured'], weights, **settings)
    finally:
        bh.segment_plastic_metal = otv.ORIGINAL_SEGMENT
        bh._est_plastic_metal_sinos_from_recon = otv.ORIGINAL_ESTIMATE
        bh.correct_sino_plastic_metal = otv.ORIGINAL_CORRECT
    return np.asarray(recon, dtype=np.float32)


def main(cases, names=None):
    print('| phantom | spectrum | setting | artifact, all (%) | artifact, near (%) | '
          'artifact, far (%) |')
    print('|---|---|---|---|---|---|')
    for phantom, spectrum in cases:
        cache, scans, ideals = {}, {}, {}
        for name, scan, kwargs in SETTINGS:
            if names is not None and name not in names:
                continue
            if not cache:
                first = mar_sim.simulate(phantom, spectrum, photons=None)
                cache[BASE_SCAN[1]] = first
                model = mt.ParallelBeamModel(first['measured'].shape, first['angles'])
                model.set_params(sharpness=1.0, positivity_flag=True, verbose=0)
            if scan not in scans:
                scans[scan] = make_scan(phantom, spectrum, scan, model, cache)
            sim = scans[scan]
            # The ideal reference runs the same number of passes as the setting.
            passes = kwargs.get('num_BH_iterations', otv.NUM_PASSES)
            if (scan, passes) not in ideals:
                ideals[scan, passes] = run(model, sim, ideal=True, num_BH_iterations=passes)
            recon = run(model, sim, ideal=False, **kwargs)

            shape = sim['true_image'].shape
            region = otv.labeled_region(shape)
            slices = [k for k in range(shape[2]) if region[:, :, k].any()]
            distance = mar_measures.metal_distance(sim['fractions'], sim['metals'])
            masks = mar_measures.evaluation_masks(region, distance, slices)
            plastic = sim['attenuation'][sim['plastics'][0]]
            s = mar_measures.image_scores(recon, ideals[scan, passes], sim['true_image'],
                                          plastic, masks)
            print(f"| {phantom} | {spectrum} | {name} | {s['artifact_all']:.2f} | "
                  f"{s['artifact_near']:.2f} | {s['artifact_far']:.2f} |", flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    names = None
    if args and args[0] == '--settings':
        names = args[1].split(',')
        args = args[2:]
    main(list(zip(args[0::2], args[1::2])), names)
