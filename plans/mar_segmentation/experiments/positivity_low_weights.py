"""Show how positivity acts on MBIR when the rays through metal have very low weights.

Usage:
    python positivity_low_weights.py

The simulated object is a plastic tube with an iron ring pattern inside.  The scan covers one third
of a rotation, as one time frame of a 4D scan does.  The rays through metal have beam hardening, and
they get the weights of gen_weights_mar with gamma 10.  The script reconstructs the object with
positivity on and off, and it prints the total attenuation that the reconstruction predicts for the
metal rays, divided by the measured one.  The script needs a few minutes on a CPU.
"""
import numpy as np

import mbirtorch as mt

NUM_VIEWS, VIEWS_PER_ROTATION = 48, 144
NUM_ROWS, NUM_CHANNELS = 16, 64
PIXEL_MM = 0.6
FINE = 2                     # The simulated detector has pixels that are smaller by this factor.
PLASTIC_VALUE, METAL_VALUE = 0.015, 0.6      # In 1/mm.
HARDENING = 0.25             # The metal attenuation p is measured as p / (1 + HARDENING * p).
NOISE = 0.004                # The noise of a ray without attenuation.
GAMMA = 10.0
METAL_RAY = 0.05             # A ray with a larger metal attenuation is a metal ray.
ITERATIONS = (10, 30, 60)


def cone_model(refinement=1, positivity=False):
    """This function returns the model of the scan with a detector that is finer by a factor."""
    angles = np.arange(NUM_VIEWS) * 2 * np.pi / VIEWS_PER_ROTATION
    model = mt.ConeBeamModel((NUM_VIEWS, NUM_ROWS * refinement, NUM_CHANNELS * refinement), angles,
                             source_detector_dist=634.0, source_iso_dist=375.0)
    pixel = PIXEL_MM / refinement
    model.set_params(no_warning=True, delta_det_channel=pixel, delta_det_row=pixel,
                     sharpness=1.0, positivity_flag=positivity, verbose=0)
    model.auto_set_recon_geometry(no_warning=True)
    return model


def simulated_scan():
    """This function returns the noisy sinogram and the mask of the metal rays."""
    model = cone_model(FINE)
    voxel_mm = model.get_params('delta_voxel')
    y, x, z = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * voxel_mm
                            for n in model.get_params('recon_shape')], indexing='ij')
    radius = np.hypot(x, y)
    plastic = ((radius > 7.5) & (radius < 9)) | (radius < 2)
    # The metal is a set of tilted rings of 4 mm radius, which resembles a spring.
    height = (z + 0.7 * np.arctan2(y, x)) % 4.4 - 2.2
    metal = (np.abs(radius - 4) < 0.5) & (np.abs(height) < 0.5)
    plastic_part, metal_part = [
        np.asarray(model.forward_project((mask * value).astype(np.float32)))
        for mask, value in ((plastic, PLASTIC_VALUE), (metal, METAL_VALUE))]
    blocks = (NUM_VIEWS, NUM_ROWS, FINE, NUM_CHANNELS, FINE)
    sinogram = (plastic_part + metal_part / (1 + HARDENING * metal_part)).reshape(blocks)
    sinogram = sinogram.mean(axis=(2, 4))
    metal_rays = metal_part.reshape(blocks).max(axis=(2, 4)) > METAL_RAY
    noise = np.random.default_rng(0).normal(0, NOISE * np.exp(sinogram / 2))
    return (sinogram + noise).astype(np.float32), metal_rays


def main():
    sinogram, metal_rays = simulated_scan()
    weights = np.exp(-sinogram * (1 + GAMMA * metal_rays)).astype(np.float32)
    print('| Positivity | Iterations | Predicted over measured attenuation, metal rays | '
          'Largest value, 1/mm |\n|---|---|---|---|')
    for positivity in (True, False):
        model = cone_model(positivity=positivity)
        for iterations in ITERATIONS:
            np.random.seed(0)    # The solver draws its pixel subsets from this state.
            recon, _ = model.recon(sinogram, weights=weights, max_iterations=iterations,
                                   stop_threshold_change_pct=0, print_logs=False)
            predicted = np.asarray(model.forward_project(recon))
            ratio = predicted[metal_rays].sum() / sinogram[metal_rays].sum()
            print(f"| {'on' if positivity else 'off'} | {iterations} | {ratio:.2f} | "
                  f'{np.max(np.asarray(recon)):.2f} |', flush=True)


if __name__ == '__main__':
    main()
