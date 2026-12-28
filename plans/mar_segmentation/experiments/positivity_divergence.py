"""Show that MBIR with positivity can diverge.

Usage:
    python positivity_divergence.py

The simulated object is a tube of 8 to 10 mm radius with four plastic plates around it.  The plates
lie outside the field of view of the detector, so the rays see them only in some views.  The script
reconstructs the object with positivity on and off, for a volume with the width of the field of view
and for wider volumes.  It prints the RMS residual of the rays and the change of the last iteration.
The noise has a standard deviation of NOISE, so a good fit has an RMS residual of about that size.  The
script needs about three minutes on a CPU.
"""
import numpy as np

import mbirtorch as mt

NUM_VIEWS, NUM_ROWS, NUM_CHANNELS = 72, 4, 65
PIXEL_MM = 1.016
PLASTIC_VALUE = 0.02         # In 1/mm.
NOISE = 0.02
ITERATIONS = 20
OBJECT_SCALE = 2.2           # The width of the simulated volume, in units of the field of view.


def cone_model(fov_scale, positivity=False):
    """This function returns the model of the scan with a volume of the given width."""
    angles = np.arange(NUM_VIEWS) * 2 * np.pi / NUM_VIEWS
    model = mt.ConeBeamModel((NUM_VIEWS, NUM_ROWS, NUM_CHANNELS), angles,
                             source_detector_dist=634.0, source_iso_dist=375.0)
    model.set_params(no_warning=True, delta_det_channel=PIXEL_MM, delta_det_row=PIXEL_MM,
                     sharpness=1.0, positivity_flag=positivity, verbose=0)
    model.auto_set_recon_geometry(no_warning=True)
    model.resize_recon_fov(fov_scale, fov_scale)
    return model


def simulated_sinogram():
    """This function returns the sinogram of the tube and the four plates, with noise."""
    model = cone_model(OBJECT_SCALE)
    voxel_mm = model.get_params('delta_voxel')
    y, x = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * voxel_mm
                         for n in model.get_params('recon_shape')[:2]], indexing='ij')
    radius = np.hypot(x, y)
    inside = (radius > 8) & (radius < 10)
    for across, along in ((x, y), (y, x)):
        inside |= (np.abs(across) > 22) & (np.abs(across) < 38) & (np.abs(along) < 12)
    image = np.repeat(inside[:, :, None], model.get_params('recon_shape')[2], axis=2)
    sinogram = np.asarray(model.forward_project((image * PLASTIC_VALUE).astype(np.float32)))
    return np.random.default_rng(0).normal(sinogram, NOISE).astype(np.float32)


def main():
    sinogram = simulated_sinogram()
    weights = mt.gen_weights(sinogram, weight_type='transmission_root')
    print('| Volume over field of view | Positivity | RMS residual | Largest value, 1/mm | '
          'Change in the last iteration, % |\n|---|---|---|---|---|')
    for fov_scale in (1.0, 1.2, 1.5, 2.0):
        for positivity in (True, False):
            model = cone_model(fov_scale, positivity)
            recon, info = model.recon(sinogram, weights=weights, max_iterations=ITERATIONS,
                                      stop_threshold_change_pct=0, print_logs=False)
            residual = np.asarray(model.forward_project(recon)) - sinogram
            change = info['recon_params']['stop_threshold_change_pct'][-1]
            print(f"| {fov_scale} | {'on' if positivity else 'off'} | "
                  f'{np.sqrt(np.mean(residual ** 2)):.3g} | {np.max(np.asarray(recon)):.3g} | '
                  f'{change:.2f} |', flush=True)


if __name__ == '__main__':
    main()
