"""Make the simulated test scans of Section 5 of plan.md.

Each function returns (model, sinogram, weights, phantom).
"""
import numpy as np

import mbirtorch

FAN_RATIO = 0.10               # half of the detector width, divided by the distance from source to detector
LARGEST_ATTENUATION = 4.0      # largest line integral of the phantom
PHOTONS = 2.0e4                # photons per detector pixel without an object
NOISE_SEED = 0
WEIGHT_TYPE = 'transmission_root'
SHAPES = {                     # (views, detector rows, detector channels)
    'small': (128, 128, 128),
    'half': (801, 1524, 1524),
}


def cone_model(sinogram_shape, fan_ratio=FAN_RATIO):
    """Return a cone-beam model with a magnification of 2 and with views over the full circle."""
    source_detector_dist = sinogram_shape[2] / 2 / fan_ratio
    angles = np.linspace(0, 2 * np.pi, sinogram_shape[0], endpoint=False)
    model = mbirtorch.ConeBeamModel(sinogram_shape, angles, source_detector_dist=source_detector_dist,
                                    source_iso_dist=source_detector_dist / 2)
    model.set_params(no_warning=True, verbose=0)
    return model


def simulated_scan(name):
    """Simulate a noisy scan of a Shepp-Logan phantom.  ``name`` is a key of SHAPES."""
    model = cone_model(SHAPES[name])
    phantom = mbirtorch.gen_shepp_logan_3d(model.get_params('recon_shape'), target_max_attenuation=LARGEST_ATTENUATION)
    sinogram = np.asarray(model.forward_project(phantom))
    # The noise of each view is drawn separately, so no second full array is needed.
    generator = np.random.default_rng(NOISE_SEED)
    for view in sinogram:
        view += generator.standard_normal(view.shape, dtype=np.float32) * np.exp(view / 2) / np.float32(PHOTONS ** 0.5)
    return model, sinogram, mbirtorch.gen_weights(sinogram, WEIGHT_TYPE), phantom
