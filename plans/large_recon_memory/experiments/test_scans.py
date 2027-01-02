"""Make or read the test scans of Section 5 of plan.md.

``load`` returns (model, sinogram, weights) for each scan.
"""
import json
import os
import sys

import h5py
import numpy as np

import mbirtorch

FAN_RATIO = 0.10               # half of the detector width, divided by the distance from source to detector
LARGEST_ATTENUATION = 4.0      # largest line integral of the phantom
PHOTONS = 2.0e4                # photons per detector pixel without an object
NOISE_SEED = 0
WEIGHT_TYPE = 'transmission_root'
SIMULATED_SHAPES = {           # (views, detector rows, detector channels)
    'small': (128, 128, 128),
    'half': (801, 1524, 1524),
}
MEASURED = ('fuel_nozzle', 'ornl_comparison')
NOZZLE_AXIAL_PAD = 1.0         # extends the volume above and below the detector, because the nozzle is longer than it
NOZZLE_REFERENCE = 'setC3/hfn_c/reference.h5'        # the reference and its mask, in the folder of the references
NOZZLE_SETTINGS = 'setC3/hfn/screen.json'            # the regularization of the reference, in the same folder
NOZZLE_MIDDLE_SLICES = (248, 824)                    # slices that are far from both ends of the detector
NOZZLE_TOLERANCE = 1e-3        # largest relative difference between the computed and the stored regularization
ORNL_READER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           '../../../surveys/leap_comparison/experiments/ornl')
ORNL_SETTINGS = {              # the settings of the comparison with LEAP, from run_mbirtorch.py of ORNL_READER
    'snr_db': 30, 'sharpness': 1.0, 'positivity_flag': False, 'use_ror_mask': False}


def load(name, source=None, folder=None):
    """Return the model, the sinogram, and the weights of a test scan.

    Args:
        name (str): A key of SIMULATED_SHAPES or an entry of MEASURED.
        source (str, optional): For the fuel nozzle, the HDF5 file of the scan.  For the ORNL comparison scan, the folder in
            which the reader keeps its copy of the weights and the parameters.
        folder (str, optional): For the fuel nozzle, the folder of the references.
    """
    if name in SIMULATED_SHAPES:
        return simulated_scan(SIMULATED_SHAPES[name])
    return fuel_nozzle(source, folder) if name == 'fuel_nozzle' else ornl_comparison(source)


def load_reference(name, folder):
    """Return the converged reconstruction of a test scan and the mask for its error.  Both are read from disk in parts."""
    if name == 'fuel_nozzle':
        file = h5py.File(os.path.join(folder, NOZZLE_REFERENCE), 'r')
        return file['mean'], file['mask']
    return tuple(np.load(os.path.join(folder, file), mmap_mode='r') for file in ('reference.npy', 'mask.npy'))


def simulated_scan(sinogram_shape, fan_ratio=FAN_RATIO):
    """Simulate a noisy cone-beam scan of a Shepp-Logan phantom with a magnification of 2."""
    source_detector_dist = sinogram_shape[2] / 2 / fan_ratio
    angles = np.linspace(0, 2 * np.pi, sinogram_shape[0], endpoint=False)
    model = mbirtorch.ConeBeamModel(sinogram_shape, angles, source_detector_dist=source_detector_dist,
                                    source_iso_dist=source_detector_dist / 2)
    model.set_params(no_warning=True, verbose=0)
    phantom = mbirtorch.gen_shepp_logan_3d(model.get_params('recon_shape'), target_max_attenuation=LARGEST_ATTENUATION)
    sinogram = np.asarray(model.forward_project(phantom))
    # The noise of each view is drawn separately, so no second full array is needed.
    generator = np.random.default_rng(NOISE_SEED)
    for view in sinogram:
        view += generator.standard_normal(view.shape, dtype=np.float32) * np.exp(view / 2) / np.float32(PHOTONS ** 0.5)
    return model, sinogram, mbirtorch.gen_weights(sinogram, WEIGHT_TYPE)


def fuel_nozzle(path, folder):
    """Read the public fuel nozzle scan with the settings of its converged reference."""
    sinogram, model = mbirtorch.preprocess.pymbir.get_sino_and_model(path, auto_crop=True)
    weights = mbirtorch.gen_weights(sinogram, WEIGHT_TYPE)
    model.set_params(no_warning=True, verbose=0)
    with open(os.path.join(folder, NOZZLE_SETTINGS)) as file:
        stored = json.load(file)['regularization']
    computed = model.auto_set_regularization_params(sinogram, weights=weights)
    for name, value in stored.items():
        if abs(computed[name] - value) > NOZZLE_TOLERANCE * value:
            raise ValueError(f'{name} is {computed[name]}, but the reference used {value}.  The sinograms differ.')
    model.set_params(no_warning=True, axial_pad_fraction=NOZZLE_AXIAL_PAD)
    model.auto_set_recon_geometry()
    model.set_params(no_warning=True, auto_regularize_flag=False, **stored)
    return model, sinogram, weights


def ornl_comparison(cache_folder):
    """Read the ORNL comparison scan with the settings of the comparison with LEAP."""
    sys.path.insert(0, ORNL_READER)
    import ornl_data
    ornl_data.CACHE_DIR = cache_folder
    ornl_data.WEIGHTS_CACHE = os.path.join(cache_folder, 'weights_vrc_float32.npy')
    ornl_data.PARAMS_CACHE = os.path.join(cache_folder, 'params.pkl')
    sinogram, weights, params = ornl_data.load()
    cone, volume, shift = params['proj_params']['cone_params'], params['vol_params'], params['miscalib']
    model = mbirtorch.ConeBeamModel(sinogram.shape, params['proj_params']['angles'],
                                    source_detector_dist=cone['src_orig'] + cone['orig_det'],
                                    source_iso_dist=cone['src_orig'])
    model.set_params(no_warning=True, verbose=0, **ORNL_SETTINGS,
                     recon_shape=tuple(int(volume[key]) for key in ('n_vox_x', 'n_vox_y', 'n_vox_z')),
                     delta_det_channel=cone['pix_y'], delta_det_row=cone['pix_x'], delta_voxel=volume['vox_xy'],
                     det_channel_offset=-shift['delta_u'], det_row_offset=-shift['delta_v'])
    return model, sinogram, weights
