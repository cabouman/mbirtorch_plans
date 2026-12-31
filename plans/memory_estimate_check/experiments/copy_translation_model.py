"""Show that copy_ct_model does not keep voxel_row_aspect=1.0 of a TranslationModel.

    python copy_translation_model.py

The script compares a model with its copy, for voxel_row_aspect 2.0 and 1.0.  It needs no GPU.
"""
import mbirtorch
import numpy as np

vectors = mbirtorch.gen_translation_vectors(3, 3, 20., 20.)
volume = np.zeros((6, 64, 64), np.float32)
volume[2:4, 28:36, 28:36] = 1
for aspect in (2.0, 1.0):
    model = mbirtorch.TranslationModel((9, 64, 64), vectors, source_detector_dist=4000., source_iso_dist=2000.)
    model.set_params(voxel_row_aspect=aspect, recon_shape=volume.shape, no_warning=True)
    copy = mbirtorch.copy_ct_model(model)
    sino, sino_copy = (np.asarray(m.forward_project(volume)) for m in (model, copy))
    print(f'voxel_row_aspect {aspect}: the copy has {copy.get_params("voxel_row_aspect")}, and its projection is '
          f'{sino_copy.max() / sino.max():.4g} times the projection of the model')
