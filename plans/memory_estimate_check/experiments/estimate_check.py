"""Compare the GPU memory that mbirtorch estimates with the peaks that one GPU nightly run measured.

    python estimate_check.py LIB_ROOT METRICS_ROOT RUN_FILE OUT_JSON

LIB_ROOT holds the mbirtorch package of the commit that the run measured.  METRICS_ROOT is a checkout of
mbirtorch_metrics, and RUN_FILE is one of its results/gpu/<branch>/regression_gpu_*.yaml files.  The script
needs no GPU.  The estimates come from the public function mbirtorch.estimate_resources.
"""
import json
import sys

lib_root, metrics_root, run_file, out_file = sys.argv[1:5]
sys.path[:0] = [lib_root, metrics_root + '/tooling/scaling_tests']
import mbirtorch                      # noqa: E402
import performance_tracking as pt     # noqa: E402
import yaml                           # noqa: E402

assert mbirtorch.__file__.startswith(lib_root), mbirtorch.__file__

# The name of the estimate for each operation of the nightly run.  The filter has no estimate of its own.
STEP = {'forward': 'forward', 'back': 'back', 'vcd_nonconst': 'recon'}
# estimate_resources does not accept a denoiser.  For translation CT it copies the model with
# copy_ct_model, which changes voxel_row_aspect (see plan.md, Section 6).
GEOMETRIES = ('parallel', 'cone', 'multiaxis_parallel')

with open(run_file) as f:
    run = yaml.load(f, yaml.CSafeLoader)
config = pt.Config.from_dict(run['config'])
rows, estimates = {}, {}
for cell in run['cells']:
    if cell.get('failed') or cell.get('skipped') or cell['op'] not in STEP or cell['geometry'] not in GEOMETRIES:
        continue
    key = (cell['geometry'], cell['size'], cell['n_devices'])
    if key not in estimates:
        model = pt.make_model(config, cell['geometry'], pt.parse_size_label(cell['size']), 'gpu')
        assert tuple(model.get_params('recon_shape')) == tuple(cell['recon_shape'])
        estimates[key] = mbirtorch.estimate_resources(model, num_gpus=cell['n_devices']), model.memory_check_margin
    estimate, margin = estimates[key]
    # The reported memory includes the safety margin, so the script removes the margin.
    estimate_mb = getattr(estimate, STEP[cell['op']]).gpu_memory_gib * 1024 / (1 + margin)
    rows[pt._cell_key(cell)] = (estimate_mb, cell['mem_mb'])
with open(out_file, 'w') as f:
    json.dump({'date': run['date'], 'commit': run['git_commit'], 'rows': rows}, f)
