"""Reproducible CDT experiment runner. Run: python -m scripts.experiments.cdt_pipeline"""
import csv
import json
import math
import time
from pathlib import Path
import numpy as np

from scripts.training.train_cir_cdt import train
from scripts.evaluation.model_loading import load_model
from scripts.evaluation.filter_metrics import compare_neural
from scripts.evaluation.control_metrics import make_reference, control_metrics

CONFIG = {
    'cir': {'alpha': 0.5, 'beta': 0.2, 'sigma': math.sqrt(0.05)},
    'R_values': [0.001,0.01, 0.1, 0.5],
    'extreme_fractions': [0.0, 0.1, 0.2, 0.3],
    'training_seeds': [42, 43, 44],
    'test_seeds': [2027, 2028, 2029],
    'steps': 2000, 'batch_size': 1000, 'n_observations': 10,
    'horizon': 0.2, 'n_time_steps': 20, 'learning_rate': 0.001,
    'validation_points': 40, 'test_points': 200,
    'extreme_sigma': 3.0,
    'output_dir': 'results/cdt_pipeline',
    'reuse_checkpoints': True,
    'run_training': True,
    'run_validation': True,
    # Filtering requires a separately audited importance-weight implementation.
    'run_filtering': False,  # Exploratory only until importance weights audited.
    'filter_experiment_ids': [],
    'filter_N': 500, 'filter_seed': 123, 'filter_substeps': 20,
}


def _id(R, fraction, seed):
    return f'R_{R:g}_extreme_{fraction:.1f}_seed_{seed}'


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(config=None):
    cfg = dict(CONFIG if config is None else config)
    cir = cfg['cir']
    alpha, beta, sigma = (float(cir[k]) for k in ('alpha', 'beta', 'sigma'))
    if alpha <= 0 or beta <= 0 or sigma <= 0 or 2 * alpha < sigma**2:
        raise ValueError('Invalid CIR parameters or Feller condition')
    if cfg['batch_size'] % cfg['n_observations']:
        raise ValueError('batch_size must be divisible by n_observations')
    if any(not 0 <= f <= 1 for f in cfg['extreme_fractions']):
        raise ValueError('Invalid extreme fraction')
    root = Path(cfg['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    (root / 'pipeline_config.json').write_text(json.dumps(cfg, indent=2))
    records = []
    for R in cfg['R_values']:
        if R <= 0:
            raise ValueError('R must be positive')
        # Same independent test sets for every network at a given R.
        references = {}
        if cfg['run_validation']:
            for test_seed in cfg['test_seeds']:
                references[test_seed] = make_reference(
                    seed=test_seed, n_points=cfg['test_points'], R=R,
                    horizon=cfg['horizon'], alpha=alpha, beta=beta, sigma=sigma)
        for fraction in cfg['extreme_fractions']:
            for seed in cfg['training_seeds']:
                name = _id(R, fraction, seed)
                checkpoint = root / 'models' / name
                weights_ok = all((checkpoint / f).exists() for f in
                                 ('config.json', 'n0.weights.h5', 'n.weights.h5'))
                if weights_ok:
                    existing = json.loads((checkpoint / 'config.json').read_text())
                    required = {'R': R, 'alpha': alpha, 'beta': beta, 'sigma': sigma,
                                'horizon': cfg['horizon'], 'extreme_fraction': fraction,
                                'seed': seed, 'steps': cfg['steps'],
                                'batch_size': cfg['batch_size'],
                                'n_time_steps': cfg['n_time_steps'],
                                'learning_rate': cfg['learning_rate'],
                                'extreme_sigma': cfg['extreme_sigma']}
                    weights_ok = all(k in existing and math.isclose(float(existing[k]), float(v),
                                          rel_tol=1e-6, abs_tol=1e-8) for k, v in required.items())
                if cfg['run_training'] and not (cfg['reuse_checkpoints'] and weights_ok):
                    start = time.perf_counter()
                    train(steps=cfg['steps'], batch_size=cfg['batch_size'], seed=seed,
                          output=str(checkpoint), R=R, horizon=cfg['horizon'],
                          n_time_steps=cfg['n_time_steps'], learning_rate=cfg['learning_rate'],
                          n_observations=cfg['n_observations'],
                          validation_points=cfg['validation_points'],
                          extreme_fraction=fraction, extreme_sigma=cfg['extreme_sigma'],
                          alpha=alpha, beta=beta, sigma=sigma)
                    print(f'Trained {name} in {time.perf_counter()-start:.1f}s', flush=True)
                elif not weights_ok:
                    raise FileNotFoundError(f'Missing checkpoint: {checkpoint}')
                if cfg['run_validation']:
                    saved = json.loads((checkpoint / 'config.json').read_text())
                    for key, expected in [('R', R), ('alpha', alpha), ('beta', beta),
                                          ('sigma', sigma), ('horizon', cfg['horizon']),
                                          ('extreme_fraction', fraction), ('seed', seed)]:
                        if not math.isclose(float(saved[key]), float(expected), rel_tol=1e-6, abs_tol=1e-8):
                            raise ValueError(f'Checkpoint mismatch for {name}: {key}')
                    model = load_model(checkpoint)
                    for test_seed, reference in references.items():
                        metrics = control_metrics(model, reference)
                        records.append(dict(R=R, extreme_fraction=fraction,
                                            training_seed=seed, test_seed=test_seed,
                                            **metrics))
                    _write_csv(root / 'validation.csv', records,
                               ['R', 'extreme_fraction', 'training_seed', 'test_seed',
                                'control_rmse', 'control_mae', 'zero_control_rmse', 'control_bias'])
                    print(f'Validated {name}', flush=True)
    if records:
        summary = []
        for R in cfg['R_values']:
            for fraction in cfg['extreme_fractions']:
                rows = [r for r in records if r['R'] == R and r['extreme_fraction'] == fraction]
                if rows:
                    rmse = np.array([r['control_rmse'] for r in rows])
                    summary.append(dict(R=R, extreme_fraction=fraction,
                                        mean_rmse=float(rmse.mean()),
                                        std_rmse=float(rmse.std(ddof=1)) if len(rmse)>1 else 0.,
                                        n_evaluations=len(rows)))
        _write_csv(root / 'summary.csv', summary,
                   ['R', 'extreme_fraction', 'mean_rmse', 'std_rmse', 'n_evaluations'])
    if cfg['run_filtering']:
        # This stage reuses the existing experimental filter; it is NOT a
        # validated paper-equivalent comparison until weights are audited.
        if not cfg['filter_experiment_ids']:
            raise ValueError('Set filter_experiment_ids to existing dataset IDs')
        filter_rows = []
        for R in cfg['R_values']:
            for fraction in cfg['extreme_fractions']:
                for seed in cfg['training_seeds']:
                    checkpoint = root / 'models' / _id(R, fraction, seed)
                    for experiment_id in cfg['filter_experiment_ids']:
                        # Only compare experiments whose stored R matches the model.
                        if f'R_{R}' not in experiment_id and f'R_{R:g}' not in experiment_id:
                            continue
                        results = compare_neural(str(checkpoint), experiment_id,
                                                 N=cfg['filter_N'], filter_seed=cfg['filter_seed'],
                                                 substeps=cfg['filter_substeps'])
                        for result in results:
                            filter_rows.append(dict(R=R, extreme_fraction=fraction,
                                                    training_seed=seed, experiment_id=experiment_id,
                                                    **result))
                        _write_csv(root / 'filter_exploratory.csv', filter_rows,
                                   ['R', 'extreme_fraction', 'training_seed', 'experiment_id',
                                    'method', 'rmse', 'mean_ess', 'runtime_s'])
    print(f'Pipeline complete. Results: {root}')
    return records


if __name__ == '__main__':
    run()
