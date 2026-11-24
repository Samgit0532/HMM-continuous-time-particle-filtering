"""Train and validate independent CDT checkpoints for each R and seed.

Run: python -m scripts.experiments.run_multi_r_training
Uses the existing cdt_pipeline implementation; no filter runs are launched.
"""
from copy import deepcopy
from scripts.experiments.cdt_pipeline import CONFIG, run


def build_config():
    cfg = deepcopy(CONFIG)
    cfg.update({
        'R_values': [1.0, 0.25, 0.0625, 0.015625, 0.01],
        'extreme_fractions': [0.3],
        'training_seeds': [42, 43, 44],
        'test_seeds': [2027, 2028, 2029],
        'steps': 2000,
        'batch_size': 1000,
        'n_observations': 10,
        'output_dir': 'results/cdt_multi_r_2000',
        'reuse_checkpoints': True,
        'run_training': True,
        'run_validation': True,
        'run_filtering': False,
    })
    return cfg


def main():
    run(build_config())


if __name__ == '__main__':
    main()
