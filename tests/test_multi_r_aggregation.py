import numpy as np
import pandas as pd
from scripts.experiments.run_multi_r_filtering import aggregate


def test_separate_training_seeds_and_bootstrap_once():
    rows = []
    for train, method in [(np.nan, 'bootstrap'), (42, 'lamperti'), (43, 'lamperti')]:
        for seed, value in [(1000, 1.0), (1001, 3.0)]:
            rows.append(dict(noise_variance=0.01, experiment_id='d1',
                method=method, training_seed=train, filter_seed=seed,
                rmse=0.1, mean_normalized_ess=0.6,
                log_likelihood=value, runtime_s=1.0))
    per, across = aggregate(pd.DataFrame(rows))
    assert len(per) == 3
    assert len(across) == 2
    assert per.loc[per.method == 'bootstrap', 'n_runs'].item() == 2
    assert all(per.variance_log_likelihood == 2.0)
    assert across.loc[across.method == 'lamperti', 'n_combinations'].item() == 2
