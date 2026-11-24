import pandas as pd
import pytest
from scripts.experiments.run_cir_mc_multidataset import aggregate


def test_aggregate_keeps_datasets_independent():
    rows = []
    for data, error in [('a', 1.0), ('b', 3.0)]:
        for seed in (100, 101):
            rows.append(dict(experiment_id=data, N=50, method='bootstrap',
                             filter_seed=seed, mc_rmse=error, state_rmse=2.0,
                             normalized_ess=0.5, runtime_s=0.1))
    per, across = aggregate(pd.DataFrame(rows))
    assert len(per) == 2
    assert across.iloc[0].n_datasets == 2
    assert across.iloc[0].mean_mc_rmse == pytest.approx(2.0)
    assert across.iloc[0].sd_dataset_mean_mc_rmse == pytest.approx(2**0.5)


def test_duplicate_runs_rejected():
    row = dict(experiment_id='a', N=50, method='bootstrap', filter_seed=100,
               mc_rmse=1.0, state_rmse=1.0, normalized_ess=0.5, runtime_s=0.1)
    with pytest.raises(ValueError, match='Duplicate'):
        aggregate(pd.DataFrame([row, row]))
