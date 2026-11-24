"""Tests for hierarchical aggregation, independent of TensorFlow/particles."""
import pytest
import numpy as np
from scripts.experiments.cir_multi_trajectory import summarize_datasets


def test_conditional_variances_are_averaged_not_pooled():
    rows = []
    for dataset, variance in [('a', 1.), ('b', 9.)]:
        for method in ('bootstrap', 'lamperti', 'lognormal'):
            rows.append(dict(experiment_id=dataset, method=method,
                             noise_variance=.01, n_runs=30,
                             variance_log_likelihood=variance,
                             mean_rmse=.1, mean_normalized_ess=.5,
                             mean_runtime_s=2.))
    result = summarize_datasets(rows).set_index('method')
    assert np.isclose(result.loc['bootstrap', 'mean_conditional_variance_log_likelihood'], 5.)
    assert result.loc['bootstrap', 'n_datasets'] == 2
    assert result.loc['bootstrap', 'n_filter_seeds_per_dataset'] == 30


def test_reject_mixed_R():
    rows = [dict(experiment_id=x, method='bootstrap', noise_variance=r,
                 n_runs=30, variance_log_likelihood=1., mean_rmse=.1,
                 mean_normalized_ess=.5, mean_runtime_s=1.)
            for x, r in [('a', .01), ('b', .1)]]
    with pytest.raises(ValueError, match='separate experiment'):
        summarize_datasets(rows)
