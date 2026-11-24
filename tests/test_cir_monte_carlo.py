"""Dependency-light tests of conditional Monte Carlo summaries."""
import numpy as np
import pytest
from scripts.experiments.cir_monte_carlo import summarize_runs


def test_summary_sample_variance_and_common_seeds():
    rows = []
    for method, values in [('bootstrap', [1., 3., 5.]), ('lamperti', [2., 2., 2.])]:
        for seed, ll in zip((123, 124, 125), values):
            rows.append(dict(method=method, filter_seed=seed, log_likelihood=ll,
                             rmse=.1, mean_normalized_ess=.6, runtime_s=1.))
    summary = summarize_runs(rows).set_index('method')
    assert np.isclose(summary.loc['bootstrap', 'variance_log_likelihood'], 4.)
    assert np.isclose(summary.loc['lamperti', 'variance_log_likelihood'], 0.)
    assert summary.loc['bootstrap', 'n_runs'] == 3


def test_reject_unpaired_seeds():
    rows = [dict(method=m, filter_seed=s, log_likelihood=0., rmse=0.,
                 mean_normalized_ess=1., runtime_s=0.)
            for m, seeds in [('bootstrap', (1, 2)), ('lamperti', (2, 3))]
            for s in seeds]
    with pytest.raises(ValueError, match='same filter seeds'):
        summarize_runs(rows)
