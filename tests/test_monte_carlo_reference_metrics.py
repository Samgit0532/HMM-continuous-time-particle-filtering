import numpy as np
import pytest
from scripts.evaluation.monte_carlo_reference_metrics import compare_filter_means


def test_reference_rmse_and_state_rmse_are_different():
    result = compare_filter_means([1, 2, 4], [1, 2, 3], [1, 1, 1])
    assert result['mc_rmse'] == pytest.approx(np.sqrt(1/3))
    assert result['state_rmse'] == pytest.approx(np.sqrt(10/3))
    assert result['mc_bias_over_time'] == pytest.approx(1/3)


def test_alignment_required():
    with pytest.raises(ValueError):
        compare_filter_means([1, 2], [1])
