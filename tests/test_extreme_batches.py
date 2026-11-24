import numpy as np
from scripts.training.cir_training_data import structured_batch


def test_extreme_batch_shapes_and_reproducibility():
    args = dict(n_observations=10, paths_per_observation=10,
                extreme_fraction=0.2, extreme_sigma=3.0)
    a = structured_batch(np.random.default_rng(42), **args)
    b = structured_batch(np.random.default_rng(42), **args)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    x0, obs, dw = a
    assert x0.shape == (100,)
    assert obs.shape == (100,)
    assert dw.shape == (20, 100)
    assert np.all(x0 > 0)
    assert len(np.unique(obs)) == 10


def test_default_distribution_is_unchanged():
    a = structured_batch(np.random.default_rng(123))
    b = structured_batch(np.random.default_rng(123), extreme_fraction=0.0)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
