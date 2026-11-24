import numpy as np
from scripts.training.cir_training_data import structured_batch


def test_structured_batch_reproducible_and_positive():
    a = structured_batch(np.random.default_rng(42), 3, 4)
    b = structured_batch(np.random.default_rng(42), 3, 4)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    x0, obs, dw = a
    assert x0.shape == (12,) and obs.shape == (12,) and dw.shape == (20, 12)
    assert np.all(x0 > 0)
    assert np.all(obs.reshape(3, 4) == obs.reshape(3, 4)[:, :1])
