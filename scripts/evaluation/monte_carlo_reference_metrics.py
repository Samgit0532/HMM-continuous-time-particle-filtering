"""Metrics comparing particle filtering means with an independent grid reference."""
import numpy as np


def compare_filter_means(estimated, reference, truth=None):
    estimated = np.asarray(estimated, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if estimated.ndim != 1 or reference.ndim != 1 or estimated.shape != reference.shape:
        raise ValueError('Estimated and reference means must be aligned 1D arrays')
    if not np.isfinite(estimated).all() or not np.isfinite(reference).all():
        raise ValueError('Means must be finite')
    delta = estimated - reference
    result = {'mc_rmse': float(np.sqrt(np.mean(delta**2))),
              'mc_bias_over_time': float(np.mean(delta)),
              'mc_max_abs_error': float(np.max(np.abs(delta)))}
    if truth is not None:
        truth = np.asarray(truth, dtype=float)
        if truth.shape != reference.shape or not np.isfinite(truth).all():
            raise ValueError('Truth must be aligned and finite')
        result['state_rmse'] = float(np.sqrt(np.mean((estimated-truth)**2)))
    return result
