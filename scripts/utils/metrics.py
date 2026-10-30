
"""Evaluation metrics for filtering experiments."""

import numpy as np


def rmse(estimate, reference):
    """Root mean squared error."""

    estimate = np.asarray(estimate)
    reference = np.asarray(reference)

    if estimate.shape != reference.shape:
        raise ValueError("Arrays must have the same shape.")

    return float(
        np.sqrt(np.mean((estimate - reference)**2))
    )
