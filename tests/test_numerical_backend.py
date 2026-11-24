from scripts.experiments.cir_monte_carlo import MonteCarloConfig
from scripts.experiments.cir_multi_trajectory import MultiTrajectoryConfig


def test_backend_defaults_preserve_original():
    assert MonteCarloConfig().numerical_backend == "original"
    assert MultiTrajectoryConfig(experiment_ids=("a", "b")).numerical_backend == "original"


def test_backend_can_be_selected():
    assert MonteCarloConfig(numerical_backend="fast").numerical_backend == "fast"
    assert MultiTrajectoryConfig(experiment_ids=("a", "b"), numerical_backend="fast").numerical_backend == "fast"
