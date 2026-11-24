from scripts.experiments.cir_monte_carlo import MonteCarloConfig
from scripts.experiments.cir_multi_trajectory import MultiTrajectoryConfig

def test_numerical_off_by_default():
    assert MonteCarloConfig().numerical_methods == ()
    assert MultiTrajectoryConfig(experiment_ids=('a', 'b')).numerical_methods == ()

def test_numerical_options_are_configurable():
    c = MonteCarloConfig(numerical_methods=('lamperti',), numerical_rtol=1e-6)
    assert c.numerical_methods == ('lamperti',)
    assert c.numerical_rtol == 1e-6
