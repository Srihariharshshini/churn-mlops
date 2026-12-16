import pandas as pd

from churn.monitoring import population_stability


def test_identical_distributions_have_zero_psi():
    scores = pd.Series(["low", "low", "high"])
    assert population_stability(scores, scores) == 0


def test_shifted_distributions_have_positive_psi():
    reference = pd.Series(["low"] * 9 + ["high"])
    current = pd.Series(["low"] + ["high"] * 9)
    assert population_stability(reference, current) > 0.2
