import pytest
import math
from src.metrics.disagreement import DisagreementMetrics


def test_calculate_entropy_unanimous():
    counts = {"A": 10, "B": 0, "C": 0, "D": 0}
    entropy = DisagreementMetrics.calculate_entropy(counts, 10)
    assert entropy == 0.0


def test_calculate_entropy_uniform():
    # 4 options equal frequency -> log2(4) = 2.0
    counts = {"A": 5, "B": 5, "C": 5, "D": 5}
    entropy = DisagreementMetrics.calculate_entropy(counts, 20)
    assert math.isclose(entropy, 2.0, abs_tol=1e-3)


def test_vote_disagreement():
    counts = {"A": 15, "B": 3, "C": 2}
    maj, consensus, disag = DisagreementMetrics.calculate_vote_disagreement(counts, 20)
    assert maj == "A"
    assert consensus == 0.75
    assert disag == 0.25


def test_pairwise_model_disagreement():
    modal_votes = {
        "m1": "A",
        "m2": "A",
        "m3": "B",
        "m4": "B"
    }
    # Pairs: (m1,m2)=agree, (m1,m3)=disagree, (m1,m4)=disagree, (m2,m3)=disagree, (m2,m4)=disagree, (m3,m4)=agree
    # 4 disagreements out of 6 pairs = 4/6 = 0.6667
    pwd = DisagreementMetrics.calculate_pairwise_disagreement(modal_votes)
    assert math.isclose(pwd, 4/6, abs_tol=1e-3)


def test_cross_run_instability():
    model_runs = {
        "m1": ["A", "A", "A", "A", "A"],  # 0 instability
        "m2": ["B", "B", "B", "C", "C"],  # 1 - 3/5 = 0.4 instability
    }
    instab = DisagreementMetrics.calculate_cross_run_instability(model_runs)
    assert math.isclose(instab, 0.20, abs_tol=1e-3)
