import pytest
from src.evaluation.decision_policy import DecisionPolicyEngine, DecisionAction


def test_decision_policy_classification():
    engine = DecisionPolicyEngine(tau_low=0.20, tau_high=0.50)
    assert engine.classify_question(0.10) == DecisionAction.ACCEPT
    assert engine.classify_question(0.20) == DecisionAction.ACCEPT
    assert engine.classify_question(0.35) == DecisionAction.RETRY
    assert engine.classify_question(0.50) == DecisionAction.RETRY
    assert engine.classify_question(0.65) == DecisionAction.ESCALATE


def test_decision_policy_evaluation():
    engine = DecisionPolicyEngine(tau_low=0.20, tau_high=0.50)
    scores = [0.10, 0.15, 0.30, 0.70]
    corrects = [True, True, False, False]
    res = engine.evaluate_policy(scores, corrects)

    assert res["counts"]["accept"] == 2
    assert res["counts"]["retry"] == 1
    assert res["counts"]["escalate"] == 1
    assert res["raw_accuracies"]["accept"] == 1.0
    assert res["cost_savings_vs_full_verification"] > 0.0
