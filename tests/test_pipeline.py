import pytest
from src.pipeline.runner import ExperimentRunner


def test_pipeline_smoke_run():
    runner = ExperimentRunner(config_path="configs/experiment_config.json")
    results = runner.run(
        num_questions=10,
        runs_per_model=2,
        temperatures=[0.7],
        save_csv=False
    )
    assert results["metadata"]["total_questions"] == 10
    assert results["metadata"]["total_completions"] == 10 * 4 * 2
    assert "hypotheses" in results
    assert "decision_policy" in results
