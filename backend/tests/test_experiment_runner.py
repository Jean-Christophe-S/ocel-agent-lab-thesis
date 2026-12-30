import json
from pathlib import Path

import pytest
from experiments.run_ablation import ExperimentConfig, run_experiment
from pydantic import ValidationError


def test_experiment_config_rejects_hidden_llm_repair_modes(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="Modes C/D"):
        ExperimentConfig(
            dataset_id="mock_order_to_cash",
            modes=["C"],
            output_root=tmp_path,
        )

    with pytest.raises(ValidationError, match="must be unique"):
        ExperimentConfig(
            dataset_id="mock_order_to_cash",
            modes=["A", "A"],
            output_root=tmp_path,
        )


def test_default_experiment_modes_require_no_real_llm() -> None:
    config = ExperimentConfig(
        dataset_id="mock_order_to_cash",
        output_root=Path("experiment-results"),
    )

    assert config.modes == ["A", "B", "E"]
    assert config.allow_real_llm is False


def test_experiment_runner_writes_machine_readable_metrics_without_llm(
    tmp_path: Path,
) -> None:
    config = ExperimentConfig(
        dataset_id="mock_order_to_cash",
        modes=["A"],
        repetitions=1,
        output_root=tmp_path / "experiment",
        experiment_id="quality-ablation",
        random_seed=42,
        temperature_metadata=0.0,
    )

    summary = run_experiment(config)

    assert len(summary.runs) == 1
    run = summary.runs[0]
    assert run.success is True
    assert run.llm_calls == 0
    assert run.repair_attempts == 0
    assert run.prompt_tokens == 0
    assert run.completion_tokens == 0
    assert run.reasoning_tokens == 0
    assert run.final_counts["events"] > 0
    assert run.final_counts["objects"] > 0
    assert run.final_counts["e2o"] > 0
    assert run.quality_report_metrics["structural"][
        "sqlite_import_contract_valid"
    ]
    assert run.random_seed == 42
    assert run.temperature_metadata == 0.0
    summary_path = tmp_path / "experiment" / "experiment_summary.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["runs"][0]["llm_calls"] == 0
    assert (
        tmp_path
        / "experiment"
        / "runs"
        / "quality-ablation-mock_order_to_cash-a-r01"
        / "ocel_quality_report.json"
    ).exists()


def test_optional_ground_truth_compares_counts_without_precision_claims(
    tmp_path: Path,
) -> None:
    ground_truth_path = tmp_path / "ground-truth.json"
    ground_truth_path.write_text(
        json.dumps(
            {
                "final_counts": {
                    "events": 0,
                    "objects": 0,
                    "e2o": 0,
                    "o2o": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    summary = run_experiment(
        ExperimentConfig(
            dataset_id="mock_order_to_cash",
            modes=["A"],
            output_root=tmp_path / "comparison",
            ground_truth_path=ground_truth_path,
        )
    )

    comparison = summary.runs[0].ground_truth_comparison
    assert comparison is not None
    assert comparison["compared"] is True
    assert "precision" not in comparison
    assert "recall" not in comparison
    assert "count_deltas" in comparison
