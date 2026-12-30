import csv
import json
from pathlib import Path

import pytest
from experiments.run_evidence_evaluation import (
    EvidenceEvaluationConfig,
    run_evidence_evaluation,
)
from pydantic import ValidationError


def test_evidence_evaluation_defaults_are_provider_free(tmp_path: Path) -> None:
    config = EvidenceEvaluationConfig(
        dataset_id="mock_order_to_cash",
        output_root=tmp_path,
    )

    assert config.conditions == ["static", "enhanced", "adaptive"]
    assert config.execution_mode == "provider_free"
    assert config.allow_real_llm is False
    assert config.repair_conditions == ["off"]


def test_evidence_evaluation_rejects_hidden_provider_and_invalid_imports(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="allow_real_llm=true"):
        EvidenceEvaluationConfig(
            dataset_id="mock_order_to_cash",
            output_root=tmp_path,
            execution_mode="configured_llm",
        )
    with pytest.raises(ValidationError, match="requires codex_run_directories"):
        EvidenceEvaluationConfig(
            dataset_id="mock_order_to_cash",
            output_root=tmp_path,
            conditions=["codex"],
        )
    with pytest.raises(ValidationError, match="only for pilot_order_to_cash"):
        EvidenceEvaluationConfig(
            dataset_id="mock_order_to_cash",
            output_root=tmp_path,
            offline_pilot_scoring=True,
        )


def test_runner_compares_evidence_modes_without_provider_calls(
    tmp_path: Path,
) -> None:
    output = tmp_path / "evaluation"
    report = run_evidence_evaluation(
        EvidenceEvaluationConfig(
            dataset_id="mock_order_to_cash",
            conditions=["static", "enhanced", "adaptive"],
            output_root=output,
            experiment_id="provider-free",
        )
    )

    assert len(report.runs) == 3
    assert all(item.total_provider_calls == 0 for item in report.runs)
    assert all(item.total_tokens == 0 for item in report.runs)
    assert all(item.success or item.failure_stage for item in report.runs)
    static = next(item for item in report.runs if item.condition == "static")
    enhanced = next(item for item in report.runs if item.condition == "enhanced")
    adaptive = next(item for item in report.runs if item.condition == "adaptive")
    assert static.evidence.queries == 0
    assert enhanced.evidence.queries > 0
    assert adaptive.evidence.queries > 0
    assert report.aggregation_rule.startswith("All-run results are primary")
    assert all(item.all_runs_primary.run_count == 1 for item in report.conditions)
    assert all(
        "resolved_decisions_per_query" in item.all_runs_primary.efficiency_micro
        for item in report.conditions
    )
    assert (output / "experiment_config.json").is_file()
    assert (output / "adaptive_evidence_detail.json").is_file()
    assert (output / "adaptive_evidence_summary.csv").is_file()
    payload = json.loads(
        (output / "adaptive_evidence_detail.json").read_text(encoding="utf-8")
    )
    assert payload["protocol_version"] == "adaptive-evidence-evaluation@1.0-rc1"
    with (output / "adaptive_evidence_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["population"] for row in rows} == {
        "all_runs_primary",
        "successful_runs_supplementary",
    }


def test_repair_effect_is_disaggregated_from_evidence_condition(
    tmp_path: Path,
) -> None:
    report = run_evidence_evaluation(
        EvidenceEvaluationConfig(
            dataset_id="mock_order_to_cash",
            conditions=["static"],
            repair_conditions=["off", "deterministic"],
            output_root=tmp_path / "repair",
        )
    )

    assert {(item.condition, item.repair_condition) for item in report.conditions} == {
        ("static", "off"),
        ("static", "deterministic"),
    }
    assert all("repair_outcomes" in item.model_dump() for item in report.conditions)


def test_missing_external_codex_artifact_is_an_explicit_failed_result(
    tmp_path: Path,
) -> None:
    imported = tmp_path / "empty-codex-run"
    imported.mkdir()
    report = run_evidence_evaluation(
        EvidenceEvaluationConfig(
            dataset_id="mock_order_to_cash",
            conditions=["codex"],
            codex_run_directories=[imported],
            output_root=tmp_path / "import",
        )
    )

    run = report.runs[0]
    assert run.success is False
    assert run.status == "missing_artifact"
    assert run.failure_stage == "artifact_loading"
    assert report.conditions[0].all_runs_primary.success_rate == 0.0
    assert report.conditions[0].successful_runs_supplementary is None


def test_runtime_request_has_no_reference_or_ground_truth_contract() -> None:
    fields = EvidenceEvaluationConfig.model_fields

    assert "reference_path" not in fields
    assert "ground_truth_path" not in fields
    assert "offline_pilot_scoring" in fields

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EvidenceEvaluationConfig.model_validate(
            {
                "dataset_id": "mock_order_to_cash",
                "output_root": "results",
                "ground_truth_path": "forbidden.json",
            }
        )


def test_versioned_matrix_and_pending_forgeflow_baseline_are_parseable() -> None:
    repository = Path(__file__).resolve().parents[2]
    matrix = json.loads(
        (repository / "experiments/protocols/adaptive_evidence_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    config = EvidenceEvaluationConfig.model_validate(matrix)
    baseline = json.loads(
        (repository / "experiments/protocols/forgeflow_static_baseline.json").read_text(
            encoding="utf-8"
        )
    )

    assert config.allow_real_llm is False
    assert config.execution_mode == "provider_free"
    assert baseline["status"] == "pending_manual_execution"
    assert baseline["real_provider_execution_performed_by_this_change"] is False
    assert baseline["source_digest"].startswith("sha256:")
