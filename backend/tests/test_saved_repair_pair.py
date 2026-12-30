import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from experiments import replay_saved_repair_pair as pair_module
from experiments.replay_saved_repair_pair import replay_pair

from app.datasets.manager import DatasetManager
from app.domain.models import RepairAttempt, RepairTarget, WorkflowRunState
from app.validation import stable_artifact_signature
from app.workflow.repair_pair_context import persist_repair_pair_context
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


@pytest.fixture
def saved_pair(tmp_path):
    workspace = Path(__file__).resolve().parents[2]
    manager = DatasetManager(datasets_root=workspace / "datasets")
    runner = WorkflowRunner(dataset_manager=manager, output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="mock_order_to_cash",
            manual_process_selection=False,
            enable_repair=False,
            agent_1_mode="mock",
            agent_3_mode="deterministic",
        )
    )
    assert state.status == "completed", state.failure_reason
    run_dir = tmp_path / "runs" / state.run_id
    attempt_dir = run_dir / "repair" / "agent3_blueprint" / "attempt_01"
    attempt_dir.mkdir(parents=True)
    after = state.extraction_blueprint.model_copy(deep=True)
    before = after.model_copy(deep=True)
    before.event_mappings[0].source_table = "nonexistent_source"
    before.to_json_file(attempt_dir / "input_artifact.json")
    after.to_json_file(attempt_dir / "output_artifact.json")
    RepairAttempt(
        repair_iteration=1,
        issue_ids=["missing-source"],
        repair_target=RepairTarget.AGENT3_BLUEPRINT,
        input_artifact_type="extraction_blueprint",
        output_artifact_type="extraction_blueprint",
        input_artifact_signature=stable_artifact_signature(before),
        output_artifact_signature=stable_artifact_signature(after),
        changes_made=["Restore source mapping"],
        success=True,
        patch_applied=True,
    ).to_json_file(attempt_dir / "attempt_metadata.json")
    return workspace, run_dir, attempt_dir


def test_saved_pair_keeps_invalid_control_blocked_and_exports_saved_patch(
    saved_pair, tmp_path
):
    workspace, run_dir, attempt_dir = saved_pair
    original = (attempt_dir / "input_artifact.json").read_bytes()
    report = replay_pair(run_dir, attempt_dir, tmp_path / "comparison", workspace)
    assert report["llm_calls"] == 0
    assert report["accepted_patch"] is True
    control = report["branches"]["no_repair"]
    assert control["status"] == "blocked"
    assert control["stage"] == "blueprint"
    assert not (
        tmp_path / "comparison" / "no_repair" / "sql_generation_result.json"
    ).exists()
    assert not (tmp_path / "comparison" / "no_repair" / "ocel2.sqlite").exists()
    assert report["branches"]["saved_patch"]["valid_export"] is True
    assert report["raw_materialized_row_difference"]["comparable"] is False
    assert (attempt_dir / "input_artifact.json").read_bytes() == original
    assert report["input_files"]
    with pytest.raises(FileExistsError):
        replay_pair(run_dir, attempt_dir, tmp_path / "comparison", workspace)


def test_saved_pair_rejects_source_drift_before_any_replay(saved_pair, tmp_path):
    workspace, run_dir, attempt_dir = saved_pair
    path = run_dir / "workflow_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["dataset_provenance"]["sha256"] = "sha256:" + "0" * 64
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="source differs"):
        replay_pair(run_dir, attempt_dir, tmp_path / "comparison", workspace)
    assert not (tmp_path / "comparison").exists()


def test_saved_pair_rejects_tampered_artifact(saved_pair, tmp_path):
    workspace, run_dir, attempt_dir = saved_pair
    path = attempt_dir / "input_artifact.json"
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["event_mappings"][0]["source_table"] = "another_source"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError, match="signature"):
        replay_pair(run_dir, attempt_dir, tmp_path / "comparison", workspace)
    assert not (tmp_path / "comparison").exists()


def test_repair_context_is_minimal_and_never_overwritten(saved_pair):
    _, run_dir, attempt_dir = saved_pair
    state = WorkflowRunState.from_json_file(run_dir / "workflow_state.json")
    path = persist_repair_pair_context(state, attempt_dir)
    original = path.read_bytes()
    content = json.loads(original)
    assert "schema_context" in content and "process_selection" in content
    assert "sql_execution_results" not in content
    assert "agent_traces" not in content
    state.config["after_patch"] = True
    persist_repair_pair_context(state, attempt_dir)
    assert path.read_bytes() == original


def test_replay_uses_boundary_context_instead_of_final_run_context(
    saved_pair, tmp_path
):
    workspace, run_dir, attempt_dir = saved_pair
    state_path = run_dir / "workflow_state.json"
    state = WorkflowRunState.from_json_file(state_path)
    persist_repair_pair_context(state, attempt_dir)
    signature = stable_artifact_signature(state.schema_context)
    state.schema_context.metadata["late_acquired_evidence"] = "must_not_enter_pair"
    state.config["after_patch"] = True
    state.to_json_file(state_path)
    report = replay_pair(run_dir, attempt_dir, tmp_path / "comparison", workspace)
    assert report["context_kind"] == "immutable_pre_patch"
    assert report["schema_signature"] == signature
    assert "after_patch" not in report["config"]


def test_only_boundary_registered_probe_outcomes_are_copied(tmp_path, monkeypatch):
    def artifact(**values):
        result = SimpleNamespace(**values)
        result.to_json_file = lambda path: path.write_text("{}", encoding="utf-8")
        return result

    def outcome(identifier):
        return artifact(
            summary=artifact(evidence_id=identifier, raw_result_digest="digest"),
            execution=artifact(request_signature="signature"),
            raw_result=None,
        )

    state = SimpleNamespace(
        schema_context=SimpleNamespace(
            model_copy=lambda **kwargs: SimpleNamespace(
                metadata={
                    "trusted_probe_registry": {
                        "before": {
                            "request_signature": "signature",
                            "result_digest": "digest",
                        }
                    }
                }
            ),
        ),
        run_id="run-1",
        dataset_id="test",
        dataset_provenance=SimpleNamespace(sha256="source"),
    )
    request = artifact(run_id="run-1")
    monkeypatch.setattr(
        pair_module,
        "completed_probe_outcomes",
        lambda *args, **kwargs: [
            (request, outcome("before")),
            (request, outcome("after")),
        ],
    )
    root, identifiers = pair_module._freeze_boundary_outcomes(state, tmp_path, tmp_path)
    assert identifiers == ["before"]
    assert (root / "evidence" / "probes" / "before" / "request.json").is_file()
    assert not (root / "evidence" / "probes" / "after").exists()


def test_cli_loads_environment_before_replay_preserving_paths(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        pair_module, "load_environment", lambda: calls.append("environment")
    )

    def replay(run_dir, attempt_dir, output, workspace):
        assert calls == ["environment"]
        calls.append((run_dir, attempt_dir, output, workspace))
        return {
            "branches": {
                "no_repair": {"status": "blocked"},
                "saved_patch": {"status": "completed"},
            }
        }

    monkeypatch.setattr(pair_module, "replay_pair", replay)
    monkeypatch.setattr(
        pair_module.sys,
        "argv",
        [
            "replay_saved_repair_pair",
            "--run-dir",
            "saved run",
            "--attempt-dir",
            "saved run/repair/agent3_blueprint/attempt_01",
            "--output",
            "new replay",
            "--workspace",
            "chosen workspace",
        ],
    )
    pair_module.main()
    assert calls[1] == (
        Path("saved run"),
        Path("saved run/repair/agent3_blueprint/attempt_01"),
        Path("new replay"),
        Path("chosen workspace"),
    )
    assert json.loads(capsys.readouterr().out) == {
        "no_repair": "blocked",
        "saved_patch": "completed",
    }


@pytest.mark.parametrize("parent_state", ["available", "missing", "different_source"])
def test_recovery_pair_resolves_exact_verified_parent_probe(
    tmp_path, monkeypatch, parent_state
):
    source_hash = "sha256:" + "1" * 64
    runs = tmp_path / "runs"
    child, parent = runs / "child", runs / "parent"
    child.mkdir(parents=True)
    parent.mkdir()
    metadata = {
        "run_id": "child",
        "dataset_id": "test",
        "dataset_provenance": {"sha256": source_hash},
        "recovery_parent_run_id": "parent",
    }
    (child / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if parent_state != "missing":
        metadata = {
            "run_id": "parent",
            "dataset_id": "test",
            "dataset_provenance": {
                "sha256": source_hash
                if parent_state == "available"
                else "sha256:" + "2" * 64
            },
        }
        (parent / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    def artifact(**values):
        result = SimpleNamespace(**values)
        result.to_json_file = lambda path: path.write_text(
            json.dumps(values), encoding="utf-8"
        )
        return result

    def outcomes(directory, **kwargs):
        assert kwargs["include_linked_parents"] is False
        return [
            (
                artifact(run_id=directory.name),
                SimpleNamespace(
                    summary=artifact(evidence_id="same-id", raw_result_digest="digest"),
                    execution=artifact(request_signature="signature"),
                    raw_result=None,
                ),
            )
        ]

    state = SimpleNamespace(
        schema_context=SimpleNamespace(
            model_copy=lambda **kwargs: SimpleNamespace(
                metadata={
                    "trusted_probe_registry": {
                        "same-id": {
                            "run_id": "parent",
                            "request_signature": "signature",
                            "result_digest": "digest",
                        }
                    }
                }
            )
        ),
        run_id="child",
        dataset_id="test",
        dataset_provenance=SimpleNamespace(sha256=source_hash),
    )
    monkeypatch.setattr(pair_module, "completed_probe_outcomes", outcomes)
    if parent_state != "available":
        with pytest.raises(ValueError, match="missing or changed"):
            pair_module._freeze_boundary_outcomes(state, child, tmp_path / "replay")
        return
    root, identifiers = pair_module._freeze_boundary_outcomes(
        state, child, tmp_path / "replay"
    )
    assert identifiers == ["same-id"]
    path = root.parent / "parent" / "evidence" / "probes" / "same-id" / "request.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"run_id": "parent"}
    assert not (root / "evidence" / "probes" / "same-id").exists()
