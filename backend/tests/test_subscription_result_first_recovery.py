"""Synthetic admission/supervision checks; no datasets or live model runtime."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from experiments import subscription_result_first_recovery as recovery


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), "utf-8")


@pytest.fixture
def case(tmp_path, monkeypatch):
    primary = tmp_path / "pipeline" / "primary"
    parent = primary / "segments" / "s1" / "runs" / "p1"
    source = tmp_path / "source.sqlite"
    source.write_bytes(b"never opened by this driver")
    config = b"llm:\n  reasoning_effort: medium\nresource_policy: unchanged\n"
    primary.mkdir(parents=True)
    (primary / "config.yaml").write_bytes(config)
    state = {
        "run_id": "p1",
        "status": "failed",
        "recovery_depth": 0,
        "recovery_parent_run_id": None,
        "process_selection": {"accepted": True},
        "dataset_provenance": {"sha256": "source-hash"},
        "config": {"llm_reasoning_effort": "medium", "native_caps": 3},
        "agent_3_evidence_checkpoint": {"budget_ledger": {"consumed": 4}},
    }
    write(parent / "workflow_state.json", state)
    # Generated materializations are legitimate run-chain artifacts.
    (parent / "materialization.sqlite").write_bytes(b"generated artifact")
    write(
        primary / "manifest.json",
        {
            "request": {"run_id": "p1"},
            "model": recovery.MODEL,
            "reasoning_effort": "medium",
            "source": {"sha256": "source-hash"},
            "started_at": "2026-10-22T00:00:00+00:00",
            "config_sha256": recovery.digest(config),
            "implementation_sha256": {"backend.py": "old"},
        },
    )
    write(
        primary / "result.json",
        {
            "status": "attempt_deadline_exhausted",
            "last_segment": str(parent.parent.parent),
        },
    )
    monkeypatch.setattr(
        recovery, "implementation_hashes", lambda: {"backend.py": "new"}
    )
    monkeypatch.setattr(recovery, "lock_host_network", lambda: None)
    receipt = tmp_path / "reviewed.json"
    hashes = {"backend.py": "new"}
    hashes.update(
        {
            name: recovery.digest((recovery.ROOT / name).read_bytes())
            for name in recovery.EXTRA_IMPLEMENTATION
        }
    )
    write(
        receipt,
        {
            "approved": True,
            "tests_passed": True,
            "implementation_delta": {
                name: {
                    "primary": "old" if name == "backend.py" else None,
                    "posthoc": sha,
                }
                for name, sha in hashes.items()
            },
        },
    )
    return (
        primary,
        parent,
        primary.parent / "posthoc" / "rf1",
        tmp_path / "runs",
        receipt,
        source,
    )


def admit(case, **kwargs):
    primary, _, destination, runs, receipt, _ = case
    return recovery.declare(
        primary,
        destination,
        runs,
        reviewed_revision=receipt,
        _runtime_base=runs.parent,
        **kwargs,
    )


@pytest.mark.parametrize("change", ["missing", "hash", "tests", "extra"])
def test_exact_root_review_required(case, change):
    primary, _, destination, runs, receipt, _ = case
    data = recovery.read_json(receipt)
    if change == "hash":
        data["implementation_delta"]["backend.py"]["posthoc"] = "wrong"
    elif change == "tests":
        data["tests_passed"] = False
    elif change == "extra":
        data["implementation_delta"]["extra"] = {"primary": None, "posthoc": "new"}
    write(receipt, data)
    with pytest.raises(ValueError, match="reviewed revision"):
        recovery.declare(
            primary,
            destination,
            runs,
            reviewed_revision=None if change == "missing" else receipt,
            _runtime_base=runs.parent,
        )
    assert not destination.exists()


def test_preserves_parent_policy_config_source_failed_result(case):
    primary, parent, destination, runs, _, source = case
    before = recovery.native.snapshot(primary)
    source_before = source.read_bytes()
    declaration = admit(case)
    assert recovery.native.snapshot(primary) == before
    assert source.read_bytes() == source_before
    assert recovery.native.snapshot(runs / "p1") == recovery.native.snapshot(parent)
    assert recovery.read_json(
        runs / "p1" / "workflow_state.json"
    ) == recovery.read_json(parent / "workflow_state.json")
    assert declaration["config_sha256"] == recovery.digest(
        (primary / "config.yaml").read_bytes()
    )
    assert declaration["parent_artifacts_sha256"] == recovery.native.snapshot(parent)
    assert declaration["deadline"] is None
    assert declaration["target_at"] == "2026-10-22T00:30:00+00:00"
    assert declaration["time_goal_started_at"] == "2026-10-22T00:00:00+00:00"
    assert declaration["implementation_sha256"] == {"backend.py": "new"}
    assert declaration["child_id"] == "p1-result01"
    assert declaration["a1_resampling"] is False
    assert declaration["auto_diagnose"] is False
    assert declaration["feedback"] == "" and declaration["proposal"] is None
    assert declaration["recovery_driver_sha256"] == recovery.digest(
        Path(recovery.native.__file__).read_bytes()
    )
    assert not (runs / source.name).exists()
    with pytest.raises(ValueError, match="immutable recovery admission"):
        recovery.declare(
            primary,
            destination.with_name("rf2"),
            runs.with_name("runs2"),
            reviewed_revision=case[4],
            _runtime_base=runs.parent,
        )


@pytest.mark.parametrize(
    "mutate, message",
    [
        ({"recovery_depth": 2}, "depth"),
        ({"process_selection": None}, "accepted A1"),
        ({"dataset_provenance": {"sha256": "changed"}}, "source provenance"),
        ({"config": {"llm_reasoning_effort": "high"}}, "reasoning effort"),
    ],
)
def test_invalid_native_parent_rejected(case, mutate, message):
    parent = case[1]
    state = recovery.read_json(parent / "workflow_state.json")
    write(parent / "workflow_state.json", {**state, **mutate})
    with pytest.raises(ValueError, match=message):
        admit(case)


def test_descendant_copies_entire_native_chain_preserving_failed_child(case):
    primary, parent, _, runs, _, _ = case
    previous = primary.parent / "posthoc" / "old"
    child = parent.parent / "p1-posthoc01"
    state = recovery.read_json(parent / "workflow_state.json")
    write(
        child / "workflow_state.json",
        {
            **state,
            "run_id": child.name,
            "recovery_depth": 1,
            "recovery_parent_run_id": "p1",
        },
    )
    write(
        previous / "declaration.json",
        {
            "primary_directory": str(primary.resolve()),
            "parent_id": "p1",
            "child_id": child.name,
            "native_depth": 1,
        },
    )
    write(
        previous / "result.json", {"status": "failed", "output_directory": str(child)}
    )
    before = recovery.native.snapshot(previous)
    declaration = admit(case, previous_attempt=previous)
    assert declaration["native_depth"] == 2
    assert declaration["child_id"] == "p1-posthoc01-result01"
    assert recovery.native.snapshot(previous) == before
    assert recovery.native.snapshot(runs / "p1") == recovery.native.snapshot(parent)
    assert recovery.native.snapshot(runs / child.name) == recovery.native.snapshot(
        child
    )


@pytest.mark.parametrize("filename", ["declaration.json", "result.json"])
@pytest.mark.parametrize("change", ["mutation", "deletion", "replacement"])
def test_depth_two_worker_rechecks_predecessor_files(
    case, monkeypatch, filename, change
):
    primary, parent, destination, runs, _, _ = case
    previous = primary.parent / "posthoc" / "old"
    child = parent.parent / "p1-posthoc01"
    state = recovery.read_json(parent / "workflow_state.json")
    write(
        child / "workflow_state.json",
        {
            **state,
            "run_id": child.name,
            "recovery_depth": 1,
            "recovery_parent_run_id": "p1",
        },
    )
    write(
        previous / "declaration.json",
        {
            "primary_directory": str(primary.resolve()),
            "parent_id": "p1",
            "child_id": child.name,
            "native_depth": 1,
        },
    )
    write(
        previous / "result.json",
        {
            "status": "failed",
            "output_directory": str(child),
        },
    )
    declaration = admit(case, previous_attempt=previous)
    assert declaration["native_depth"] == 2
    originals_before = recovery.native.snapshot(primary)
    runtime_before = recovery.native.snapshot(runs)
    path = previous / filename
    if change == "mutation":
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "deletion":
        path.unlink()
    else:
        replacement = previous / "replacement.json"
        replacement.write_bytes(b'{"replaced": true}')
        replacement.replace(path)
    predecessor_before_worker = recovery.native.snapshot(previous)
    native_worker = Mock(side_effect=AssertionError("Native recovery must not start"))
    monkeypatch.setattr(recovery.native, "recover_worker", native_worker)
    result = recovery.worker(destination)
    native_worker.assert_not_called()
    assert result["status"] == "recovery_harness_exception"
    assert result["error"] == (
        f"Predecessor {Path(filename).stem} changed or disappeared after declaration"
    )
    assert recovery.native.snapshot(primary) == originals_before
    assert recovery.native.snapshot(runs) == runtime_before
    assert recovery.native.snapshot(previous) == predecessor_before_worker


def test_soft_supervisor_waits_without_timeout_and_reports_overtime(case, monkeypatch):
    manager = Mock(side_effect=AssertionError("Source dataset must not be opened"))
    runner = Mock(side_effect=AssertionError("API/model factory must not be created"))
    monkeypatch.setattr(recovery.native, "SourceOnlyEvaluationDatasetManager", manager)
    monkeypatch.setattr(recovery.native, "SubscriptionRunner", runner)
    declaration = admit(case)
    destination = case[2]
    write(
        destination / "worker_result.json",
        {"status": "failed", "failure_reason": "native refused"},
    )
    process = Mock(returncode=0)
    popen = Mock(return_value=process)
    monkeypatch.setattr(recovery.subprocess, "Popen", popen)
    result = recovery.supervise(destination, declaration)
    process.wait.assert_called_once_with()
    assert result["status"] == "failed"
    assert result["time_accounting"]["abort_at_target"] is False
    assert result["total_lineage_overtime_seconds"] > 0
    assert result["primary_result_unchanged"]
    assert result["original_run_chain_unchanged"]
    assert result["actual_token_usage"] == "unknown"
    manager.assert_not_called()
    runner.assert_not_called()


def test_worker_calls_unmodified_native_worker_and_records_refusal(case, monkeypatch):
    admit(case)
    worker = Mock(side_effect=ValueError("native policy refusal"))
    monkeypatch.setattr(recovery.native, "recover_worker", worker)
    diagnosis = Mock(side_effect=AssertionError("Diagnosis must be explicitly enabled"))
    monkeypatch.setattr(recovery, "diagnose_worker", diagnosis)
    result = recovery.worker(case[2])
    worker.assert_called_once_with(case[2])
    assert result["status"] == "recovery_harness_exception"
    assert result["error"] == "native policy refusal"
    assert result["diagnose_saved_draft"] is False
    assert result["auto_diagnose"] is False
    diagnosis.assert_not_called()
    assert (case[2] / "traceback.txt").exists()


def test_config_change_rejected_before_copy(case):
    (case[0] / "config.yaml").write_bytes(b"changed")
    with pytest.raises(ValueError, match="config bytes"):
        admit(case)
    assert not case[2].exists()


def test_production_runtime_location_and_unique_destination(case):
    primary, _, destination, runs, receipt, _ = case
    before = recovery.native.snapshot(primary)
    with pytest.raises(ValueError, match="repository outputs"):
        recovery.declare(primary, destination, runs, reviewed_revision=receipt)
    assert recovery.native.snapshot(primary) == before
    assert not destination.exists() and not runs.exists()
    destination.mkdir(parents=True)
    (destination / "marker.txt").write_bytes(b"existing immutable attempt")
    with pytest.raises(FileExistsError):
        admit(case)
    assert (destination / "marker.txt").read_bytes() == b"existing immutable attempt"
    assert recovery.native.snapshot(primary) == before
    assert not runs.exists()


@pytest.mark.parametrize(
    "status, draft", [("running", {"draft": True}), ("failed", None)]
)
def test_saved_draft_diagnosis_requires_stopped_nonempty_draft(case, status, draft):
    parent = case[1]
    state = recovery.read_json(parent / "workflow_state.json")
    state.update(
        status=status,
        agent_3_evidence_checkpoint={
            "blueprint_planning_envelope": {"partial_blueprint_proposal": draft},
        },
    )
    write(parent / "workflow_state.json", state)
    before = recovery.native.snapshot(case[0])
    with pytest.raises(ValueError, match="stopped saved planning draft"):
        admit(case, diagnose_saved_draft=True)
    assert recovery.native.snapshot(case[0]) == before
    assert not case[2].exists()


@pytest.mark.parametrize("native_refuses", [False, True])
def test_saved_draft_diagnosis_uses_native_guard_and_injected_mailbox(
    case, monkeypatch, native_refuses
):
    primary, parent, destination, runs, _, _ = case
    manifest = recovery.read_json(primary / "manifest.json")
    manifest.update(
        dataset="synthetic", datasets_root="unused", external_datasets_root="unused"
    )
    write(primary / "manifest.json", manifest)
    saved = recovery.read_json(parent / "workflow_state.json")
    saved.update(status="waiting_for_review")
    saved["agent_3_evidence_checkpoint"]["blueprint_planning_envelope"] = {
        "partial_blueprint_proposal": {"draft": "native backend validates this"},
    }
    write(parent / "workflow_state.json", saved)
    declaration = admit(case, diagnose_saved_draft=True)
    assert declaration["diagnose_saved_draft"] is True
    assert declaration["auto_diagnose"] is True
    assert declaration["a1_resampling"] is False
    assert declaration["feedback"] == "" and declaration["proposal"] is None
    originals_before = recovery.native.snapshot(primary)
    runtime_before = recovery.native.snapshot(runs)
    provider = SimpleNamespace(calls=2)
    # The real SubscriptionRunner's review-provider override returns this injected
    # mailbox; no provider factory or API transport is constructed.
    assert (
        recovery.native.SubscriptionRunner._create_agent_3_llm_provider(
            SimpleNamespace(_injected_llm_provider=provider), object()
        )
        is provider
    )
    mailbox = Mock(return_value=provider)
    monkeypatch.setattr(recovery.native, "AuditedSubscriptionMailbox", mailbox)
    manager = Mock()
    manager.source_provenance.return_value.sha256 = "source-hash"
    manager_factory = Mock(return_value=manager)
    monkeypatch.setattr(
        recovery.native, "SourceOnlyEvaluationDatasetManager", manager_factory
    )
    runner = Mock()
    runner.recover_run.return_value = SimpleNamespace(
        status="waiting_for_review",
        current_step="blueprint",
        failure_reason="still blocked",
        run_id=declaration["child_id"],
        ocel_quality_report=None,
    )
    if native_refuses:
        runner.recover_run.side_effect = ValueError("native evidence guard refused")
    runner_factory = Mock(return_value=runner)
    monkeypatch.setattr(recovery.native, "SubscriptionRunner", runner_factory)
    default_worker = Mock(side_effect=AssertionError("Default worker must not be used"))
    monkeypatch.setattr(recovery.native, "recover_worker", default_worker)
    result = recovery.worker(destination)
    default_worker.assert_not_called()
    request = runner.recover_run.call_args.args[1]
    assert runner.recover_run.call_args.args[0] == declaration["parent_id"]
    assert request.run_id == declaration["child_id"]
    assert request.auto_diagnose is True and request.acknowledge_new_attempt is True
    assert request.feedback == "" and request.proposal_id is None
    assert runner_factory.call_args.kwargs["llm_provider"] is provider
    mailbox.assert_called_once_with(destination / "calls", None)
    with pytest.raises(RuntimeError, match="forbids A1"):
        runner.candidate_process_agent.run()
    assert result["diagnose_saved_draft"] is True and result["auto_diagnose"] is True
    if native_refuses:
        assert result["status"] == "recovery_harness_exception"
        assert result["error"] == "native evidence guard refused"
    else:
        assert result["status"] == "waiting_for_review"
        assert result["proposal_generation"] == "native_review_agent"
        assert result["source_unchanged"] is True
    assert recovery.native.snapshot(primary) == originals_before
    assert recovery.native.snapshot(runs) == runtime_before
