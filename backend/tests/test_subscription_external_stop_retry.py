"""Offline proof and immutable-transport checks for external harness stops."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from experiments import subscription_external_stop_retry as retry

HELPER = Path(retry.__file__)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), "utf-8")


@pytest.fixture
def case(tmp_path, monkeypatch):
    primary = tmp_path / "campaign/pipeline/primary"
    original = primary / "segments/s1/runs/p1"
    runtime = tmp_path / "outputs/rf/runs"
    parent = runtime / "p1"
    state = {
        "run_id": "p1",
        "status": "running",
        "recovery_depth": 0,
        "process_selection": {"accepted": True},
        "dataset_provenance": {"sha256": "source"},
    }
    write(original / "workflow_state.json", state)
    write(parent / "workflow_state.json", state)
    (primary / "config.yaml").write_bytes(b"unchanged config")
    manifest = {
        "request": {"run_id": "p1"},
        "source": {"sha256": "source"},
        "config_sha256": retry.digest(b"unchanged config"),
    }
    write(primary / "manifest.json", manifest)
    write(primary / "result.json", {"status": "attempt_deadline_exhausted"})
    approval = tmp_path / "implementation_review.json"
    write(approval, {"synthetic": True})
    declaration = {
        "primary_directory": str(primary.resolve()),
        "parent_directory": str(parent.resolve()),
        "parent_id": "p1",
        "child_id": "p1-result01",
        "native_depth": 1,
        "primary_result": retry.read(primary / "result.json"),
        "primary_result_sha256": retry.digest((primary / "result.json").read_bytes()),
        "primary_manifest_sha256": retry.digest(
            (primary / "manifest.json").read_bytes()
        ),
        "config_sha256": manifest["config_sha256"],
        "source": manifest["source"],
        "implementation_sha256": {"impl": "current"},
        "reviewed_implementation_sha256": {"impl": "current"},
        "recovery_driver_sha256": retry.digest(
            Path(retry.native.__file__).read_bytes()
        ),
        "supervisor_sha256": retry.digest(
            Path(retry.result_first.__file__).read_bytes()
        ),
        "reviewed_revision_receipt": str(approval),
        "reviewed_revision_receipt_sha256": retry.digest(approval.read_bytes()),
        "parent_artifacts_sha256": retry.native.snapshot(parent),
        "original_run_chain": {str(original): retry.native.snapshot(original)},
        "deadline": None,
        "auto_diagnose": False,
        "diagnose_saved_draft": False,
        "feedback": "",
        "proposal": None,
        "a1_resampling": False,
        "time_goal_started_at": "2026-10-22T00:00:00+00:00",
    }
    admission = primary.parent / "posthoc/ff2_result01"
    write(admission / "declaration.json", declaration)
    error = {
        "status": "recovery_harness_exception",
        "error_type": "WorkflowConfigurationError",
        "error": "Recovery requires a stopped run.",
    }
    write(admission / "result.json", error)
    write(admission / "worker_result.json", error)
    receipt = tmp_path / "root_stop_review.json"
    write(
        receipt,
        {
            "approved": True,
            "tests_passed": True,
            "host_terminated": True,
            "action": retry.ACTION,
            "mode": "transport_retry",
            "host_pid": 12345,
            "observed_at": "2026-10-22T00:31:00+00:00",
            "primary_directory": str(primary.resolve()),
            "primary_result_sha256": declaration["primary_result_sha256"],
            "admission_directory": str(admission.resolve()),
            "admission_declaration_sha256": retry.digest(
                (admission / "declaration.json").read_bytes()
            ),
            "prechild_result_sha256": retry.digest(
                (admission / "result.json").read_bytes()
            ),
            "helper_sha256": retry.digest(HELPER.read_bytes()),
            "tests_sha256": retry.digest(Path(__file__).read_bytes()),
        },
    )
    monkeypatch.setattr(retry, "ROOT", tmp_path)
    monkeypatch.setattr(retry, "implementation_hashes", lambda: {"impl": "current"})
    monkeypatch.setattr(
        retry.result_first, "reviewed_hashes", lambda *args: ({"impl": "current"}, {})
    )
    monkeypatch.setattr(retry, "pid_alive", lambda pid: False)
    monkeypatch.setattr(retry, "lock_host_network", lambda: None)
    return primary, admission, receipt, runtime, tmp_path / "transport"


@pytest.mark.parametrize(
    "mutation",
    [
        "live",
        "non-timeout",
        "calls",
        "child",
        "implementation",
        "parent",
        "root-hash",
        "wrong-prechild",
    ],
)
def test_invalid_stop_proof_refused_without_writes(case, monkeypatch, mutation):
    primary, admission, receipt, runtime, _ = case
    if mutation == "live":
        monkeypatch.setattr(retry, "pid_alive", lambda pid: True)
    elif mutation == "non-timeout":
        write(primary / "result.json", {"status": "running"})
    elif mutation == "calls":
        write(admission / "calls/call_01/request.json", {"existing": True})
    elif mutation == "child":
        (runtime / "p1-result01").mkdir()
    elif mutation == "implementation":
        monkeypatch.setattr(retry, "implementation_hashes", lambda: {"impl": "changed"})
    elif mutation == "parent":
        write(runtime / "p1/workflow_state.json", {"status": "failed"})
    elif mutation == "root-hash":
        reviewed = retry.read(receipt)
        reviewed["helper_sha256"] = "different"
        write(receipt, reviewed)
    else:
        write(
            admission / "worker_result.json",
            {"status": "recovery_harness_exception", "error": "different"},
        )
    originals_before, runtime_before = (
        retry.native.snapshot(primary.parent),
        retry.native.snapshot(runtime),
    )
    with pytest.raises(ValueError):
        retry.record_external_stop(admission, receipt)
    assert retry.native.snapshot(primary.parent) == originals_before
    assert retry.native.snapshot(runtime) == runtime_before


def test_truthful_job_receipt_recognized_without_parent_mutation(case):
    from app.workflow.jobs import jobs

    primary, admission, receipt, runtime, _ = case
    before, runtime_parent_before = (
        retry.native.snapshot(primary.parent),
        retry.native.snapshot(runtime / "p1"),
    )
    job = retry.record_external_stop(admission, receipt)
    record = retry.read(job)
    assert record["status"] == "interrupted"
    assert record["action"] == "external_harness_deadline"
    assert record["request"]["child_id"] == "p1-result01"
    assert jobs.is_interrupted(runtime, "p1")
    assert retry.native.snapshot(primary.parent) == before
    assert retry.native.snapshot(runtime / "p1") == runtime_parent_before
    assert retry.read(runtime / "p1/workflow_state.json")["status"] == "running"
    with pytest.raises(ValueError, match="already exists"):
        retry.record_external_stop(admission, receipt)


def test_future_first_admission_helper_requires_same_stop_proof(case):
    _, admission, receipt, _, _ = case
    (admission / "result.json").unlink()
    (admission / "worker_result.json").unlink()
    reviewed = retry.read(receipt)
    reviewed["mode"] = "first_admission"
    write(receipt, reviewed)
    job = retry.record_external_stop(admission, receipt, require_prechild_failure=False)
    assert retry.read(job)["status"] == "interrupted"


def test_retry_uses_identical_declaration_same_child_and_no_timeout(case, monkeypatch):
    primary, admission, receipt, runtime, transport = case
    before = retry.native.snapshot(primary.parent)
    process = Mock(returncode=0)
    native_worker = Mock(
        return_value={"status": "failed", "failure_reason": "native evidence refused"}
    )
    monkeypatch.setattr(retry.native, "recover_worker", native_worker)

    def start(*args, **kwargs):
        retry.retry_worker(transport)
        return process

    monkeypatch.setattr(retry.subprocess, "Popen", Mock(side_effect=start))
    result = retry.retry(admission, transport, receipt)
    process.wait.assert_called_once_with()
    native_worker.assert_called_once_with(transport)
    assert (transport / "declaration.json").read_bytes() == (
        admission / "declaration.json"
    ).read_bytes()
    assert result["status"] == "failed"
    assert result["new_logical_attempt"] is False
    assert result["child_id"] == "p1-result01"
    assert result["time_accounting"]["abort_at_target"] is False
    assert retry.native.snapshot(primary.parent) == before
    assert not (runtime / "p1-result01").exists()


@pytest.mark.parametrize("inside", ["runtime", "primary", "admission"])
def test_transport_cannot_modify_protected_trees(case, inside):
    primary, admission, receipt, runtime, _ = case
    folder = {"runtime": runtime / "p1", "primary": primary, "admission": admission}[
        inside
    ]
    originals, runs = (
        retry.native.snapshot(primary.parent),
        retry.native.snapshot(runtime),
    )
    with pytest.raises(ValueError, match="separate"):
        retry.retry(admission, folder / "new_transport", receipt)
    assert retry.native.snapshot(primary.parent) == originals
    assert retry.native.snapshot(runtime) == runs


def unavailable_pid_proof(case, monkeypatch):
    primary, admission, receipt, _, transport = case
    harness = transport.parent / "original_harness.py"
    harness.write_text(
        "def terminate_process_tree(process):\n process.wait(timeout=10)\n"
        "def main():\n try:\n  process.wait(timeout=1800)\n"
        " except subprocess.TimeoutExpired:\n  terminate_process_tree(process)\n"
        "  result = {'status': 'attempt_deadline_exhausted'}\n"
        " atomic_write_text(directory / 'result.json', json.dumps(result))\n",
        "utf-8",
    )
    manifest = retry.read(primary / "manifest.json")
    manifest.update(
        slot="ff2",
        implementation_sha256={
            "experiments/subscription_pipeline.py": retry.digest(harness.read_bytes()),
        },
    )
    write(primary / "manifest.json", manifest)
    outcome = retry.read(primary / "result.json")
    outcome["last_segment"] = str(primary / "segments/s1")
    write(primary / "result.json", outcome)
    declaration = retry.read(admission / "declaration.json")
    declaration.update(
        primary_manifest_sha256=retry.digest((primary / "manifest.json").read_bytes()),
        primary_result=outcome,
        primary_result_sha256=retry.digest((primary / "result.json").read_bytes()),
    )
    write(admission / "declaration.json", declaration)
    observed = datetime.now(UTC).isoformat()
    filters = {
        "script": "subscription_pipeline.py",
        "slot": "ff2",
        "worker_segment": str(Path(outcome["last_segment"]).resolve()),
    }
    inventory = {"observed_at": observed, "command_filters": filters, "matches": []}
    transcript = transport.parent / "filtered_inventory.json"
    write(transcript, inventory)
    reviewed = retry.read(receipt)
    reviewed.update(
        host_pid=None,
        pid_unavailable=True,
        observed_at=observed,
        primary_result_sha256=declaration["primary_result_sha256"],
        admission_declaration_sha256=retry.digest(
            (admission / "declaration.json").read_bytes()
        ),
        original_harness_path=str(harness),
        original_harness_sha256=retry.digest(harness.read_bytes()),
        command_filters=filters,
        query_transcript_path=str(transcript),
        query_transcript_sha256=retry.digest(transcript.read_bytes()),
    )
    write(receipt, reviewed)
    query = Mock(return_value=inventory)
    monkeypatch.setattr(retry, "filtered_inventory", query)
    return harness, transcript, query


def test_unavailable_original_pid_uses_historical_code_and_fresh_filtered_query(
    case, monkeypatch
):
    _, admission, receipt, runtime, _ = case
    _, _, query = unavailable_pid_proof(case, monkeypatch)
    before = retry.native.snapshot(runtime / "p1")
    job = retry.record_external_stop(admission, receipt)
    record = retry.read(job)
    assert record["host_pid"] is None and record["pid_unavailable"] is True
    assert record["fresh_filtered_inventory"]["matches"] == []
    assert "not global OS isolation" in record["proof_scope"]
    query.assert_called_once_with(retry.read(receipt)["command_filters"])
    assert retry.native.snapshot(runtime / "p1") == before


@pytest.mark.parametrize(
    "mutation",
    ["code-hash", "live-match", "transcript", "filters", "stale", "query-failure"],
)
def test_unavailable_pid_refuses_unproven_or_live_inventory(
    case, monkeypatch, mutation
):
    primary, admission, receipt, runtime, _ = case
    harness, transcript, query = unavailable_pid_proof(case, monkeypatch)
    if mutation == "code-hash":
        harness.write_bytes(harness.read_bytes() + b"\n# changed")
    elif mutation == "live-match":
        query.return_value = {"matches": [{"ProcessId": 9876, "Name": "python.exe"}]}
    elif mutation == "query-failure":
        query.side_effect = ValueError("Filtered inventory failed")
    elif mutation == "transcript":
        transcript.write_bytes(transcript.read_bytes() + b" ")
    elif mutation == "filters":
        reviewed = retry.read(receipt)
        reviewed["command_filters"]["slot"] = "unrelated"
        write(receipt, reviewed)
    else:
        reviewed, inventory = retry.read(receipt), retry.read(transcript)
        reviewed["observed_at"] = (
            datetime.now(UTC) - timedelta(minutes=11)
        ).isoformat()
        inventory["observed_at"] = reviewed["observed_at"]
        write(transcript, inventory)
        reviewed["query_transcript_sha256"] = retry.digest(transcript.read_bytes())
        write(receipt, reviewed)
    before, runs_before = (
        retry.native.snapshot(primary.parent),
        retry.native.snapshot(runtime),
    )
    with pytest.raises(ValueError):
        retry.record_external_stop(admission, receipt)
    assert retry.native.snapshot(primary.parent) == before
    assert retry.native.snapshot(runtime) == runs_before
