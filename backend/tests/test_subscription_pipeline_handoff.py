import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from experiments import subscription_pipeline_handoff as handoff


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "ROOT", tmp_path)
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    runs = tmp_path / "original-runs"
    parent = runs / "parent"
    parent.mkdir(parents=True)
    (parent / "state.json").write_text("saved-parent")
    child = runs / "existing-child"
    child.mkdir()
    (child / "state.json").write_text("saved-current-child")
    calls = attempt / "calls/call_01"
    calls.mkdir(parents=True)
    for name, data in [
        ("request.json", "exact-request"),
        ("response.txt", "exact-response"),
        ("ready.json", "{}"),
        ("accepted.json", "{}"),
    ]:
        (calls / name).write_text(data)
    deadline = (datetime.now(UTC) + timedelta(seconds=300)).isoformat()
    declaration = {
        "deadline": deadline,
        "implementation_sha256": {"fixed": "hash"},
        "recovery_driver_sha256": handoff.digest(
            Path(handoff.recovery.__file__).read_bytes()
        ),
        "parent_directory": str(parent),
        "parent_id": "parent",
        "child_id": "existing-child",
        "parent_artifacts_sha256": handoff.recovery.snapshot(parent),
    }
    (attempt / "declaration.json").write_text(json.dumps(declaration))
    monkeypatch.setattr(handoff, "implementation_hashes", lambda: {"fixed": "hash"})
    return attempt, parent, child, deadline


def test_copy_preserves_originals_deadline_child_and_exact_mailbox(
    tmp_path, monkeypatch
):
    attempt, parent, child, deadline = setup(tmp_path, monkeypatch)
    before = handoff.recovery.snapshot(tmp_path)
    destination = tmp_path / "reconstruction"
    record = handoff.prepare(attempt, destination)
    copied = json.loads((destination / "declaration.json").read_text())
    assert copied["deadline"] == deadline
    assert copied["child_id"] == "existing-child"
    assert not (destination / "runs/existing-child").exists()
    assert (
        destination / "calls/call_01/response.txt"
    ).read_bytes() == b"exact-response"
    assert handoff.recovery.snapshot(parent) == copied["parent_artifacts_sha256"]
    after = handoff.recovery.snapshot(tmp_path)
    assert all(after[k] == v for k, v in before.items())
    assert record["new_native_child"] is False


def test_frozen_hash_mismatch_fails_before_copy(tmp_path, monkeypatch):
    attempt, parent, child, deadline = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(handoff, "implementation_hashes", lambda: {"changed": "hash"})
    with pytest.raises(ValueError, match="Frozen implementation"):
        handoff.prepare(attempt, tmp_path / "reconstruction")
    assert not (tmp_path / "reconstruction").exists()


def test_expired_clock_never_gets_restarted(tmp_path, monkeypatch):
    attempt, parent, child, deadline = setup(tmp_path, monkeypatch)
    p = attempt / "declaration.json"
    d = json.loads(p.read_text())
    d["deadline"] = "2000-01-01T00:00:00+00:00"
    p.write_text(json.dumps(d))
    with pytest.raises(TimeoutError):
        handoff.prepare(attempt, tmp_path / "reconstruction")
    assert not (tmp_path / "reconstruction").exists()


def test_no_reconstruction_inside_immutable_run_tree(tmp_path, monkeypatch):
    attempt, parent, child, deadline = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="outside immutable"):
        handoff.prepare(attempt, parent.parent / "unsafe")


def test_native_exception_trace_preserves_original_failure(tmp_path, monkeypatch):
    from app.workflow.runner import WorkflowRunner

    def failed(self, *args, **kwargs):
        raise FileNotFoundError(2, "Missing long artifact", "x" * 300)

    monkeypatch.setattr(WorkflowRunner, "_continue_run_after_process_selection", failed)
    original = handoff.install_exception_trace(tmp_path)
    try:
        with pytest.raises(FileNotFoundError):
            object.__new__(WorkflowRunner)._continue_run_after_process_selection()
        record = json.loads((tmp_path / "native_runner_exception.json").read_text())
        assert record["filename_length"] == 300
        assert record["error_type"] == "FileNotFoundError"
        assert "failed" in record["traceback"]
    finally:
        WorkflowRunner._continue_run_after_process_selection = original
