import json

import experiments.subscription_pipeline_recovery as recovery
import pytest


def primary(tmp_path, status="attempt_deadline_exhausted", selection=True):
    directory = tmp_path / "primary"
    directory.mkdir()
    segment = directory / "segments" / "segment_01"
    parent = segment / "runs" / "parent"
    parent.mkdir(parents=True)
    (parent / "workflow_state.json").write_text(
        json.dumps({"process_selection": {"accepted": True} if selection else None}),
        "utf8",
    )
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "request": {"run_id": "parent"},
                "implementation_sha256": {"version": "fixed"},
                "source": {"sha256": "unchanged"},
            }
        ),
        "utf8",
    )
    (directory / "result.json").write_text(
        json.dumps({"status": status, "last_segment": str(segment)}), "utf8"
    )
    return directory, parent


def test_declares_separate_bounded_recovery_preserving_primary(tmp_path, monkeypatch):
    directory, parent = primary(tmp_path)
    before = recovery.snapshot(directory)
    monkeypatch.setattr(recovery, "implementation_hashes", lambda: {"version": "fixed"})
    destination = tmp_path / "posthoc01"
    declaration = recovery.declare_recovery(directory, destination)
    assert recovery.snapshot(directory) == before
    assert declaration["parent_artifacts_sha256"] == recovery.snapshot(parent)
    assert declaration["budget_seconds"] == 1800
    assert declaration["independent_repetition"] is False
    assert declaration["a1_resampling"] is False
    assert declaration["feedback"] == ""
    assert declaration["proposal"] is None
    with pytest.raises(FileExistsError):
        recovery.declare_recovery(directory, destination)


@pytest.mark.parametrize("status", ["completed", "running", "not_started"])
def test_no_recovery_before_actual_primary_failure(tmp_path, status):
    directory, _ = primary(tmp_path, status=status)
    with pytest.raises(ValueError, match="actual stopped"):
        recovery.declare_recovery(directory, tmp_path / "recovery")


def test_recovery_requires_accepted_a1_scope(tmp_path):
    directory, _ = primary(tmp_path, selection=False)
    with pytest.raises(ValueError, match="accepted A1"):
        recovery.declare_recovery(directory, tmp_path / "recovery")


def test_no_silent_recovery_after_implementation_change(tmp_path, monkeypatch):
    directory, _ = primary(tmp_path)
    monkeypatch.setattr(
        recovery, "implementation_hashes", lambda: {"version": "changed"}
    )
    with pytest.raises(ValueError, match="Implementation changed"):
        recovery.declare_recovery(directory, tmp_path / "recovery")


def sibling_fixture(tmp_path, monkeypatch):
    directory, parent = primary(tmp_path)
    fields = {
        k: []
        for k in (
            "rounds",
            "invocations",
            "seen_request_signatures",
            "seen_result_digests",
        )
    }
    fields["budget_ledger"] = {"consumed": 1, "reserved": 2}
    state = {
        "process_selection": {"accepted": True},
        "agent_3_evidence_checkpoint": fields,
    }
    (parent / "workflow_state.json").write_text(json.dumps(state))
    files = {
        "backend/app/workflow/runner.py",
        "backend/app/evidence/agent1_loop.py",
        "backend/app/evidence/agent3_loop.py",
        "backend/app/evidence/recovery.py",
    }
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["implementation_sha256"] = {f: "before" for f in files}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        recovery, "implementation_hashes", lambda: {f: "after" for f in files}
    )
    receipt = tmp_path / "reviewed.json"
    receipt.write_text(
        json.dumps(
            {
                "approved": True,
                "implementation_delta": {
                    f: {"primary": "before", "posthoc": "after"} for f in files
                },
            }
        )
    )
    first = tmp_path / "first"
    first.mkdir()
    (first / "declaration.json").write_text(
        json.dumps(
            {
                "primary_directory": str(directory.resolve()),
                "child_id": "parent-posthoc01",
            }
        )
    )
    (first / "result.json").write_text(json.dumps({"status": "failed"}))
    child = parent.parent / "parent-posthoc01"
    child.mkdir()
    (child / "workflow_state.json").write_text(json.dumps(state))
    return directory, parent, receipt, first, child


def test_second_sibling_preserves_true_parent_and_dependency(tmp_path, monkeypatch):
    directory, parent, receipt, first, child = sibling_fixture(tmp_path, monkeypatch)
    declaration = recovery.declare_recovery(
        directory, tmp_path / "second", revision_receipt=receipt, depends_on=first
    )
    assert declaration["child_id"] == "parent-posthoc02"
    assert declaration["native_depth"] == 1
    assert declaration["parent_id"] == "parent"
    assert declaration["depends_on_attempt"]["directory"] == str(first.resolve())


def test_second_sibling_rejects_extra_resource_charge(tmp_path, monkeypatch):
    directory, parent, receipt, first, child = sibling_fixture(tmp_path, monkeypatch)
    state = json.loads((child / "workflow_state.json").read_text())
    state["agent_3_evidence_checkpoint"]["budget_ledger"]["consumed"] = 2
    (child / "workflow_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="additional consumed"):
        recovery.declare_recovery(
            directory, tmp_path / "second", revision_receipt=receipt, depends_on=first
        )


def test_third_child_is_never_admitted(tmp_path, monkeypatch):
    directory, parent, receipt, first, child = sibling_fixture(tmp_path, monkeypatch)
    (parent.parent / "parent-posthoc02").mkdir()
    with pytest.raises(ValueError, match="At most two"):
        recovery.declare_recovery(
            directory, tmp_path / "third", revision_receipt=receipt, depends_on=first
        )


def test_reviewed_hash_mismatch_is_rejected(tmp_path, monkeypatch):
    directory, parent, receipt, first, child = sibling_fixture(tmp_path, monkeypatch)
    data = json.loads(receipt.read_text())
    next(iter(data["implementation_delta"].values()))["posthoc"] = "wrong"
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash differs"):
        recovery.declare_recovery(
            directory, tmp_path / "second", revision_receipt=receipt, depends_on=first
        )


def test_two_recorded_admissions_block_even_without_child_directories(
    tmp_path, monkeypatch
):
    directory, parent, receipt, first, child = sibling_fixture(tmp_path, monkeypatch)
    for index in (1, 2):
        admission = (
            directory.parent / "posthoc" / f"attempt{index}" / "declaration.json"
        )
        admission.parent.mkdir(parents=True)
        admission.write_text(
            json.dumps(
                {
                    "primary_directory": str(directory.resolve()),
                    "child_id": f"parent-posthoc{index:02d}",
                }
            )
        )
    with pytest.raises(ValueError, match="total immutable posthoc admissions"):
        recovery.declare_recovery(
            directory,
            tmp_path / "duplicate",
            revision_receipt=receipt,
            depends_on=first,
        )


def descendant_fixture(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    directory, parent = primary(tmp_path)
    previous = tmp_path / "posthoc" / "first"
    previous.mkdir(parents=True)
    names = {
        "backend/app/workflow/recovery.py",
        "backend/app/workflow/router.py",
        "backend/app/workflow/runner.py",
        "backend/app/evidence/recovery.py",
        "backend/app/evidence/agent3_loop.py",
    }
    deadline = (datetime.now(UTC) + timedelta(seconds=900)).isoformat()
    prior = {
        "primary_directory": str(directory.resolve()),
        "implementation_sha256": {name: "before" for name in names},
        "deadline": deadline,
        "child_id": "parent-posthoc01",
    }
    (previous / "declaration.json").write_text(json.dumps(prior))
    child = parent.parent / "parent-posthoc01"
    child.mkdir()
    (child / "workflow_state.json").write_text(
        json.dumps({"run_id": "parent-posthoc01", "recovery_depth": 1})
    )
    (previous / "result.json").write_text(
        json.dumps({"status": "waiting_for_review", "output_directory": str(child)})
    )
    receipt = tmp_path / "amendment.json"
    receipt.write_text(
        json.dumps(
            {
                "approved": True,
                "predecessor_directory": str(previous.resolve()),
                "inherited_deadline": deadline,
                "total_posthoc_cap": 2,
                "implementation_delta": {
                    name: {"primary": "before", "posthoc": "after"} for name in names
                },
            }
        )
    )
    monkeypatch.setattr(
        recovery, "implementation_hashes", lambda: {name: "after" for name in names}
    )
    return previous, receipt, child, deadline


def test_descendant_uses_latest_parent_and_inherits_existing_clock(
    tmp_path, monkeypatch
):
    previous, receipt, child, deadline = descendant_fixture(tmp_path, monkeypatch)
    result = recovery.declare_descendant(
        previous, tmp_path / "descendant", revision_receipt=receipt
    )
    assert result["deadline"] == deadline
    assert result["budget_seconds"] < 900
    assert result["new_1800_second_allotment"] is False
    assert result["native_depth"] == 2
    assert result["parent_directory"] == str(child.resolve())
    assert result["parent_id"] == "parent-posthoc01"
    assert result["parent_artifacts_sha256"] == recovery.snapshot(child)


def test_expired_descendant_is_never_admitted(tmp_path, monkeypatch):
    previous, receipt, child, deadline = descendant_fixture(tmp_path, monkeypatch)
    data = json.loads((previous / "declaration.json").read_text())
    data["deadline"] = "2000-01-01T00:00:00+00:00"
    (previous / "declaration.json").write_text(json.dumps(data))
    with pytest.raises(TimeoutError):
        recovery.declare_descendant(
            previous, tmp_path / "descendant", revision_receipt=receipt
        )
    assert not (tmp_path / "descendant").exists()


def test_depth_three_descendant_is_rejected(tmp_path, monkeypatch):
    previous, receipt, child, deadline = descendant_fixture(tmp_path, monkeypatch)
    (child / "workflow_state.json").write_text(
        json.dumps({"run_id": "parent-posthoc01", "recovery_depth": 2})
    )
    with pytest.raises(ValueError, match="depth-two"):
        recovery.declare_descendant(
            previous, tmp_path / "descendant", revision_receipt=receipt
        )


def test_explicit_new_dependent_allowance_discloses_prior_deadline(
    tmp_path, monkeypatch
):
    previous, receipt, child, deadline = descendant_fixture(tmp_path, monkeypatch)
    data = json.loads(receipt.read_text())
    data["deadline_amendment"] = {
        "maximum_seconds": 1800,
        "reason": (
            "Controller debugging consumed predecessor clock "
            "with zero accepted model replies"
        ),
        "authorized_by": "Synthetic recovery authorization",
    }
    receipt.write_text(json.dumps(data))
    declaration = recovery.declare_descendant(
        previous, tmp_path / "descendant", revision_receipt=receipt
    )
    assert declaration["superseded_predecessor_deadline"] == deadline
    assert declaration["new_1800_second_allotment"] is True
    assert declaration["budget_seconds"] == 1800
    assert declaration["independent_repetition"] is False
    assert declaration["parent_id"] == "parent-posthoc01"
