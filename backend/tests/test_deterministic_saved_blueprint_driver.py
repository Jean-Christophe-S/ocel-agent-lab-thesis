"""Synthetic admission and gate tests: no source database or provider required."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from experiments import deterministic_saved_blueprint as driver


class Artifact:
    def __init__(self, value):
        self.value = value

    def model_dump(self, **kwargs):
        return self.value

    def to_json_file(self, path):
        driver.write(path, self.value)


def state(checkpoint_status="completed", exact=True):
    bp = Artifact({"object_mappings": ["o"], "event_mappings": ["e"]})
    bp.object_mappings, bp.event_mappings = ["o"], ["e"]
    return NS(
        status="waiting_for_review",
        extraction_blueprint=bp,
        schema_context="schema",
        process_selection="selection",
        dataset_provenance=NS(sha256="hash"),
        dataset_id="synthetic",
        agent_3_evidence_checkpoint={
            "status": checkpoint_status,
            "blueprint_planning_envelope": {
                "executable_blueprint": bp.value if exact else None,
                "unresolved_decisions": ["unresolved"],
            },
        },
        blueprint_repair_strategy="hybrid",
        repair_history=Artifact({"attempts": ["old"]}),
    )


def test_partial_requires_ack_and_native_accepted_boundary():
    saved = state("stopped", False)
    recovery = {"checkpoint": "blueprint", "proposal_application": "autonomous",
                "approved_proposal": {"proposal_id": "p"}, "source_sha256": "hash"}
    with pytest.raises(ValueError, match="allow-partial"):
        driver.accepted_boundary(saved, recovery, False)
    partial, checkpoint, envelope = driver.accepted_boundary(saved, recovery, True)
    assert partial and envelope["unresolved_decisions"] == ["unresolved"]
    recovery["proposal_application"] = "none"
    with pytest.raises(ValueError, match="neither exact"):
        driver.accepted_boundary(saved, recovery, True)


def test_exact_finalized_blueprint_admitted_but_empty_or_running_rejected():
    saved = state()
    assert not driver.accepted_boundary(saved, {}, False)[0]
    saved.status = "running"
    with pytest.raises(ValueError, match="stopped"):
        driver.accepted_boundary(saved, {}, False)
    saved.status = "failed"
    saved.extraction_blueprint.event_mappings = []
    with pytest.raises(ValueError, match="nonempty"):
        driver.accepted_boundary(saved, {}, False)


def test_unknown_outcome_is_partial_even_when_executable_matches():
    saved = state()
    saved.agent_3_evidence_checkpoint["stop_reason"] = "unknown_provider_outcome"
    with pytest.raises(ValueError, match="allow-partial"):
        driver.accepted_boundary(saved, {}, False)


def test_source_provenance_requires_original_identity_and_hash():
    fields = dict(
        sha256="hash",
        source_identifier="x/source.sqlite",
        source_type="sqlite",
        storage="external",
        size_bytes=20,
    )
    saved = state()
    saved.dataset_provenance = NS(**fields)
    manifest = {"dataset": "synthetic", "source": fields.copy()}
    driver.require_source(saved, manifest, NS(**fields))
    for key, changed in (
        ("sha256", "changed"),
        ("source_identifier", "other/source.sqlite"),
    ):
        with pytest.raises(ValueError, match=key):
            driver.require_source(saved, manifest, NS(**{**fields, key: changed}))


def test_snapshots_and_pins_detect_mutation(tmp_path):
    file = tmp_path / "module.py"
    file.write_text("original")
    pins = {"module.py": driver.sha(file)}
    before = driver.snapshot(tmp_path)
    driver.require_pins(tmp_path, pins)
    file.write_text("modified")
    assert driver.snapshot(tmp_path) != before
    with pytest.raises(ValueError, match="mismatch"):
        driver.require_pins(tmp_path, pins)
    with pytest.raises(ValueError, match="outside"):
        driver.require_pins(tmp_path, {"../escape.py": "hash"})


def test_short_separate_output_and_no_provider_network(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        driver.require_output(tmp_path, tmp_path / "primary", tmp_path / "child")
    with pytest.raises(ValueError, match="short"):
        driver.require_output(
            Path("C:/run"), Path("C:/primary"), Path("C:/" + "x" * 121)
        )
    provider = driver.NoProvider()
    with pytest.raises(RuntimeError, match="ALL provider"):
        provider.generate("forbidden")
    assert provider.requests == ["forbidden"]
    import socket
    original = socket.socket
    with driver.offline(), pytest.raises(RuntimeError, match="Network forbidden"):
        socket.socket()
    assert socket.socket is original


@pytest.mark.parametrize("blocking", [True, False])
def test_native_inventory_remaining_allowance_and_downstream_gate(
    tmp_path, monkeypatch, blocking
):
    from app.workflow import runner as native

    monkeypatch.setattr(
        native,
        "_blueprint_validation_issues",
        lambda *args: [NS(code="native", blocking=True)],
    )
    saved = state()
    saved.repair_history.attempts = ["old"]
    history = Artifact({"attempts": ["new"]})
    history.attempts = ["new"]
    observed = {}

    def repair(**kwargs):
        observed.update(kwargs)
        return NS(
            history=history,
            blueprint=saved.extraction_blueprint,
            validation_issues=[NS(code="blocked", blocking=True)] if blocking else [],
        )

    runner = NS(
        validation_pipeline="pipeline",
        blueprint_lifecycle_coverage_validator=NS(
            validate=lambda *args: NS(issues=[NS(code="lifecycle", blocking=False)])
        ),
        _run_agent_3_blueprint_repair_loop=repair,
    )
    calls = []

    def freeze(*args):
        calls.append("freeze")
        return tmp_path / "frozen", ["probe"]

    def continuation(manager, state, blueprint, output, evidence):
        calls.append("gates")
        output.mkdir()
        (output / "ocel2.sqlite").write_text("synthetic validated artifact")
        return {"status": "completed", "valid_export": True}, {}

    result = driver.continue_registered(
        runner, None, saved, tmp_path / "input", tmp_path, 2, freeze, continuation
    )
    assert observed["max_repair_attempts"] == 2
    assert [i.code for i in observed["validation_issues"]] == ["native", "lifecycle"]
    assert result["remaining_blueprint_repairs_after"] == 1
    assert result["repair_attempts_total"] == 2
    assert calls == ([] if blocking else ["freeze", "gates"])
    if not blocking:
        assert Path(result["export"]).is_file()


def test_remaining_budgets_charge_existing_unknown_attempts():
    from app.workflow.recovery import _remaining_repair_budgets
    saved = NS(max_repair_attempts=3, max_post_sql_repair_attempts=2,
               repair_history=NS(attempts=[NS(attempt_artifact_paths={})]))
    assert _remaining_repair_budgets(saved) == (2, 1)


def test_typed_accepted_planning_draft_requires_ack_and_exact_saved_signature():
    from app.domain.models import EventMapping, ObjectMapping
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.models import BlueprintPlanningEnvelope, PartialBlueprintProposal
    proposal = PartialBlueprintProposal(
        target_process="Synthetic",
        extraction_scope="Observed synthetic rows",
        object_mappings=[
            ObjectMapping(
                object_type="Record",
                source_table="records",
                object_id_expression="records.id",
                object_role="primary",
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Recorded",
                activity_label="Recorded",
                source_table="records",
                event_id_expression="records.id",
                timestamp_expression="records.created_at",
            )
        ],
    )
    envelope = BlueprintPlanningEnvelope(
        plan_id="accepted-plan",
        input_artifact_signature="sha256:" + "a" * 64,
        partial_blueprint_proposal=proposal,
        unresolved_decisions=["Unknown relation meaning"],
        rationale="Accepted intermediate investigation",
    )
    saved = state("stopped", False)
    saved.extraction_blueprint = None
    saved.agent_3_evidence_checkpoint.update(
        blueprint_planning_envelope=envelope.model_dump(mode="json"),
        artifact_signatures=[artifact_signature(envelope)])
    for partial, draft in [(False, False), (True, False), (False, True)]:
        with pytest.raises(ValueError, match="requires --allow-partial"):
            driver.accepted_planning_draft(saved, partial, draft)
    bp, _, accepted = driver.accepted_planning_draft(saved, True, True)
    assert bp.event_mappings and accepted["unresolved_decisions"] == [
        "Unknown relation meaning"
    ]
    # A stale recovery Blueprint must not hide a newer, authenticated accepted
    # planning draft. Explicit diagnostic mode is not a native approval.
    older = state().extraction_blueprint
    saved.extraction_blueprint = older
    newest, _, _ = driver.accepted_planning_draft(saved, True, True)
    assert newest.event_mappings[0].event_type == "Recorded"
    assert saved.extraction_blueprint is older
    assert saved.agent_3_evidence_checkpoint[
        "blueprint_planning_envelope"
    ] == envelope.model_dump(mode="json")
    saved.agent_3_evidence_checkpoint["blueprint_planning_envelope"]["rationale"] = (
        "tampered"
    )
    with pytest.raises(ValueError, match="signature mismatch"):
        driver.accepted_planning_draft(saved, True, True)
    saved.agent_3_evidence_checkpoint = {
        "rejected_trace": envelope.model_dump(mode="json")
    }
    with pytest.raises(ValueError, match="Persisted accepted"):
        driver.accepted_planning_draft(saved, True, True)


def test_nonblocking_warnings_do_not_trigger_optional_provider_repair(
    tmp_path, monkeypatch
):
    from app.workflow import runner as native

    monkeypatch.setattr(
        native,
        "_blueprint_validation_issues",
        lambda *args: [NS(code="warning", blocking=False)],
    )
    saved=state()
    saved.repair_history.attempts=[]
    def forbidden(**kwargs):raise AssertionError("No repair of nonblocking diagnostics")

    runner = NS(
        validation_pipeline="pipeline",
        blueprint_lifecycle_coverage_validator=NS(validate=lambda *a: NS(issues=[])),
        _run_agent_3_blueprint_repair_loop=forbidden,
    )

    def continuation(*args):
        return {"status": "blocked", "valid_export": False}, {}

    result = driver.continue_registered(
        runner,
        None,
        saved,
        tmp_path / 'input',
        tmp_path,
        3,
        lambda *a: (tmp_path, []),
        continuation,
        driver.NoProvider(),
    )
    assert result["repair_attempts_used"]==0
    assert result["remaining_blueprint_repairs_after"]==3
    assert result["repair_skipped_no_blocking_issues"]
