import json

import pytest

from app.domain.models import (
    AttributeMapping,
    ColumnInfo,
    EventMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    ObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    RepairPlan,
    RepairPolicy,
    SchemaContext,
    TableInfo,
    ValidationIssue,
)
from app.llm.providers import MockProvider
from app.validation.repair_coordinator import (
    RepairCoordinator,
    RepairProductionError,
    RepairProposal,
)
from app.validation.repair_dispatch import (
    focused_repair_issue,
    semantic_repair_dispatch,
)
from app.workflow.runner import WorkflowRunner


def _case():
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="observations",
                primary_key=["row_key"],
                row_count=2,
                columns=[
                    ColumnInfo(
                        name="row_key", data_type="INTEGER", is_primary_key=True
                    ),
                    ColumnInfo(name="occurred_at", data_type="DATETIME"),
                    ColumnInfo(name="reading", data_type="REAL"),
                    ColumnInfo(name="payload", data_type="JSON"),
                    ColumnInfo(name="entity_key", data_type="INTEGER"),
                ],
                sample_rows=[
                    {
                        "row_key": 1,
                        "occurred_at": "2025-01-01T12:00:00Z",
                        "reading": 2.5,
                    }
                ],
            ),
            TableInfo(
                name="entities",
                primary_key=["entity_key"],
                row_count=1,
                columns=[
                    ColumnInfo(
                        name="entity_key", data_type="INTEGER", is_primary_key=True
                    )
                ],
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="observations",
                source_columns=["entity_key"],
                target_table="entities",
                target_columns=["entity_key"],
            )
        ],
    )
    blueprint = ExtractionBlueprint(
        target_process="Observations",
        extraction_scope="The occupied observation source.",
        object_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="observations",
                event_id_expression="observations.row_key",
                event_source_key_expression="observations.row_key",
                timestamp_expression="observations.occurred_at",
            )
        ],
    )
    return schema, blueprint


def _issue(code, observed=None, *, blocking=False):
    return ValidationIssue(
        issue_id="finding:" + code,
        code=code,
        category="blueprint_consistency_validation",
        stage="agent3_blueprint",
        severity="error" if blocking else "warning",
        blocking=blocking,
        message="A source-bound finding.",
        affected_artifact="extraction_blueprint",
        observed=observed,
        supported_repair_strategies=["targeted_llm_patch", "human_review"],
    )


def test_candidate_name_alone_never_authorizes_an_event_or_object():
    schema, blueprint = _case()
    for code, observed in [
        (
            "candidate_event_missing_in_blueprint",
            {"event_type": "Imagined", "event_hints": []},
        ),
        ("candidate_object_missing_in_blueprint", {"object_type": "Imagined"}),
    ]:
        assert not semantic_repair_dispatch(
            _issue(code, observed), schema, blueprint
        ).actionable


def test_timestamp_hint_requires_occupied_real_source_key_and_matching_event():
    schema, blueprint = _case()
    hint = {
        "event_type": "Observed Missing",
        "source_table": "observations",
        "timestamp_column": "occurred_at",
    }
    issue = _issue(
        "candidate_event_missing_in_blueprint",
        {"event_type": "Observed Missing", "event_hints": [hint]},
    )
    assert semantic_repair_dispatch(issue, schema, blueprint).actionable
    for updates in [
        {"source_table": "invented"},
        {"timestamp_column": "invented"},
        {"event_type": "Other"},
    ]:
        bad = issue.model_copy(
            update={
                "observed": {**issue.observed, "event_hints": [{**hint, **updates}]}
            }
        )
        assert not semantic_repair_dispatch(bad, schema, blueprint).actionable
    schema.get_table("observations").row_count = 0
    schema.get_table("observations").sample_rows = []
    assert not semantic_repair_dispatch(issue, schema, blueprint).actionable


def test_scalar_coverage_focuses_existing_event_source_without_losing_full_audit():
    schema, blueprint = _case()
    items = [
        {
            "item_id": "attribute:observations.reading",
            "kind": "attribute",
            "source": "observations.reading",
        },
        {
            "item_id": "attribute:observations.payload",
            "kind": "attribute",
            "source": "observations.payload",
        },
        {
            "item_id": "attribute:unknown.reading",
            "kind": "attribute",
            "source": "unknown.reading",
        },
    ]
    issue = _issue(
        "semantic_attribute_unaccounted",
        {
            "items": items,
            "total": 3,
            "unresolved_item_ids": [i["item_id"] for i in items],
        },
    )
    dispatch = semantic_repair_dispatch(issue, schema, blueprint)
    assert dispatch.eligible_item_ids == ("attribute:observations.reading",)
    focused = focused_repair_issue(issue, dispatch)
    assert len(focused.observed["items"]) == 1
    assert focused.observed["total"] == 3
    assert (
        focused.observed["unresolved_item_ids"] == issue.observed["unresolved_item_ids"]
    )
    assert len(issue.observed["items"]) == 3


def test_declared_non_fanout_source_relationship_remains_actionable():
    schema, blueprint = _case()
    issue = _issue(
        "semantic_relation_unaccounted",
        {
            "items": [
                {
                    "item_id": "relation:observations:entities",
                    "kind": "relation",
                    "source_table": "observations",
                    "target_table": "entities",
                }
            ]
        },
    )
    assert semantic_repair_dispatch(issue, schema, blueprint).actionable
    unknown = issue.model_copy(
        update={
            "observed": {
                "items": [{**issue.observed["items"][0], "target_table": "invented"}]
            }
        }
    )
    assert not semantic_repair_dispatch(unknown, schema, blueprint).actionable


def test_scalar_on_direct_source_object_is_actionable_without_inventing_history():
    schema, blueprint = _case()
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [],
            "object_mappings": [
                ObjectMapping(
                    object_type="Observation",
                    source_table="observations",
                    object_id_expression="observations.row_key",
                )
            ],
        }
    )
    issue = _issue(
        "semantic_attribute_unaccounted",
        {
            "items": [
                {
                    "item_id": "attribute:observations.reading",
                    "kind": "attribute",
                    "source": "observations.reading",
                }
            ]
        },
    )
    assert semantic_repair_dispatch(issue, schema, blueprint).actionable
    blueprint.object_mappings[0].object_id_expression = "observations.entity_key"
    assert not semantic_repair_dispatch(issue, schema, blueprint).actionable


def test_epoch_magnitude_requires_declared_units_in_event_dispatch():
    schema, blueprint = _case()
    schema.get_table("observations").sample_rows[0]["occurred_at"] = 1700000000000
    issue = _issue(
        "candidate_event_missing_in_blueprint",
        {
            "event_type": "Missing",
            "event_hints": [
                {
                    "event_type": "Missing",
                    "source_table": "observations",
                    "timestamp_column": "occurred_at",
                }
            ],
        },
    )
    assert not semantic_repair_dispatch(issue, schema, blueprint).actionable
    schema.metadata["declared_time_contracts"] = {
        "observations.occurred_at": {
            "encoding": "epoch_milliseconds",
            "timezone": "UTC",
            "justification": "A declared fixture source contract.",
        }
    }
    assert semantic_repair_dispatch(issue, schema, blueprint).actionable


def test_embedded_reference_link_requires_evidence_from_its_actual_column():
    schema, blueprint = _case()
    source = schema.get_table("observations")
    source.metadata["json_structure_profiles"] = [
        {
            "column": "payload",
            "evidence_id": "json:observations:payload",
            "reference_family_hypotheses": [{"array_path": "$", "value_prefix": "R-"}],
        }
    ]
    schema.get_table("entities").metadata["json_structure_profiles"] = [
        {
            "column": "entity_key",
            "evidence_id": "json:entities:entity_key",
        }
    ]
    blueprint = blueprint.model_copy(
        update={
            "object_mappings": [
                ObjectMapping(
                    object_type="LiteralReference",
                    source_table="observations",
                    object_id_expression="observations.payload",
                    reference_sources=[
                        {
                            "source_table": "observations",
                            "json_column": "payload",
                            "array_path": "$",
                            "value_prefix": "R-",
                            "evidence_references": ["json:observations:payload"],
                        }
                    ],
                )
            ]
        }
    )
    item = {
        "item_id": "reference_link:observations.payload:$:R-:Observed:LiteralReference",
        "kind": "relation",
        "basis": "observed_embedded_reference",
        "source": "observations.payload",
        "array_path": "$",
        "value_prefix": "R-",
        "event_type": "Observed",
        "object_type": "LiteralReference",
        "evidence_id": "json:observations:payload",
    }
    issue = _issue("semantic_relation_unaccounted", {"items": [item]})
    assert semantic_repair_dispatch(issue, schema, blueprint).actionable
    issue = issue.model_copy(
        update={
            "observed": {
                "items": [
                    {
                        **item,
                        "evidence_id": "json:entities:entity_key",
                    }
                ]
            }
        }
    )
    assert not semantic_repair_dispatch(issue, schema, blueprint).actionable


def test_sample_identity_hypotheses_and_name_only_scope_advisories_remain_visible():
    schema, blueprint = _case()
    for code in [
        "semantic_reference_unaccounted",
        "attribute_scope_suspicious",
        "attribute_temporal_behavior_unresolved",
    ]:
        issue = _issue(
            code,
            {
                "items": [
                    {
                        "item_id": "reference:observations.payload:$:P-",
                        "kind": "reference",
                        "source": "observations.payload",
                    }
                ]
            },
        )
        assert not semantic_repair_dispatch(issue, schema, blueprint).actionable
        assert issue.code == code


@pytest.mark.parametrize("blocking", [False, True])
def test_only_advisories_make_no_provider_call_and_preserve_blocking_findings(
    tmp_path, blocking
):
    schema, blueprint = _case()
    provider = MockProvider(response="must-not-be-requested")
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    selection = ProcessSelection(
        selected_process_name="Observations",
        selection_mode="automatic",
        justification="Inspect the occupied source.",
        selected_candidate=ProcessCandidate(
            name="Observations",
            description="Inspect source observations",
            relevant_tables=["observations"],
            main_object_types=[],
            possible_event_types=["Observed"],
            confidence=0.8,
        ),
    )
    issue = _issue("attribute_temporal_behavior_unresolved", blocking=blocking)
    result = runner._run_agent_3_blueprint_repair_loop(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=blueprint,
        validation_issues=[issue],
        max_repair_attempts=3,
        blueprint_repair_strategy="hybrid",
        agent_traces=[],
        run_dir=tmp_path / "run",
    )
    assert provider.requests == []
    assert result.blueprint == blueprint
    assert result.validation_issues == [issue]
    assert result.history.attempts == []
    assert result.termination_reason == "human_review_required"
    audit = json.loads(
        (tmp_path / "run/repair/agent3_blueprint/dispatch.json").read_text()
    )
    assert audit["warnings_remain_in_validation"]
    assert not audit["findings"][0]["actionable"]


def test_rejected_warning_only_plan_stops_even_when_retryable_and_blocker_remains():
    schema, blueprint = _case()
    issue = _issue("source_time_contract_conflict", blocking=True)
    calls = []

    def produce(artifact, issues, attempt):
        calls.append(attempt)
        raise RepairProductionError(
            "Hybrid Blueprint repair plan must target extraction_blueprint.",
            repair_plan=RepairPlan(
                target_artifact="manual_review",
                reason="No evidence for a patch.",
                triggering_issue_ids=[issue.issue_id],
                operations=[
                    {
                        "operation": "accept_warning",
                        "issue_id": issue.issue_id,
                        "rationale": "Cannot resolve clock.",
                    }
                ],
            ),
            output_artifact=artifact,
            validation_after=issues,
            repair_strategy="targeted_llm_patch",
            retryable=True,
        )

    result = RepairCoordinator().run(
        initial_artifact=blueprint,
        initial_issues=[issue],
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[issue.code],
            allowed_strategies=["targeted_llm_patch"],
            maximum_attempts=3,
            llm_use_allowed=True,
        ),
        produce_repair=produce,
        validate=lambda _: [issue],
    )
    assert calls == [1]
    assert result.termination_reason == "no_change"
    assert result.validation_issues == [issue]
    attempt = result.history.attempts[0]
    assert attempt.patch_applied is False
    assert attempt.trigger_issue_resolved is False
    assert attempt.no_op is True
    assert "must target extraction_blueprint" in attempt.error_message


def test_accepted_event_patch_unlocks_attribute_repair_against_current_artifact():
    schema, with_event = _case()
    empty = with_event.model_copy(update={"event_mappings": []})
    event_issue = _issue(
        "candidate_event_missing_in_blueprint",
        {
            "event_type": "Observed",
            "event_hints": [
                {
                    "event_type": "Observed",
                    "source_table": "observations",
                    "timestamp_column": "occurred_at",
                }
            ],
        },
    )
    attribute_issue = _issue(
        "semantic_attribute_unaccounted",
        {
            "items": [
                {
                    "item_id": "attribute:observations.reading",
                    "kind": "attribute",
                    "source": "observations.reading",
                }
            ]
        },
    )
    reading = AttributeMapping(
        target_scope="event",
        target_type="Observed",
        attribute_name="reading",
        source_expression="observations.reading",
    )
    calls = []

    def validate(artifact):
        return ([event_issue] if not artifact.event_mappings else []) + (
            [attribute_issue] if not artifact.attribute_mappings else []
        )

    def produce(artifact, issues, attempt):
        calls.append([i.issue_id for i in issues])
        if not artifact.event_mappings:
            output = artifact.model_copy(
                update={"event_mappings": with_event.event_mappings}
            )
            operation = {
                "operation": "add_event_mapping",
                "mapping": with_event.event_mappings[0].model_dump(),
                "reason": "Retain the grounded occurrence.",
            }
        else:
            output = artifact.model_copy(update={"attribute_mappings": [reading]})
            operation = {
                "operation": "add_attribute_mapping",
                "mapping": reading.model_dump(),
                "reason": "Retain its literal source measurement.",
            }
        return RepairProposal(
            repair_plan=RepairPlan(
                target_artifact="extraction_blueprint",
                reason="One grounded addition.",
                triggering_issue_ids=[i.issue_id for i in issues],
                operations=[operation],
            ),
            output_artifact=output,
            changes_made=[operation["reason"]],
            addressed_issue_ids=[i.issue_id for i in issues],
        )

    result = RepairCoordinator().run(
        initial_artifact=empty,
        initial_issues=validate(empty),
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            maximum_attempts=2,
            supported_issue_codes=[event_issue.code, attribute_issue.code],
            allowed_strategies=["targeted_llm_patch"],
            llm_use_allowed=True,
            enforce_quality_gate=True,
        ),
        produce_repair=produce,
        validate=validate,
        classify_issue_with_artifact=lambda issue, artifact: (
            semantic_repair_dispatch(issue, schema, artifact).actionable
        ),
    )
    assert calls == [[event_issue.issue_id], [attribute_issue.issue_id]]
    assert result.termination_reason == "validation_passed"
    assert result.final_artifact.attribute_mappings == [reading]
    assert all(attempt.patch_applied for attempt in result.history.attempts)
    assert all(attempt.quality_gate_passed for attempt in result.history.attempts)


def test_reworded_rejections_do_not_restart_the_unchanged_context_budget():
    _, blueprint = _case()
    issue = _issue("source_time_contract_conflict", blocking=True)
    calls = []

    def produce(artifact, issues, attempt):
        calls.append(attempt)
        reason = f"A different unsupported guess {attempt}"
        raise RepairProductionError(
            reason,
            repair_plan=RepairPlan(
                target_artifact="extraction_blueprint",
                reason=reason,
                triggering_issue_ids=[issue.issue_id],
                operations=[{"operation": "add_assumption", "assumption": reason}],
            ),
            output_artifact=artifact.model_copy(update={"assumptions": [reason]}),
            validation_after=issues,
            repair_strategy="targeted_llm_patch",
            retryable=True,
        )

    result = RepairCoordinator().run(
        initial_artifact=blueprint,
        initial_issues=[issue],
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            maximum_attempts=5,
            supported_issue_codes=[issue.code],
            allowed_strategies=["targeted_llm_patch"],
            llm_use_allowed=True,
        ),
        produce_repair=produce,
        validate=lambda _: [issue],
    )
    assert calls == [1, 2]
    assert result.final_artifact == blueprint
    assert result.validation_issues == [issue]
    assert result.termination_reason == "operation_failed"
    assert len({a.operation_signature for a in result.history.attempts}) == 2
    assert all(a.patch_applied is False for a in result.history.attempts)
