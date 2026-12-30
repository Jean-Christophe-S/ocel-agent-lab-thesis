"""Changed source identity foundations allow one bounded O2O reconsideration."""

import json
from types import SimpleNamespace

import pytest
from test_o2o_planning_review import _fixture

from app.agents.o2o_planning import o2o_decision_work
from app.domain.models import CoverageDecision, ObjectMapping
from app.evidence.agent3_loop import (
    _o2o_review_binding_history,
    _o2o_review_needs,
    _record_o2o_review_bindings,
)


def _checkpoint():
    return SimpleNamespace(rounds=[], investigation_summary={})


def _complete(checkpoint, schema, proposal, selection, need, *, ordinary_id=None):
    checkpoint.investigation_summary.setdefault("o2o_review_batches", {})[
        need.need_id
    ] = list(need.decision_item_ids)
    _record_o2o_review_bindings(schema, proposal, selection, checkpoint, [need])
    checkpoint.rounds.append(
        SimpleNamespace(
            need_ids=["ordinary", need.need_id] if ordinary_id else [need.need_id],
            decision_item_ids=[ordinary_id, *need.decision_item_ids]
            if ordinary_id
            else need.decision_item_ids,
            request_ids=["ordinary-query"] if ordinary_id else [],
        )
    )


def test_later_endpoint_object_recovers_omitted_relation_without_third_review():
    schema, proposal, selection = _fixture()
    target = proposal.object_mappings.pop()
    checkpoint = _checkpoint()
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    assert (
        _o2o_review_needs(schema, proposal, selection, checkpoint, ready_only=True)
        == []
    )
    _complete(checkpoint, schema, proposal, selection, first)
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []

    # The relation still uses the same source rows and candidate ID, but the
    # missing referenced entity is now grounded independently by its own table.
    proposal.object_mappings.append(target)
    second = _o2o_review_needs(
        schema, proposal, selection, checkpoint, ready_only=True
    )[0]
    assert second.decision_item_ids == first.decision_item_ids
    assert second.need_id != first.need_id
    assert not second.blocking  # No extra query or hard round-budget exception.
    _complete(checkpoint, schema, proposal, selection, second)
    target.namespace_id = True
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []
    assert len(_o2o_review_binding_history(checkpoint)[first.decision_item_ids[0]]) == 2


def test_revisit_waits_until_both_missing_endpoint_bindings_are_available():
    schema, proposal, selection = _fixture()
    objects = proposal.object_mappings
    proposal.object_mappings = []
    checkpoint = _checkpoint()
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    _complete(checkpoint, schema, proposal, selection, first)
    proposal.object_mappings = [objects[0]]
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []
    proposal.object_mappings.append(objects[1])
    assert _o2o_review_needs(schema, proposal, selection, checkpoint)


def test_unchanged_identities_do_not_repeat_for_prose_citations_or_other_entities():
    schema, proposal, selection = _fixture()
    checkpoint = _checkpoint()
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    _complete(checkpoint, schema, proposal, selection, first)
    proposal.object_mappings[0].description = "Clearer explanation of the same identity"
    proposal.object_mappings[0].object_role = "participating"
    proposal.object_mappings.append(
        ObjectMapping(
            object_type="UnrelatedRecord",
            source_table="edges",
            object_id_expression="edges.row_id",
        )
    )
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id=first.decision_item_ids[0],
            disposition="unresolved",
            basis="other",
            rationale="Different wording does not constitute a new observation",
            evidence_references=["column:edges.left_ref", "column:edges.right_ref"],
        )
    ]
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []


def test_initial_concrete_exclusion_stays_closed_without_prior_review_history():
    schema, proposal, selection = _fixture()
    item = o2o_decision_work(schema, proposal, selection)["items"][0]
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id=item["item_id"],
            disposition="excluded",
            basis="other",
            rationale="The original candidate is a checked alternative representation",
            evidence_references=["column:edges.left_ref"],
        )
    ]
    proposal.object_mappings[0].namespace_id = True
    assert o2o_decision_work(schema, proposal, selection)["items"] == []
    assert _o2o_review_needs(schema, proposal, selection, _checkpoint()) == []


def test_prior_controller_exclusion_reopens_only_after_exact_binding_change():
    schema, proposal, selection = _fixture()
    target = proposal.object_mappings.pop()
    checkpoint = _checkpoint()
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    _complete(checkpoint, schema, proposal, selection, first)
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id=first.decision_item_ids[0],
            disposition="excluded",
            basis="other",
            rationale="The target has no independently identified object yet",
            evidence_references=["column:edges.right_ref"],
        )
    ]
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []
    proposal.object_mappings.append(target)
    second = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    # The provider's filtered revision payload must retain the reopened item
    # and original exclusion, rather than giving it an empty work bundle.
    payload = o2o_decision_work(
        schema, proposal, selection, active_item_ids=set(second.decision_item_ids)
    )
    assert [item["item_id"] for item in payload["items"]] == second.decision_item_ids
    assert payload["items"][0]["prior_decision"]["disposition"] == "excluded"


def test_mixed_round_binding_audit_survives_json_restore_without_marking_sql_work():
    schema, proposal, selection = _fixture()
    checkpoint = _checkpoint()
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    _complete(
        checkpoint,
        schema,
        proposal,
        selection,
        first,
        ordinary_id="relation:ordinary-source",
    )
    restored = SimpleNamespace(
        rounds=checkpoint.rounds,
        investigation_summary=json.loads(json.dumps(checkpoint.investigation_summary)),
    )
    history = _o2o_review_binding_history(restored)
    assert set(history) == set(first.decision_item_ids)
    assert all(values[0].startswith("sha256:") for values in history.values())
    assert _o2o_review_needs(schema, proposal, selection, restored) == []
    proposal.object_mappings[0].namespace_id = True
    assert _o2o_review_needs(schema, proposal, selection, restored)


def test_legacy_once_only_checkpoint_does_not_guess_its_missing_identity_signature():
    schema, proposal, selection = _fixture()
    checkpoint = _checkpoint()
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    checkpoint.rounds.append(
        SimpleNamespace(
            need_ids=[first.need_id],
            decision_item_ids=first.decision_item_ids,
            request_ids=[],
        )
    )
    proposal.object_mappings[0].namespace_id = True
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []


@pytest.mark.parametrize("ordinary_count", [1, 2, 3])
def test_optional_relation_review_waits_for_blocking_work(ordinary_count):
    from test_agent3_evidence_loop import _need

    from app.evidence.agent3_loop import _piggyback_o2o_needs

    schema, proposal, selection = _fixture()
    checkpoint = _checkpoint()
    assert _o2o_review_needs(schema, proposal, selection, checkpoint, ready_only=True)
    needs = [_need(need_id=f"ordinary-{index}") for index in range(ordinary_count)]
    assert needs[0].blocking
    assert (
        _piggyback_o2o_needs(
            needs, schema, proposal, selection, checkpoint, automatic=True
        )
        is needs
    )


@pytest.mark.parametrize("blocking_count", [1, 3])
def test_blocking_activity_decision_is_retained_before_optional_relation_work(
    monkeypatch,
    blocking_count,
):
    from test_agent3_evidence_loop import _need

    from app.evidence.agent3_loop import Agent3EvidenceCoordinator
    from app.evidence.models import BlueprintPlanningEnvelope, EvidencePolicy
    from app.validation import (
        activity_granularity,
        coverage_evidence,
        semantic_coverage,
    )
    from app.validation.schema_evidence import build_schema_evidence_catalog

    schema, proposal, selection = _fixture()
    ordinary = [
        SimpleNamespace(code=f"optional-{index}", blocking=False) for index in range(3)
    ]
    blocking = [
        SimpleNamespace(code="activity_abstraction_invalid", blocking=True, token=index)
        for index in range(blocking_count)
    ]
    monkeypatch.setattr(semantic_coverage, "coverage_issues", lambda *_a, **_k: [])
    monkeypatch.setattr(
        activity_granularity,
        "activity_preservation_issues",
        lambda *_a, **_k: [*ordinary, *blocking],
    )
    need = _need().model_copy(
        update={
            "need_id": "retain-raw-activity",
            "tables": ["edges"],
            "columns": {"edges": ["left_ref"]},
            "decision_item_ids": ["event:edges.left_ref"],
            "blocking": True,
        }
    )
    monkeypatch.setattr(
        coverage_evidence,
        "coverage_evidence_needs",
        lambda issue, *_a, **_k: (
            [
                need.model_copy(
                    update={"decision_item_ids": [f"activity:record-{issue.token}"]}
                )
            ]
            if issue.blocking
            else [need.model_copy(update={"need_id": issue.code, "blocking": False})]
        ),
    )
    coordinator = Agent3EvidenceCoordinator(
        profiler=SimpleNamespace(plan_tier2=lambda **_kw: SimpleNamespace(requests=[])),
        probe_service=None,
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="blocked-source-label",
        input_artifact_signature="sha256:" + "a" * 64,
        partial_blueprint_proposal=proposal,
        rationale="The label abstraction must preserve its raw source discriminator",
    )
    result = coordinator._coverage_plan(
        plan,
        schema,
        build_schema_evidence_catalog(schema),
        selection,
        SimpleNamespace(rounds=[], seen_request_signatures=[]),
        EvidencePolicy(enabled=True, adaptive_evidence_enabled=True),
        SimpleNamespace(execution_mode="llm"),
        "test",
        "source",
        "hash",
    )
    assert len(result.evidence_needs) == 1
    assert result.evidence_needs[0].need_id == "retain-raw-activity"
    assert result.evidence_needs[0].blocking
    assert len(result.evidence_needs[0].decision_item_ids) == blocking_count
    assert result.evidence_needs[0].requesting_component == "source_coverage_decision"
    assert result.executable_blueprint is None
    assert result.partial_blueprint_proposal == plan.partial_blueprint_proposal
    BlueprintPlanningEnvelope.model_validate(result.model_dump())


def _mapped_family_fixture(*, prefix="A-", reverse=False):
    from test_o2o_inventory import _table

    from app.domain.models import JsonReferenceSource, ObjectObjectMapping

    schema, proposal, selection = _fixture()
    for row in schema.get_table("edges").sample_rows:
        row["left_ref"] = row["left_ref"].replace("A-", "X-")
    stream = _table("stream", [{"refs": json.dumps(["A-1", "A-2"])}])
    stream.metadata["json_structure_profiles"] = [
        {
            "column": "refs",
            "reference_family_hypotheses": [
                {
                    "array_path": "$",
                    "value_prefix": "A-",
                    "sample_ids": ["A-1", "A-2"],
                }
            ],
        }
    ]
    schema.tables.append(stream)
    selection.selected_candidate.relevant_tables.append("stream")
    obj = proposal.object_mappings[0]
    obj.source_table = "stream"
    obj.object_id_expression = "stream.refs"
    obj.reference_sources = [
        JsonReferenceSource(
            source_table="stream",
            json_column="refs",
            value_prefix=prefix,
            evidence_references=["column:stream.refs"],
        )
    ]
    left, right = ("right_ref", "left_ref") if reverse else ("left_ref", "right_ref")
    proposal.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="B" if reverse else "A",
            target_object_type="A" if reverse else "B",
            source_object_id_expression="edges." + left,
            target_object_id_expression="edges." + right,
            relation_source={
                "source_table": "edges",
                "source_column": left,
                "target_column": right,
                "evidence_references": [
                    "column:edges.left_ref",
                    "column:edges.right_ref",
                ],
            },
            qualifier="observed_source_pair",
        )
    ]
    return schema, proposal, selection


@pytest.mark.parametrize("reverse", [False, True])
def test_mapped_scalar_pair_with_declared_family_contradiction_is_still_reviewed(
    reverse,
):
    schema, proposal, selection = _mapped_family_fixture(reverse=reverse)
    before = proposal.model_dump()
    work = o2o_decision_work(schema, proposal, selection)
    pair = next(item for item in work["items"] if item["kind"] == "scalar_pair")
    assert pair["coverage_status"] == "mapped"
    assert pair["authored_mapping_binding_review"]["requires_review"]
    bad = [
        check
        for check in pair["authored_mapping_binding_review"]["checks"]
        if check["status"] == "contradicted_declared_reference_family"
    ]
    assert len(bad) == 1 and bad[0]["side"] == "source"
    assert bad[0]["authored_object_type"] == "A"
    assert _o2o_review_needs(schema, proposal, selection, _checkpoint())
    assert proposal.model_dump() == before  # The controller changes no identities.


@pytest.mark.parametrize("prefix", ["X-", None])
def test_mapped_pair_without_overlap_is_not_reopened_when_family_allows_it(prefix):
    schema, proposal, selection = _mapped_family_fixture(prefix=prefix)
    # The bounded sample lacks these endpoints in the object source. That is
    # missing membership evidence, not a proven contradiction of its operator.
    assert o2o_decision_work(schema, proposal, selection)["items"] == []
    assert _o2o_review_needs(schema, proposal, selection, _checkpoint()) == []


def test_exact_scalar_identity_replaces_incompatible_family_without_auto_creation():
    schema, proposal, selection = _mapped_family_fixture()
    assert o2o_decision_work(schema, proposal, selection)["items"]
    # Only the explicitly reviewed blueprint may add this independently stored
    # reference. The helper must then stop claiming the existing recipe is bad.
    proposal.object_mappings.append(
        ObjectMapping(
            object_type="RecordedReference",
            source_table="edges",
            object_id_expression="edges.left_ref",
            object_role="reference",
        )
    )
    proposal.object_to_object_mappings[0].source_object_type = "RecordedReference"
    assert o2o_decision_work(schema, proposal, selection)["items"] == []


def test_one_source_row_cannot_hide_incompatible_endpoint_behind_compatible_rows():
    schema, proposal, selection = _mapped_family_fixture()
    schema.get_table("edges").sample_rows[0]["left_ref"] = "A-1"
    work = o2o_decision_work(schema, proposal, selection)
    item = next(item for item in work["items"] if item["kind"] == "scalar_pair")
    bad = [
        check
        for check in item["authored_mapping_binding_review"]["checks"]
        if check["status"] == "contradicted_declared_reference_family"
    ]
    assert bad[0]["incompatible_observed_ids"] == ["X-2"]
    assert not item["authored_mapping_binding_review"][
        "complete_endpoint_membership_verified"
    ]


def test_mapped_json_recipe_checks_its_authored_type_against_literal_family():
    from test_o2o_inventory import _table

    from app.domain.models import JsonReferenceSource, ObjectObjectMapping

    schema, proposal, selection = _fixture()
    stream = _table("stream", [{"refs": json.dumps(["A-1", "B-1"])}])
    stream.metadata["json_structure_profiles"] = [
        {
            "column": "refs",
            "reference_family_hypotheses": [
                {"array_path": "$", "value_prefix": "A-", "sample_ids": ["A-1"]},
                {"array_path": "$", "value_prefix": "B-", "sample_ids": ["B-1"]},
            ],
        }
    ]
    schema.tables.append(stream)
    selection.selected_candidate.relevant_tables.append("stream")
    proposal.object_mappings[0].reference_sources = [
        JsonReferenceSource(
            source_table="stream",
            json_column="refs",
            value_prefix="X-",
            evidence_references=["column:stream.refs"],
        )
    ]
    proposal.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="A",
            target_object_type="B",
            source_object_id_expression="stream.refs",
            target_object_id_expression="stream.refs",
            json_relation_source={
                "source_table": "stream",
                "json_column": "refs",
                "array_path": "$",
                "source_prefix": "A-",
                "target_prefix": "B-",
                "evidence_references": ["column:stream.refs"],
            },
            qualifier="observed_co_reference",
            semantic_basis="source_reference",
        )
    ]
    work = o2o_decision_work(schema, proposal, selection)
    item = next(item for item in work["items"] if item["kind"] == "json_family_pair")
    assert item["coverage_status"] == "mapped"
    assert item["authored_mapping_binding_review"]["requires_review"]
    assert not item["authored_mapping_binding_review"]["automatic_mapping_changes"]
