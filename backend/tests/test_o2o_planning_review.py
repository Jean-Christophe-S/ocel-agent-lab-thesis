"""A zero-relation draft must still review independent source observations."""

from types import SimpleNamespace

import pytest
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture
from test_o2o_inventory import _table

from app.agents.o2o_planning import o2o_decision_work
from app.domain.models import CoverageDecision, ObjectMapping, SchemaContext
from app.evidence.agent3_loop import (
    _core_after_optional_contract_rejection,
    _is_o2o_review_pass,
    _o2o_review_needs,
    _reserve_final_blueprint_finalization,
    _reserve_final_payload_review,
)
from app.evidence.models import BlueprintPlanningEnvelope, PartialBlueprintProposal
from app.validation.schema_evidence import build_schema_evidence_catalog


def _fixture():
    schema = SchemaContext(
        tables=[
            _table("a", [{"k": "A-1"}, {"k": "A-2"}], pk=["k"]),
            _table("b", [{"k": "B-1"}, {"k": "B-2"}], pk=["k"]),
            _table(
                "edges",
                [
                    {"row_id": 101, "left_ref": "A-1", "right_ref": "B-1"},
                    {"row_id": 102, "left_ref": "A-2", "right_ref": "B-2"},
                ],
                pk=["row_id"],
                types={"row_id": "INTEGER"},
            ),
        ]
    )
    proposal = PartialBlueprintProposal(
        target_process="Observed records",
        object_mappings=[
            ObjectMapping(
                object_type="A",
                source_table="a",
                object_id_expression="a.k",
                object_role="reference",
            ),
            ObjectMapping(
                object_type="B",
                source_table="b",
                object_id_expression="b.k",
                object_role="reference",
            ),
        ],
    )
    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(relevant_tables=["a", "b", "edges"])
    )
    return schema, proposal, selection


def test_independent_relation_is_reviewed_without_any_authored_o2o():
    schema, proposal, selection = _fixture()
    work = o2o_decision_work(schema, proposal, selection)
    pair = next(item for item in work["items"] if item["kind"] == "scalar_pair")
    assert proposal.object_to_object_mappings == []
    assert not pair["row_identity_is_referenced_object_identity"]
    source, target = pair["existing_endpoint_candidates"]
    assert source["observed_values"] == ["A-1", "A-2"]
    assert target["observed_values"] == ["B-1", "B-2"]
    assert [item["object_type"] for item in source["objects"]] == ["A"]
    assert [item["object_type"] for item in target["objects"]] == ["B"]
    assert not source["objects"][0]["complete_endpoint_coverage_verified"]
    assert not work["inventory_complete"]


@pytest.mark.parametrize("basis", ["business_meaning_unverified", "no_event_clock"])
def test_unknown_meaning_or_missing_clock_does_not_close_source_relation(basis):
    schema, proposal, selection = _fixture()
    item = o2o_decision_work(schema, proposal, selection)["items"][0]
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id=item["item_id"],
            disposition="excluded",
            basis=basis,
            rationale="Its interpretation remains uncertain",
            evidence_references=["column:edges.left_ref"],
        )
    ]
    assert item["item_id"] in {
        value["item_id"]
        for value in o2o_decision_work(schema, proposal, selection)["items"]
    }


def test_concrete_exclusion_closes_work_but_unresolved_is_reviewed_once():
    schema, proposal, selection = _fixture()
    item = o2o_decision_work(schema, proposal, selection)["items"][0]
    decision = CoverageDecision(
        item_id=item["item_id"],
        disposition="excluded",
        basis="other",
        rationale="Endpoint value ownership remains ambiguous after checking",
        evidence_references=["column:edges.left_ref"],
    )
    proposal.coverage_decisions = [decision]
    assert o2o_decision_work(schema, proposal, selection)["items"] == []
    proposal.coverage_decisions = [
        decision.model_copy(update={"disposition": "unresolved"})
    ]
    assert [
        entry["item_id"]
        for entry in o2o_decision_work(schema, proposal, selection)["items"]
    ] == [item["item_id"]]
    checkpoint = SimpleNamespace(rounds=[])
    need = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    assert need.decision_item_ids == [item["item_id"]]
    checkpoint.rounds.append(
        SimpleNamespace(
            need_ids=[need.need_id], decision_item_ids=need.decision_item_ids
        )
    )
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []


def test_review_is_one_source_batch_and_does_not_repeat_without_new_observations():
    schema, proposal, selection = _fixture()
    checkpoint = SimpleNamespace(rounds=[])
    needs = _o2o_review_needs(schema, proposal, selection, checkpoint)
    assert len(needs) == 1
    assert needs[0].requesting_component == "source_o2o_decision"
    assert needs[0].columns == {"edges": ["left_ref", "right_ref"]}
    assert not needs[0].blocking
    checkpoint.rounds.append(
        SimpleNamespace(
            need_ids=[needs[0].need_id], decision_item_ids=needs[0].decision_item_ids
        )
    )
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []


def test_final_optional_enrichment_cannot_displace_relation_review():
    schema, proposal, selection = _fixture()
    checkpoint = SimpleNamespace(rounds=[])
    needs = _o2o_review_needs(schema, proposal, selection, checkpoint)
    plan = BlueprintPlanningEnvelope(
        plan_id="review",
        input_artifact_signature="sha256:" + "a" * 64,
        partial_blueprint_proposal=proposal,
        evidence_needs=needs,
        rationale="Review the independently inspected pair",
    )
    assert _is_o2o_review_pass(plan)
    completed, audit = _reserve_final_blueprint_finalization(
        plan, round_number=2, maximum_rounds=2
    )
    assert audit is not None
    assert completed.evidence_needs[0].requesting_component == "blueprint_finalization"
    assert completed.evidence_needs[1] == needs[0]
    assert audit["retained_o2o_item_ids"] == needs[0].decision_item_ids
    assert completed.partial_blueprint_proposal == plan.partial_blueprint_proposal
    assert _reserve_final_payload_review(
        completed, schema, selection, checkpoint, round_number=2, maximum_rounds=2
    ) == (completed, None)
    assert _reserve_final_payload_review(
        plan, schema, selection, checkpoint, round_number=2, maximum_rounds=2
    ) == (plan, None)


def test_shared_prefix_without_exact_values_is_not_endpoint_identity_proof():
    schema, proposal, selection = _fixture()
    schema.get_table("a").sample_rows = [{"k": "A-999"}]
    pair = o2o_decision_work(schema, proposal, selection)["items"][0]
    assert pair["existing_endpoint_candidates"][0]["missing_binding"]


def test_only_selected_scope_is_offered_for_relation_decision():
    schema, proposal, selection = _fixture()
    selection.selected_candidate.relevant_tables = ["a", "b"]
    assert o2o_decision_work(schema, proposal, selection)["items"] == []


def test_optional_contract_recovery_preserves_core_without_fake_citations():
    schema, proposal, selection = _fixture()
    catalog = build_schema_evidence_catalog(schema)
    needs = _o2o_review_needs(schema, proposal, selection, SimpleNamespace(rounds=[]))
    plan = BlueprintPlanningEnvelope(
        plan_id="rejected-optional",
        input_artifact_signature="sha256:" + "b" * 64,
        partial_blueprint_proposal=proposal,
        evidence_needs=needs,
        evidence_ids=["column:edges.left_ref", "invented:raw"],
        summary_ids=["invented:summary"],
        rationale="Optional metadata was rejected",
    )
    clean = _core_after_optional_contract_rejection(plan, schema, catalog, [])
    assert clean.partial_blueprint_proposal == proposal
    assert clean.evidence_ids == ["column:edges.left_ref"]
    assert clean.summary_ids == []
    assert clean.evidence_needs == []
    assert plan.evidence_needs == needs  # Original rejection is reproducible.
    assert _o2o_review_needs(
        schema, clean.partial_blueprint_proposal, selection, SimpleNamespace(rounds=[])
    )


def test_global_relation_batch_balances_sources_and_rotates_in_three_calls(monkeypatch):
    from app.agents import o2o_planning

    counts = [14, 11, 9, 9, 9, 9, 6, 1]
    items = [
        {
            "item_id": f"relation:o2o_inventory:{table:02}-{index:02}",
            "source_table": f"source_{table}",
            "source_columns": ["left_ref"],
            "target_columns": ["right_ref"],
        }
        for table, count in enumerate(counts)
        for index in range(count)
    ]
    monkeypatch.setattr(
        o2o_planning, "o2o_decision_work", lambda *args, **kwargs: {"items": items}
    )
    checkpoint = SimpleNamespace(rounds=[])
    observed = []
    sizes = []
    for _ in range(3):
        needs = _o2o_review_needs(None, None, None, checkpoint)
        assert len(needs) == 1
        need = needs[0]
        assert not need.blocking
        if not observed:
            assert need.tables == [f"source_{table}" for table in range(8)]
        assert all(
            columns == ["left_ref", "right_ref"] for columns in need.columns.values()
        )
        assert not set(need.decision_item_ids) & set(observed)
        observed.extend(need.decision_item_ids)
        sizes.append(len(need.decision_item_ids))
        checkpoint.rounds.append(
            SimpleNamespace(
                need_ids=[need.need_id], decision_item_ids=need.decision_item_ids
            )
        )
    assert sizes == [24, 24, 20]
    assert set(observed) == {item["item_id"] for item in items}
    assert _o2o_review_needs(None, None, None, checkpoint) == []


def test_global_relation_batch_preserves_target_columns_and_json_source(monkeypatch):
    from app.agents import o2o_planning

    monkeypatch.setattr(
        o2o_planning,
        "o2o_decision_work",
        lambda *args, **kwargs: {
            "items": [
                {
                    "item_id": "relation:o2o_inventory:key",
                    "source_table": "bridge",
                    "source_columns": ["parent_ref"],
                    "target_table": "parent",
                    "target_columns": ["id"],
                },
                {
                    "item_id": "relation:o2o_inventory:json",
                    "source_table": "stream",
                    "source_columns": [],
                    "target_columns": [],
                    "json_column": "refs",
                },
            ]
        },
    )
    need = _o2o_review_needs(None, None, None, SimpleNamespace(rounds=[]))[0]
    assert need.tables == ["bridge", "parent", "stream"]
    assert need.columns == {
        "bridge": ["parent_ref"],
        "parent": ["id"],
        "stream": ["refs"],
    }


def test_neutral_json_options_are_visible_without_instantiating_mappings():
    import json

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
    work = o2o_decision_work(schema, proposal, selection)
    pair = next(item for item in work["items"] if item["kind"] == "json_family_pair")
    options = pair["neutral_json_co_reference_options"]
    assert options["total_option_count"] == 1
    assert options["source_target_order"] == "serialization_only_not_business_direction"
    option = options["options"][0]
    assert option["mapping_template"]["source_object_type"] == "A"
    assert option["mapping_template"]["target_object_type"] == "B"
    assert (
        option["mapping_template"]["json_relation_source"]["source_table"] == "stream"
    )
    assert option["review_required"]
    assert not option["automatic_mapping_eligible"]
    assert not option["complete_endpoint_coverage_verified"]
    assert proposal.object_to_object_mappings == []


def test_empty_schema_relation_hints_are_context_outside_extraction_facts():
    from app.domain.models import ColumnInfo, TableInfo

    schema, proposal, selection = _fixture()
    schema.tables.extend(
        [
            TableInfo(
                name="entity",
                columns=[ColumnInfo(name="id", data_type="TEXT")],
                primary_key=["id"],
                row_count=0,
            ),
            TableInfo(
                name="membership",
                columns=[
                    ColumnInfo(name="entity_id", data_type="TEXT"),
                    ColumnInfo(name="local_no", data_type="INTEGER"),
                ],
                primary_key=["entity_id", "local_no"],
                row_count=0,
            ),
        ]
    )
    work = o2o_decision_work(schema, proposal, selection)
    context = work["schema_relation_hints"]
    assert context["context_only"]
    assert context["extraction_scope_unchanged"]
    assert not context["factual_relations_established"]
    hint = next(
        h
        for h in context["hints"]
        if h["source_table"] == "membership" and h["target_table"] == "entity"
    )
    assert hint["empty_schema_context"]
    assert all(item["source_table"] != "membership" for item in work["items"])
    assert not {"entity", "membership"} & {
        obj.source_table for obj in proposal.object_mappings
    }


def test_authored_json_relation_source_is_retained_in_o2o_inventory_scope(monkeypatch):
    from app.domain.models import ObjectObjectMapping
    from app.validation import o2o_inventory_state

    schema, proposal, selection = _fixture()
    selection.selected_candidate.relevant_tables = ["a", "b"]
    proposal.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="A",
            target_object_type="B",
            source_object_id_expression="edges.left_ref",
            target_object_id_expression="edges.left_ref",
            qualifier="observed_co_reference",
            relation_type="observed_co_reference",
            semantic_basis="source_reference",
            json_relation_source={
                "source_table": "edges",
                "json_column": "left_ref",
                "array_path": "$",
                "source_prefix": "A-",
                "target_prefix": "B-",
                "evidence_references": ["column:edges.left_ref"],
            },
        )
    ]
    seen = []

    def inventory(schema, *, scope_tables=None):
        seen.append(set(scope_tables or []))
        return {"items": [], "complete": False}

    monkeypatch.setattr(
        o2o_inventory_state, "current_o2o_candidate_inventory", inventory
    )
    work = o2o_decision_work(schema, proposal, selection)
    assert {"a", "b", "edges"} in seen
    assert work["items"] == []


def test_mixed_review_audit_does_not_close_ordinary_relation_work():
    from app.evidence.agent3_loop import _o2o_review_attempted_items

    checkpoint = SimpleNamespace(
        rounds=[
            SimpleNamespace(
                need_ids=["clock", "o2o-review-new"],
                request_ids=["query"],
                decision_item_ids=["relation:ordinary", "relation:controller"],
            )
        ],
        investigation_summary={
            "o2o_review_batches": {"o2o-review-new": ["relation:controller"]}
        },
    )
    assert _o2o_review_attempted_items(checkpoint) == {"relation:controller"}
    restored = SimpleNamespace(
        rounds=checkpoint.rounds,
        investigation_summary=dict(checkpoint.investigation_summary),
    )
    assert _o2o_review_attempted_items(restored) == {"relation:controller"}
    legacy = SimpleNamespace(
        rounds=[
            SimpleNamespace(
                need_ids=["o2o-review-old"],
                request_ids=[],
                decision_item_ids=["relation:old"],
            )
        ]
    )
    assert _o2o_review_attempted_items(legacy) == {"relation:old"}


def test_explicit_three_questions_and_blocking_decisions_keep_priority():
    from test_agent3_evidence_loop import _need

    from app.evidence.agent3_loop import _bounded_decision_batch, _piggyback_o2o_needs

    schema, proposal, selection = _fixture()
    needs = [_need(need_id=f"model-{index}") for index in range(3)]
    assert (
        _piggyback_o2o_needs(
            needs, schema, proposal, selection, SimpleNamespace(rounds=[])
        )
        is needs
    )
    optional = needs[0].model_copy(
        update={
            "blocking": False,
            "decision_item_ids": [f"attribute:optional.{index}" for index in range(24)],
        }
    )
    blocking = needs[1].model_copy(
        update={"decision_item_ids": [f"event:required.{index}" for index in range(24)]}
    )
    batches = _bounded_decision_batch([optional, blocking])
    assert batches[1].decision_item_ids == blocking.decision_item_ids
    assert batches[0].decision_item_ids == []


def test_ordinary_two_queries_and_o2o_share_one_bounded_revision(
    agent3_evidence_fixture, tmp_path
):
    import json
    import sqlite3

    from test_agent3_evidence_loop import (
        _coordinator,
        _executable,
        _need,
        _partial,
        _policy,
    )

    from app.agents import BlueprintAgent
    from app.agents.blueprint_delta import BlueprintDraft
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.agent3_loop import _o2o_review_attempted_items
    from app.evidence.models import EvidenceLoopCheckpoint, EvidenceQuestionType
    from app.llm.providers import MockProvider

    manager, source, _, _, selection = agent3_evidence_fixture
    with sqlite3.connect(source) as connection:
        connection.executescript(
            "CREATE TABLE links (row_id INTEGER PRIMARY KEY, "
            "parent_id INTEGER, child_id INTEGER); "
            "INSERT INTO links VALUES (100,1,2);"
        )
    schema = manager.inspect_schema_discovery("blueprint_fixture")
    selection.selected_candidate.relevant_tables.append("links")
    catalog = build_schema_evidence_catalog(schema)
    needs = [
        _need(need_id="clock").model_copy(update={"blocking": False}),
        _need(EvidenceQuestionType.VALUE_DISTRIBUTION, need_id="state").model_copy(
            update={"blocking": False}
        ),
    ]
    plan = (
        BlueprintDraft(
            partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(
                _executable(_partial())
            ),
            finalize=True,
            rationale="Existing grounded core",
        )
        .to_envelope(artifact_signature(selection))
        .model_copy(update={"evidence_needs": needs})
    )

    class Provider(MockProvider):
        def generate(self, request):
            payload = json.loads(request.prompt.split("Input artifact JSON:\n", 1)[1])
            assert len(payload["o2o_decision_work"]["items"]) == 1
            items = payload["new_evidence_bundle"]["items"]
            assert len(items) == 2
            self.responses = [
                json.dumps(
                    {
                        "evidence_ids": [item["evidence_id"] for item in items],
                        "summary_ids": [item["summary_id"] for item in items],
                        "finalize": True,
                        "rationale": "No unsupported relation is invented",
                    }
                )
            ]
            return super().generate(request)

    provider = Provider()
    coordinator = _coordinator(manager, source, tmp_path)
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=BlueprintAgent(provider, execution_mode="llm"),
        policy=_policy(
            max_rounds_per_stage=1, max_rounds_per_run=1, soft_max_total_cost_usd=None
        ),
        run_id="mixed",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "mixed-run",
    )
    assert len(provider.requests) == 1
    assert result.checkpoint.budget_ledger.consumed.queries == 2
    assert result.checkpoint.budget_ledger.consumed.provider_calls == 1
    round = result.checkpoint.rounds[0]
    assert len(round.need_ids) == 3
    assert len(round.request_ids) == 2
    assert len(round.decision_item_ids) <= 24
    oo_ids = _o2o_review_attempted_items(result.checkpoint)
    assert len(oo_ids) == 1
    saved = EvidenceLoopCheckpoint.from_json_file(
        tmp_path / "mixed-run/evidence/agent_3/checkpoint.json"
    )
    assert _o2o_review_attempted_items(saved) == oo_ids
    remaining = _o2o_review_needs(
        schema, result.planning_envelope.partial_blueprint_proposal, selection, saved
    )
    assert not oo_ids & {
        item_id for need in remaining for item_id in need.decision_item_ids
    }
    assert (
        _o2o_review_needs(
            schema,
            result.planning_envelope.partial_blueprint_proposal,
            selection,
            saved,
            ready_only=True,
        )
        == []
    )


def test_automatic_third_probe_remains_in_full_ledger(monkeypatch, tmp_path):
    from test_agent3_evidence_loop import _coordinator, _need, _policy

    from app.evidence.agent3_loop import _new_checkpoint
    from app.evidence.models import EvidenceQuestionType
    from app.validation import coverage_evidence
    from app.validation.semantic_coverage import source_coverage

    schema, proposal, selection = _fixture()
    core = [
        _need(
            EvidenceQuestionType.VALUE_DISTRIBUTION, need_id=f"coverage-test-{index}"
        ).model_copy(
            update={
                "tables": [table],
                "columns": {table: [column]},
                "blocking": False,
                "decision_item_ids": [f"attribute:{table}.{column}"],
            }
        )
        for index, (table, column) in enumerate(
            [("a", "k"), ("b", "k"), ("edges", "row_id")]
        )
    ]
    monkeypatch.setattr(
        coverage_evidence, "coverage_evidence_needs", lambda *args, **kwargs: core
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="automatic",
        input_artifact_signature="sha256:" + "a" * 64,
        partial_blueprint_proposal=proposal,
        rationale="Source work remains pending",
    )
    policy = _policy(soft_max_total_cost_usd=None)
    checkpoint = _new_checkpoint(
        policy, plan, run_id="automatic", initial_budget_ledger=None
    )
    coordinator = _coordinator(None, tmp_path / "source.sqlite", tmp_path)
    seeded = coordinator._coverage_plan(
        plan,
        schema,
        build_schema_evidence_catalog(schema),
        selection,
        checkpoint,
        policy,
        SimpleNamespace(execution_mode="llm"),
        "automatic",
        "fixture",
        "sha256:" + "b" * 64,
    )
    assert len(seeded.evidence_needs) == 3
    assert [need.need_id for need in seeded.evidence_needs[:2]] == [
        need.need_id for need in core[:2]
    ]
    assert seeded.evidence_needs[2].requesting_component == "source_o2o_decision"
    assert sum(len(need.decision_item_ids) for need in seeded.evidence_needs) <= 24
    assert core[2].decision_item_ids[0] in {
        item["item_id"]
        for item in source_coverage(schema, proposal, selection)["items"]
    }
    assert plan.partial_blueprint_proposal == seeded.partial_blueprint_proposal


def test_large_schema_hint_appendix_discloses_table_context_budget():
    from app.agents.o2o_planning import _schema_relationship_context

    schema = SchemaContext(
        tables=[
            _table(f"x_{index}", [{"id": index}], pk=["id"], types={"id": "INTEGER"})
            for index in range(45)
        ]
    )
    context = _schema_relationship_context(schema)
    names = {
        hint[key]
        for hint in context["hints"]
        for key in ("source_table", "target_table")
    }
    assert len(names) <= context["maximum_context_tables"] == 30
    assert context["returned_context_table_count"] == len(names)
    assert context["returned_hint_count"] <= 80
    assert (
        context["returned_hint_count"] + context["truncated_hint_count"]
        == context["total_hint_count"]
    )
    assert context["context_only"]
    assert not context["factual_relations_established"]
