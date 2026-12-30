"""Regression: source findings must reach repair and survive through export."""

import sqlite3
from types import SimpleNamespace

import pytest

from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    ProcessCandidate,
    ProcessCandidateList,
    RepairPlan,
    TimeContract,
)
from app.domain.source_identity import source_key_expression
from app.llm.providers import MockProvider
from app.validation.repair_coordinator import evaluate_repair_quality_gate
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


@pytest.mark.parametrize("component_patch", [False, True])
def test_source_finding_reaches_workflow_repair_and_export(tmp_path, component_patch):
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema, selection)
    missing = blueprint.attribute_mappings.pop(0).model_copy(
        update={
            "temporal_kind": "static",
            "semantic_role": "descriptive_property",
            "temporal_behavior": "stable",
            "scope_rationale": "Source customer label",
        }
    )
    original_count = len(blueprint.attribute_mappings)
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.blueprint_agent = SimpleNamespace(last_trace=None, run=lambda *_: blueprint)
    runner._configure_blueprint_agent = lambda *_: None
    runner._configure_hybrid_blueprint_repair_agent = lambda *_: None
    calls = []

    def propose(_schema, _selection, _blueprint, issues):
        from app.evidence.signatures import stable_signature

        codes = {i.code for i in issues}
        calls.append(codes)
        assert "semantic_attribute_unaccounted" in codes
        return RepairPlan.model_validate(
            {
                "target_artifact": "extraction_blueprint",
                "reason": "Restore supplied source fact",
                "triggering_issue_ids": [i.issue_id for i in issues],
                "operations": [
                    (
                        {
                            "operation": "revise_blueprint_components",
                            "before_signature": stable_signature(
                                _blueprint.model_dump(mode="json")
                            ),
                            "evidence_ids": ["column:orders.order_id"],
                            "reason": "Restore a source-backed component",
                            "additions": [
                                {
                                    "kind": "attribute",
                                    "value": missing.model_dump(mode="json"),
                                }
                            ],
                        }
                        if component_patch
                        else {
                            "operation": "add_attribute_mapping",
                            "mapping": missing.model_dump(),
                            "reason": "Source-backed regression patch",
                        }
                    ),
                    *[
                        {
                            "operation": "accept_warning",
                            "issue_id": i.issue_id,
                            "rationale": "Other semantics remain for review",
                        }
                        for i in issues
                        if i.code != "semantic_attribute_unaccounted"
                    ],
                ],
            }
        )

    runner.validation_repair_agent.run_hybrid_blueprint_repair = propose
    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=True,
            blueprint_repair_strategy="hybrid",
            max_repair_attempts=2,
            enable_post_sql_repair=False,
            enable_evidence=False,
            run_id="coverage-attribute",
        )
    )
    assert calls, "The workflow silently filtered the new coverage issue."
    assert state.status == "completed", state.validation_report
    restored = state.extraction_blueprint
    mappings = restored.attribute_mappings
    assert len(mappings) == original_count + 1
    assert missing in mappings
    attempt = state.repair_history.attempts[-1]
    assert attempt.patch_applied and attempt.quality_gate_passed
    if any(
        op.get("operation") == "accept_warning" for op in attempt.operations_applied
    ):
        assert attempt.human_review_required  # accepted warnings are not resolved
    # Dispatch may now omit non-actionable advisories from the patch task. They
    # must remain visible instead of being accepted just to satisfy a repair plan.
    assert any(
        issue.severity == "warning" for issue in state.validation_report.all_issues
    )
    path = tmp_path / "runs" / "coverage-attribute" / "ocel" / "ocel2.sqlite"
    with sqlite3.connect(path) as c:
        assert (
            c.execute(
                "SELECT COUNT(*) FROM object_Customer WHERE customer_name IS NOT NULL"
            ).fetchone()[0]
            > 0
        )


@pytest.mark.parametrize("enable_repair", [False, True])
def test_literal_fk_finding_is_restored_before_repair_and_export(
    tmp_path, enable_repair
):
    """Source endpoints are restored without claiming the missing business role."""
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema, selection)
    missing = blueprint.object_to_object_mappings.pop(2)
    # Keep the control executable even when repair is disabled; this test targets
    # the missing relation, not the mock blueprint's legacy event-key omissions.
    for event in blueprint.event_mappings:
        event.event_source_key_expression = source_key_expression(
            event.source_table, schema.get_table(event.source_table).primary_key
        )
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.blueprint_agent = SimpleNamespace(last_trace=None, run=lambda *_: blueprint)
    runner._configure_blueprint_agent = lambda *_: None

    def unexpected_hybrid(*_args, **_kwargs):
        pytest.fail("Literal FK coverage does not require an LLM business predicate.")

    runner.validation_repair_agent.run_hybrid_blueprint_repair = unexpected_hybrid
    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=enable_repair,
            blueprint_repair_strategy="deterministic_only",
            enable_post_sql_repair=False,
            enable_evidence=False,
            run_id="coverage-literal-relation",
        )
    )
    assert state.status == "completed", state.failure_reason
    mappings = state.extraction_blueprint.object_to_object_mappings
    restored = [
        m
        for m in mappings
        if m.source_object_type == missing.source_object_type
        and m.target_object_type == missing.target_object_type
    ]
    assert len(restored) == 1
    relation = restored[0]
    assert relation.source_object_id_expression == missing.source_object_id_expression
    assert relation.target_object_id_expression == missing.target_object_id_expression
    assert relation.relation_type.startswith("reference_via_product_id_")
    assert "Only the literal source-field role is established" in (
        relation.relation_description
    )
    assert missing not in mappings
    assert all(m.relation_type != "specifies_product" for m in mappings)
    from app.validation.semantic_coverage import source_coverage

    restored_item_id = "relation:order_items.product_id->products.product_id"
    coverage = source_coverage(schema, state.extraction_blueprint, selection)
    restored_item = next(
        item for item in coverage["items"] if item["item_id"] == restored_item_id
    )
    assert restored_item["status"] == "mapped"
    assert restored_item["representation"] == "direct_o2o"
    # A restored FK does not settle every newly discovered scalar pair in the
    # independent ledger. Their honest unresolved warnings must remain visible.
    assert all(
        restored_item_id not in issue.observed.get("unresolved_item_ids", [])
        for issue in state.validation_report.all_issues
        if issue.code == "semantic_relation_unaccounted"
    )
    path = tmp_path / "runs" / "coverage-literal-relation" / "ocel" / "ocel2.sqlite"
    with sqlite3.connect(path) as c:
        pairs = c.execute(
            "SELECT ocel_source_id, ocel_target_id FROM object_object "
            "WHERE ocel_qualifier = ?",
            (relation.relation_type,),
        ).fetchall()
        assert len(pairs) == len(set(pairs))
        source = DatasetManager().execute_readonly_query_all(
            "mock_order_to_cash",
            "SELECT CAST(order_item_id AS TEXT) AS source_id, "
            "CAST(product_id AS TEXT) AS target_id FROM order_items "
            "WHERE product_id IS NOT NULL",
        )
        assert set(pairs) == {(r["source_id"], r["target_id"]) for r in source.rows}


def test_composite_identity_preserves_delimiters_types_nulls_and_close_reals():
    key = source_key_expression("samples", ["a", "b"])
    values = [
        ("a:b", "c"),
        ("a", "b:c"),
        (None, ""),
        ("", None),
        (1, "x"),
        ("1", "x"),
        (b"1", "x"),
        (1.0000000000000002, "x"),
        (1.0000000000000004, "x"),
        ("é\x00", "x"),
    ]
    with sqlite3.connect(":memory:") as c:
        c.execute("CREATE TABLE samples(a, b, PRIMARY KEY(a,b))")
        c.executemany("INSERT INTO samples VALUES (?,?)", values)
        keys = [r[0] for r in c.execute("SELECT " + key + " FROM samples")]
    assert len(set(keys)) == len(values)
    assert all(k is not None for k in keys)


def test_coverage_gate_rejects_exclusion_without_source_gain():
    from app.domain.models import ValidationIssue

    before = ValidationIssue(
        issue_id="coverage",
        code="semantic_attribute_unaccounted",
        category="blueprint_consistency_validation",
        severity="warning",
        message="Missing source",
        observed={"mapped_item_ids": ["a"], "unresolved_item_ids": ["b", "c"]},
    )
    excluded = before.model_copy(
        update={"observed": {"mapped_item_ids": ["a"], "unresolved_item_ids": ["c"]}}
    )
    added = before.model_copy(
        update={
            "observed": {"mapped_item_ids": ["a", "b"], "unresolved_item_ids": ["c"]}
        }
    )
    assert not evaluate_repair_quality_gate(
        validation_before=[before],
        validation_after=[excluded],
        triggering_issue_ids={"coverage"},
    ).passed
    assert evaluate_repair_quality_gate(
        validation_before=[before],
        validation_after=[added],
        triggering_issue_ids={"coverage"},
    ).passed


def test_composite_event_and_primary_e2o_repair_survive_full_workflow(tmp_path):
    dataset = tmp_path / "datasets" / "evidence_case"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text(
        "id: evidence_case\nname: Evidence regression\nversion: '1'\n"
        "description: Generic test fixture\ndatabase: source.sqlite\n"
    )
    with sqlite3.connect(dataset / "source.sqlite") as c:
        c.executescript(
            "CREATE TABLE cases(id TEXT PRIMARY KEY);"
            "CREATE TABLE records(case_id TEXT REFERENCES cases(id), slot TEXT, "
            "created_at TEXT, observed_at TEXT, PRIMARY KEY(case_id,slot));"
            "INSERT INTO cases VALUES ('a:b'),('a');"
            "INSERT INTO records VALUES "
            "('a:b','c','2026-01-01T00:00:00Z','2026-01-02T00:00:00Z'),"
            "('a','b:c','2026-01-01T00:00:00Z','2026-01-02T00:00:00Z');"
        )
    manager = DatasetManager(datasets_root=dataset.parent)
    schema = manager.inspect_schema("evidence_case")
    path = next(
        p
        for p in build_schema_evidence_catalog(schema).path_candidates
        if p.source_table == "records" and p.target_table == "cases"
    )
    key = source_key_expression("records", ["case_id", "slot"])
    contract = TimeContract(
        encoding="iso8601", timezone="UTC", justification="UTC source strings"
    )
    created = EventMapping(
        event_type="Created",
        activity_label="Created",
        source_table="records",
        event_id_expression="'created:' || (" + key + ")",
        event_source_key_expression=key,
        timestamp_expression="records.created_at",
        time_contract=contract,
    )

    def link(event, obj):
        return EventObjectMapping(
            event_type=event,
            object_type=obj,
            object_id_expression="'record:' || (" + key + ")"
            if obj == "Record"
            else "records.case_id",
            qualifier="primary" if obj == "Record" else "context",
            qualifier_kind="object_role",
            role_namespace_version="1.0",
            role_key="primary" if obj == "Record" else "context",
            path_candidate_id=None if obj == "Record" else path.evidence_id,
        )

    blueprint = ExtractionBlueprint(
        target_process="Observation lifecycle",
        extraction_scope="Records and their cases",
        object_mappings=[
            ObjectMapping(
                object_type="Case",
                source_table="cases",
                object_id_expression="cases.id",
                object_role="primary",
            ),
            ObjectMapping(
                object_type="Record",
                source_table="records",
                object_id_expression="'record:' || (" + key + ")",
                object_role="participating",
            ),
        ],
        event_mappings=[created],
        event_to_object_mappings=[link("Created", "Record")],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    candidate = ProcessCandidate(
        name="Observation lifecycle",
        description="Recorded observations per case",
        relevant_tables=["cases", "records"],
        main_object_types=["Case", "Record"],
        possible_event_types=["Created", "Observed"],
        confidence=1,
        event_hints=[
            {
                "event_type": "Observed",
                "source_table": "records",
                "timestamp_column": "observed_at",
                "confidence": 1,
                "rationale": "Recorded observation time",
            }
        ],
    )
    observed = created.model_copy(
        update={
            "event_type": "Observed",
            "activity_label": "Observed",
            "event_id_expression": "'observed:' || (" + key + ")",
            "timestamp_expression": "records.observed_at",
        }
    )
    runner = WorkflowRunner(dataset_manager=manager, output_root=tmp_path / "runs")
    runner.candidate_process_agent = SimpleNamespace(
        last_trace=None,
        run=lambda *a, **k: ProcessCandidateList(candidates=[candidate]),
    )
    runner.blueprint_agent = SimpleNamespace(
        last_trace=None, run=lambda *a, **k: blueprint
    )
    runner._configure_candidate_process_agent = lambda *_: None
    runner._configure_blueprint_agent = lambda *_: None
    runner._configure_hybrid_blueprint_repair_agent = lambda *_: None
    seen = []

    def propose(_schema, _selection, _blueprint, issues):
        seen.extend(i.code for i in issues)
        addressed = {
            "candidate_event_missing_in_blueprint",
            "primary_object_reachable_e2o_missing",
        }
        return RepairPlan.model_validate(
            {
                "target_artifact": "extraction_blueprint",
                "reason": "Restore supported mappings",
                "triggering_issue_ids": [i.issue_id for i in issues],
                "operations": [
                    {
                        "operation": "add_event_mapping",
                        "mapping": observed.model_dump(),
                        "reason": "Recorded timestamp and complete key",
                    },
                    {
                        "operation": "add_e2o_mapping",
                        "mapping": link("Observed", "Record").model_dump(),
                        "reason": "Source record",
                    },
                    {
                        "operation": "add_e2o_mapping",
                        "mapping": link("Created", "Case").model_dump(),
                        "reason": "Explicit case foreign key",
                    },
                    *[
                        {
                            "operation": "accept_warning",
                            "issue_id": i.issue_id,
                            "rationale": "Remaining source scope needs review",
                        }
                        for i in issues
                        if i.code not in addressed
                    ],
                ],
            }
        )

    runner.validation_repair_agent.run_hybrid_blueprint_repair = propose
    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="evidence_case",
            human_in_the_loop=False,
            enable_repair=True,
            blueprint_repair_strategy="hybrid",
            max_repair_attempts=1,
            enable_post_sql_repair=False,
            enable_candidate_repair=False,
            enable_evidence=False,
            run_id="composite",
        )
    )
    assert "primary_object_reachable_e2o_missing" in seen
    assert "candidate_event_missing_in_blueprint" in seen
    assert state.status == "completed", state.validation_report
    assert state.repair_history.attempts[0].patch_applied
    with sqlite3.connect(tmp_path / "runs/composite/ocel/ocel2.sqlite") as c:
        assert (
            c.execute(
                "SELECT count(*) FROM event WHERE ocel_type='Observed'"
            ).fetchone()[0]
            == 2
        )
        assert (
            c.execute(
                "SELECT count(*) FROM event_object r "
                "JOIN event e ON e.ocel_id=r.ocel_event_id "
                "JOIN object o ON o.ocel_id=r.ocel_object_id "
                "WHERE e.ocel_type='Created' AND o.ocel_type='Case'"
            ).fetchone()[0]
            == 2
        )
