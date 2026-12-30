import json
import sqlite3
from types import SimpleNamespace

from test_context_contracts import inputs

from app.agents.sql_generation import (
    _event_attributes_sql,
    _event_object_relations_sql,
    _event_row_audits,
    _events_sql,
    _object_attributes_sql,
    _object_object_relations_sql,
    _objects_sql,
)
from app.domain.models import (
    AttributeMapping,
    EventObjectMapping,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ObjectObjectMapping,
    RepairPlan,
    SQLGenerationResult,
    TimeContract,
)
from app.evidence.models import EvidencePolicy
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.evidence_resolution import EvidenceResolutionRouter
from app.validation.sql_preview import SQLPreviewExecutor
from app.validation.time_consistency import inconsistent_time_contracts
from app.validation.validators import BlueprintConsistencyValidator
from app.workflow.runner import WorkflowRunner


def test_review_format_retry_is_bounded_and_audited(tmp_path):
    from app.llm.types import LLMResponse
    from app.workflow.recovery import ReviewAgent, _request_review_with_audit

    class Provider:
        calls = 0

        def generate(self, request):
            self.calls += 1
            content = (
                "Explanation before invalid JSON"
                if self.calls == 1
                else json.dumps(
                    {
                        "changes": [],
                        "explanation": "Missing semantic information",
                        "evidence_ids": [],
                    }
                )
            )
            return LLMResponse(content=content)

    provider = Provider()
    agent = ReviewAgent(provider)
    runner = SimpleNamespace(_run_dir=lambda _: tmp_path)
    proposal = _request_review_with_audit(runner, "test", agent, {"feedback": ""})
    assert proposal is not None and provider.calls == 2
    audit = json.loads(next((tmp_path / "review/requests").glob("*.json")).read_text())
    assert audit["trace"]["provider_attempt_count"] == 2
    assert audit["trace"]["parsing_success"]
    assert audit["trace"]["validation_errors"]


def test_autonomous_recovery_diagnoses_saved_failure_and_exports(tmp_path, monkeypatch):
    from test_recovery_jobs import stopped_run

    from app.llm.types import LLMResponse
    from app.workflow.schemas import RecoveryRequest

    runner, parent = stopped_run(tmp_path)
    event = parent.extraction_blueprint.event_mappings[0]
    original_expression = event.timestamp_expression
    event.timestamp_expression = "missing.clock"
    parent.failure_reason = (
        "SQL preview compilation error: no such column missing.clock"
    )
    parent.sql_preview_report = {
        "rounds": [{"issues": [{"code": "sql_preview_compilation_error"}]}]
    }
    path = tmp_path / "runs/parent/workflow_state.json"
    parent.to_json_file(path)
    original_parent = path.read_bytes()

    class Provider:
        calls = 0

        def generate(self, request):
            self.calls += 1
            assert "missing.clock" in request.prompt
            assert "sql_preview_report" in request.prompt
            assert "sql_generation_result" in request.prompt
            assert "Diagnose the saved technical failure" in request.prompt
            return LLMResponse(
                content=json.dumps(
                    {
                        "changes": [
                            {
                                "event_type": event.event_type,
                                "changes": {
                                    "timestamp_expression": original_expression
                                },
                                "evidence_ids": ["column:" + original_expression],
                                "reason": "Restore the source timestamp column",
                            }
                        ],
                        "explanation": "Correct invalid column binding",
                        "evidence_ids": [],
                    }
                )
            )

    provider = Provider()
    monkeypatch.setattr(runner, "_create_agent_3_llm_provider", lambda *_: provider)
    child = runner.recover_run(
        "parent",
        RecoveryRequest(
            acknowledge_new_attempt=True,
            auto_diagnose=True,
        ),
    )
    assert child.status == "completed", child.failure_reason
    assert provider.calls == 1
    assert not child.human_reviewed
    assert path.read_bytes() == original_parent
    assert (tmp_path / "runs" / child.run_id / "ocel/ocel2.sqlite").is_file()
    audit = json.loads((tmp_path / "runs" / child.run_id / "recovery.json").read_text())
    assert audit["proposal_application"] == "autonomous"
    assert any(t.agent_name == "review_proposal" for t in child.agent_traces)


def fixture_blueprint():
    schema, _, bp = inputs()
    event = bp.event_mappings[0].model_copy(deep=True)
    event.source_table = "observations"
    event.event_id_expression = "'e:' || observations.id"
    event.event_source_key_expression = "observations.id"
    event.timestamp_expression = "clocks.time"
    event.time_contract = None
    event.where_condition = "clocks.time IS NOT NULL"
    event.activity_expression = None
    bp.event_to_object_mappings = []
    bp.object_to_object_mappings = []
    bp.attribute_mappings = []
    bp.event_mappings = [event]
    bp.object_mappings = [
        ObjectMapping(
            object_type="Observation",
            source_table="observations",
            object_id_expression="observations.id",
        ),
        ObjectMapping(
            object_type="Clock's",
            source_table="clocks",
            object_id_expression="clocks.id",
        ),
    ]
    bp.join_paths = [
        JoinPath(
            name="clock",
            base_table="observations",
            joins=[
                JoinStep(
                    table="clocks",
                    condition="observations.clock_id = clocks.id",
                    join_type="left",
                ),
            ],
        )
    ]
    bp.event_to_object_mappings = [
        EventObjectMapping(
            event_type=event.event_type,
            object_type="Observation",
            object_id_expression="observations.id",
            qualifier="source",
        ),
        EventObjectMapping(
            event_type=event.event_type,
            object_type="Clock's",
            object_id_expression="observations.clock_id",
            qualifier="clock",
        ),
    ]
    bp.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="Observation",
            target_object_type="Clock's",
            source_object_id_expression="observations.id",
            target_object_id_expression="observations.clock_id",
            qualifier="clock",
        )
    ]
    bp.attribute_mappings = [
        AttributeMapping(
            target_scope="event",
            target_type=event.event_type,
            attribute_name="value",
            source_expression="observations.value",
        ),
        AttributeMapping(
            target_scope="object",
            target_type="Observation",
            attribute_name="value",
            source_expression="observations.value",
        ),
    ]
    bp.event_identity_rules = []
    return schema, bp


def source_db():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE observations(id INTEGER PRIMARY KEY, clock_id INTEGER, value REAL);
        CREATE TABLE clocks(id INTEGER PRIMARY KEY, time TEXT);
        INSERT INTO clocks VALUES (1, '2026-01-01T00:00:00Z'),
            (2, '2026-01-01T00:00:01Z');
        INSERT INTO observations VALUES (1,1,4.5), (2,2,5.5), (3,NULL,6.5);
    """)
    return db


def test_namespaces_preserve_all_relations_attributes_nulls_and_source_keys():
    schema, bp = fixture_blueprint()
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Observed collision",
        operations=[
            {"operation": "namespace_object_ids", "reason": "Cross-type collision"},
        ],
    )
    repaired, _ = apply_blueprint_repair_plan(bp, plan)
    assert all(m.namespace_id for m in repaired.object_mappings)
    assert not any(m.namespace_id for m in bp.object_mappings)
    assert apply_blueprint_repair_plan(repaired, plan)[0] == repaired
    with source_db() as db:
        old = db.execute(_objects_sql(bp)).fetchall()
        objects = db.execute(_objects_sql(repaired)).fetchall()
        ids = {r["object_id"] for r in objects}
        assert len(objects) == len(old) == len(ids) == 5
        assert [r["source_pk"] for r in objects] == [r["source_pk"] for r in old]
        e2o = db.execute(_event_object_relations_sql(repaired)).fetchall()
        assert len(e2o) == 4
        assert all(r["object_id"] in ids for r in e2o)
        o2o_sql, _ = _object_object_relations_sql(schema, repaired)
        o2o = db.execute(o2o_sql).fetchall()
        assert len(o2o) == 2  # NULL foreign key remains absent, not a prefixed fake ID.
        assert all(r["object_id_1"] in ids and r["object_id_2"] in ids for r in o2o)
        attrs = db.execute(_object_attributes_sql(repaired)).fetchall()
        assert len(attrs) == 3 and all(r["object_id"] in ids for r in attrs)
        assert attrs[0]["attribute_value"] == 4.5


def test_timestamp_binding_applies_to_events_relations_attributes_and_row_audit():
    schema, bp = fixture_blueprint()
    with source_db() as db:
        events = db.execute(_events_sql(schema, bp)).fetchall()
        assert len(events) == 2
        assert events[1]["timestamp"] == "2026-01-01T00:00:01Z"
        assert len(db.execute(_event_object_relations_sql(bp)).fetchall()) == 4
        assert len(db.execute(_event_attributes_sql(bp)).fetchall()) == 2
        audit = db.execute(_event_row_audits(bp)[0]["sql"]).fetchone()
        assert audit["source_rows"] == 3 and audit["produced_rows"] == 2
    bp.join_paths = []
    issues = BlueprintConsistencyValidator().validate(schema, bp)
    binding = next(i for i in issues if i.code == "value_expression_join_unresolved")
    route = EvidenceResolutionRouter().route_issue(
        binding, schema_context=schema, blueprint=bp
    )
    assert route.automatic and route.action == "targeted_llm_repair"


def test_first_and_last_clock_lookups_keep_distinct_roles():
    schema, bp = fixture_blueprint()
    event = bp.event_mappings[0]
    event.where_condition = None
    bp.event_to_object_mappings = []
    bp.attribute_mappings = []
    first = event.model_copy(
        update={
            "event_type": "First",
            "timestamp_expression": "(SELECT time FROM clocks "
            "WHERE clocks.id = observations.id)",
        }
    )
    last = event.model_copy(
        update={
            "event_type": "Last",
            "event_id_expression": "'last:' || observations.id",
            "timestamp_expression": "(SELECT time FROM clocks "
            "WHERE clocks.id = observations.clock_id)",
        }
    )
    bp.event_mappings = [first, last]
    bp.join_paths = []
    with source_db() as db:
        db.execute("UPDATE observations SET clock_id = 2 WHERE id = 1")
        rows = db.execute(_events_sql(schema, bp)).fetchall()
        values = {(r["event_type"], r["source_pk"]): r["timestamp"] for r in rows}
        assert values["First", "1"] != values["Last", "1"]


def test_missing_column_is_repairable_compilation_error_not_budget_gate():
    runner = WorkflowRunner()
    schema = runner.dataset_manager.inspect_schema("mock_order_to_cash")
    result = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            "SELECT missing.time AS event_id FROM orders",
        ],
    )
    report = SQLPreviewExecutor(runner.dataset_manager).run(
        "mock_order_to_cash",
        schema,
        result,
        EvidencePolicy(enabled=True, sql_preview_enabled=True),
    )
    issue = report.issues[0]
    assert issue.code == "sql_preview_compilation_error"
    assert "no such column" in issue.observed["reason"]
    assert EvidenceResolutionRouter().route_issue(issue).automatic


def test_preview_autonomously_repairs_bad_column_with_diagnostics(monkeypatch):
    from app.domain.models import RepairHistory
    from app.evidence.signatures import stable_signature

    schema, selection, bp = inputs()
    good_event = bp.event_mappings[0].model_copy(deep=True)
    bp.event_mappings[0].timestamp_expression = "orders.missing_clock"
    runner = WorkflowRunner()
    bad_sql = runner.sql_generation_agent.run(schema, bp)
    calls = []

    def propose(schema, selection, blueprint, issues, diagnostic_context):
        calls.append(issues)
        assert "orders.missing_clock" in json.dumps(diagnostic_context)
        assert "sql" in diagnostic_context and "preview" in diagnostic_context
        return RepairPlan(
            target_artifact="extraction_blueprint",
            reason="Restore source clock",
            triggering_issue_ids=[i.issue_id for i in issues],
            operations=[
                {
                    "operation": "revise_blueprint_components",
                    "before_signature": stable_signature(
                        blueprint.model_dump(mode="json")
                    ),
                    "evidence_ids": ["column:" + good_event.timestamp_expression],
                    "reason": "Restore the grounded clock column",
                    "replacements": [
                        {
                            "component_key": "event:" + good_event.event_type,
                            "value": good_event.model_dump(mode="json"),
                        }
                    ],
                }
            ],
        )

    monkeypatch.setattr(
        runner.validation_repair_agent, "run_hybrid_blueprint_repair", propose
    )
    history = RepairHistory()
    repaired, _, report, _ = runner._run_sql_preview_stage(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=bp,
        sql_generation_result=bad_sql,
        dataset_id="mock_order_to_cash",
        policy=EvidencePolicy(enabled=True, sql_preview_enabled=True),
        fanout_ratio_threshold=10,
        blueprint_repair_history=history,
        agent_traces=[],
        llm_repair_allowed=True,
    )
    assert len(calls) == 1 and report.recompile_count == 1
    assert repaired.event_mappings[0] == good_event
    assert history.attempts[0].success
    assert history.attempts[0].repair_strategy == "targeted_llm_patch"
    assert not any(i.blocking for i in report.rounds[-1].issues)

    # Disabling LLM repair must not silently invoke the agent or bypass the gate.
    calls.clear()
    unchanged, _, report, _ = runner._run_sql_preview_stage(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=bp,
        sql_generation_result=bad_sql,
        dataset_id="mock_order_to_cash",
        policy=EvidencePolicy(enabled=True, sql_preview_enabled=True),
        fanout_ratio_threshold=10,
        blueprint_repair_history=RepairHistory(),
        agent_traces=[],
        llm_repair_allowed=False,
    )
    assert not calls and unchanged == bp
    assert any(i.blocking for i in report.rounds[-1].issues)


def test_same_source_clock_cannot_use_conflicting_units():
    _, _, bp = inputs()
    event = bp.event_mappings[0]
    event.time_contract = TimeContract(
        encoding="epoch_seconds", timezone="UTC", justification="Declared"
    )
    bp.event_to_object_mappings = []
    bp.attribute_mappings = []
    bp.event_mappings = [
        event,
        event.model_copy(
            update={
                "event_type": "Other",
                "time_contract": TimeContract(
                    encoding="epoch_milliseconds", timezone="UTC", justification="Guess"
                ),
            }
        ),
    ]
    assert len(list(inconsistent_time_contracts(bp))) == 1
    bp.event_mappings[1].time_contract = event.time_contract
    assert not list(inconsistent_time_contracts(bp))
