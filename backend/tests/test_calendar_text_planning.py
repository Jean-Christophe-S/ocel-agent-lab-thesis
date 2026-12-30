"""Source-only textual clocks do not depend on numeric-unit declarations."""

import sqlite3
from contextlib import closing

import pytest
from test_local_clock_coordinates import wall_clock_source  # noqa: F401

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import ProcessCandidate, ProcessSelection, TimeContract
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import Agent3EvidenceCoordinator, _component_payloads
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    EvidencePolicy,
    PartialBlueprintProposal,
)
from app.validation.local_clocks import apply_local_clock_policy
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.sql_execution import SQLExecutionTool
from app.validation.sql_preview import SQLPreviewExecutor


@pytest.mark.parametrize("compact_clock", [False, True], ids=["split", "compact"])
def test_textual_calendar_assembly_initial_revision_and_execution(
    wall_clock_source, compact_clock  # noqa: F811 - imported parametrized fixture
):
    source, manager, _, blueprint, (table, day, clock) = wall_clock_source
    if compact_clock:
        with closing(sqlite3.connect(source)) as connection:
            connection.execute(f"UPDATE {table} SET {clock}=replace({clock},':','')")
            connection.commit()
    schema = manager.inspect_schema("local_wall_clock", sample_limit=3)
    assert not schema.metadata.get("declared_calendar_compositions")
    mapping = blueprint.event_mappings[0]
    clock_expression = f"{table}.{clock}"
    if compact_clock:
        clock_expression = (
            f"substr({table}.{clock},1,2)||':'||"
            f"substr({table}.{clock},3,2)||':'||substr({table}.{clock},5,2)"
        )
    mapping.timestamp_expression = f"{table}.{day}||'T'||{clock_expression}"
    mapping.time_contract = TimeContract(
        encoding="iso8601",
        timezone=None,
        justification="Inspected source date and clock text; source zone unknown.",
    )
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="human",
        justification="Inspect existing source observations.",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Observed records with textual calendar components.",
            relevant_tables=[table],
            main_object_types=["Entity"],
            possible_event_types=["Observed"],
            confidence=0.8,
        ),
    )
    initial = BlueprintPlanningEnvelope(
        plan_id="text-clock-initial",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        rationale="Assemble only the observed source calendar parts.",
    )
    context = dict(
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection,
        outcomes=[],
    )
    Agent3EvidenceCoordinator._validate_plan(
        initial,
        expected_input_signature=initial.input_artifact_signature,
        previous=None,
        **context,
    )
    revision = initial.model_copy(
        update={
            "plan_id": "text-clock-decision-revision",
            "input_artifact_signature": artifact_signature(initial),
            "preserved_component_keys": sorted(
                _component_payloads(initial.partial_blueprint_proposal)
            ),
        }
    )
    Agent3EvidenceCoordinator._validate_plan(
        revision,
        expected_input_signature=artifact_signature(initial),
        previous=initial,
        **context,
    )
    local, audit = apply_local_clock_policy(schema, blueprint, "preserve_local")
    assert audit["decisions"][0]["applied"]
    assert local.event_mappings[0].time_contract.timezone is None
    assert local.event_mappings[0].time_contract.timezone_basis == "local_coordinate"
    compiled = SQLGenerationAgent().run(schema, local)
    gate = SQLPreviewExecutor(manager)._gate(
        "local_wall_clock",
        schema,
        compiled.generated_sql_statements[0].split("\n", 1)[1],
        EvidencePolicy(),
    )
    assert gate.allowed
    results = SQLExecutionTool(manager).execute_generated_sql(
        "local_wall_clock", compiled
    )
    assert all(result.success for result in results)
    events = next(
        r.materialized_rows
        for r in results
        if r.intermediate_table_name == "events"
    )
    assert [event["timestamp"] for event in events] == [
        "2026-10-09T12:00:00Z",
        "2026-10-09T12:01:00Z",
        "2026-10-09T12:01:00Z",
    ]
    # Unknown source zone remains explicit; no numeric unit or clock shift inferred.
    assert mapping.time_contract.timezone_basis == "source"
