"""Evidence probes must not erase identity, activity or relationship context."""

import pytest

from app.agents.blueprint import BlueprintAgent
from app.domain.models import (
    ColumnInfo,
    ProcessCandidate,
    ProcessSelection,
    SchemaContext,
    TableInfo,
)
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    CompactEvidenceBundle,
    EvidenceNeed,
    PartialBlueprintProposal,
)
from app.validation.schema_evidence import build_schema_evidence_catalog


@pytest.mark.parametrize(
    "table_name,reference_column,activity_column",
    [
        ("shipments", "references_json", "milestone_code"),
        ("stream_x", "payload", "phase_code"),
    ],
)
def test_timestamp_probe_keeps_full_selected_schema_and_json_evidence(
    table_name, reference_column, activity_column
):
    profile = {
        "column": reference_column,
        "evidence_id": f"json:{table_name}:{reference_column}",
        "array_paths": ["$"],
        "complete": False,
        "reference_family_hypotheses": [{"array_path": "$", "value_prefix": "Asset:"}],
    }
    schema = SchemaContext(
        tables=[
            TableInfo(
                name=table_name,
                primary_key=["id"],
                columns=[
                    ColumnInfo(name=n, data_type="TEXT")
                    for n in [
                        "id",
                        "occurred_epoch",
                        "timezone_code",
                        reference_column,
                        activity_column,
                    ]
                ],
                metadata={
                    "json_structure_profiles": [profile],
                    "occupancy": "populated",
                },
                sample_rows=[{reference_column: '["Asset:1"]'}],
            ),
            TableInfo(
                name="other_stream",
                columns=[ColumnInfo(name="id", data_type="INTEGER")],
            ),
        ]
    )
    candidate = ProcessCandidate(
        name="Lifecycle",
        description="Two streams",
        relevant_tables=schema.table_names,
        main_object_types=["Asset"],
        possible_event_types=["Observed"],
        confidence=0.7,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate=candidate,
        selection_mode="automatic",
        justification="Test",
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="plan",
        input_artifact_signature="sha256:" + "a" * 64,
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process="Lifecycle", extraction_scope="Both streams"
        ),
        evidence_needs=[
            EvidenceNeed(
                need_id="clock",
                stage="agent_3",
                requesting_component="event:Observed",
                question_type="timestamp_profile",
                question="Which clock representation is supported?",
                rationale="Check clock",
                decision_to_support="Event time",
                tables=[table_name],
                columns={table_name: ["occurred_epoch", "timezone_code"]},
                expected_result_shape="distribution",
            )
        ],
        rationale="Investigate",
    )
    catalog = build_schema_evidence_catalog(schema)
    before = schema.model_dump_json(), catalog.model_dump_json()
    payload = BlueprintAgent._blueprint_revision_payload(
        plan,
        CompactEvidenceBundle(
            bundle_id="bundle",
            stage="agent_3",
            round_number=1,
            items=[],
            selection_digest="sha256:" + "b" * 64,
        ),
        schema,
        catalog,
        selection,
        input_artifact_signature=plan.input_artifact_signature,
        round_number=1,
    )
    tables = {t["name"]: t for t in payload["relevant_schema"]["tables"]}
    assert set(tables) == set(schema.table_names)
    assert {c["name"] for c in tables[table_name]["columns"]} == set(
        schema.column_names(table_name)
    )
    assert "sample_rows" not in tables[table_name]
    assert payload["relevant_schema"]["context_view"][
        "columns_complete_for_included_tables"
    ]
    assert profile in tables[table_name]["metadata"]["json_structure_profiles"]
    assert any(
        e["evidence_id"] == profile["evidence_id"]
        for e in payload["relevant_catalog"]["json_structure_evidence"]
    )
    assert before == (schema.model_dump_json(), catalog.model_dump_json())
