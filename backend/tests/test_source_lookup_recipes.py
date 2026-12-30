import sqlite3

import pytest

from app.agents.sql_generation import (
    _event_attributes_sql,
    _event_row_audits,
    _events_sql,
)
from app.domain.models import (
    ActivityAbstraction,
    AttributeMapping,
    ColumnInfo,
    EventMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    SchemaContext,
    TableInfo,
    TimeContract,
)
from app.domain.source_lookups import source_lookup_recipes
from app.validation.activity_granularity import (
    activity_preservation_issues,
    activity_preservation_report,
)
from app.validation.expression_joins import expression_joins
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.time_consistency import inconsistent_time_contracts
from app.validation.timestamps import normalize_timestamp
from app.validation.validators import BlueprintConsistencyValidator


def source_schema():
    def column(name, kind="INTEGER"):
        return ColumnInfo(name=name, data_type=kind)

    fks = [
        ForeignKeyInfo(
            source_table="observations",
            source_columns=[name],
            target_table=target,
            target_columns=["id"],
        )
        for name, target in [
            ("first_key", "clock"),
            ("last_key", "clock"),
            ("event_type_id", "kinds"),
        ]
    ]
    return SchemaContext(
        tables=[
            TableInfo(
                name="observations",
                columns=[
                    column(n) for n in ["id", "first_key", "last_key", "event_type_id"]
                ],
                primary_key=["id"],
                foreign_keys=fks,
                row_count=3,
                sample_rows=[
                    {"id": 1, "first_key": 10, "last_key": 20, "event_type_id": 1},
                    {"id": 2, "first_key": 20, "last_key": 10, "event_type_id": 2},
                ],
            ),
            TableInfo(
                name="clock",
                columns=[column("id"), column("elapsed")],
                primary_key=["id"],
                row_count=2,
                sample_rows=[{"id": 10, "elapsed": 0}, {"id": 20, "elapsed": 12}],
            ),
            TableInfo(
                name="kinds",
                columns=[column("id"), column("label", "TEXT")],
                primary_key=["id"],
                row_count=2,
                sample_rows=[
                    {"id": 1, "label": "Measured"},
                    {"id": 2, "label": "Reviewed"},
                ],
            ),
        ],
        metadata={
            "declared_time_contracts": {
                "clock.elapsed": {
                    "encoding": "relative_seconds",
                    "origin": "1970-01-01T00:00:00Z",
                    "justification": "Declared elapsed clock; coordinate origin only.",
                }
            }
        },
    )


def blueprint_from_recipes(schema):
    catalog = build_schema_evidence_catalog(schema)
    recipes = source_lookup_recipes(schema, catalog, schema.table_names)
    clock = {
        item["source_key_columns"][0]: item
        for item in recipes
        if item["purpose"] == "clock_value_candidate"
        and item["value_column"] == "clock.elapsed"
    }
    label = next(
        item
        for item in recipes
        if item["purpose"] == "observed_activity_label_candidate"
    )
    events = [
        EventMapping(
            event_type=kind,
            activity_label=kind,
            source_table="observations",
            event_id_expression=f"'{kind}:' || observations.id",
            event_source_key_expression="observations.id",
            timestamp_expression=clock[key]["timestamp_expression"],
            time_contract=TimeContract.model_validate(clock[key]["time_contract"]),
            activity_expression=label["activity_expression"],
            activity_abstraction=ActivityAbstraction(
                discriminator_columns=["event_type_id"],
                rationale="Observed source label lookup; raw ID is retained.",
                evidence_references=["column:observations.event_type_id"],
            ),
        )
        for kind, key in [
            ("First observed", "first_key"),
            ("Last observed", "last_key"),
        ]
    ]
    blueprint = ExtractionBlueprint(
        target_process="Observation",
        extraction_scope="Source observations only",
        object_mappings=[],
        event_mappings=events,
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[
            AttributeMapping(
                target_scope="event",
                target_type=event.event_type,
                attribute_name="raw_activity_id",
                source_expression="observations.event_type_id",
            )
            for event in events
        ],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=["No birth/death or absolute acquisition date is inferred."],
    )
    return blueprint, recipes


def test_distinct_event_lookup_keys_execute_without_global_join_ambiguity():
    schema = source_schema()
    blueprint, recipes = blueprint_from_recipes(schema)
    clocks = [item for item in recipes if item["purpose"] == "clock_value_candidate"]
    assert len(clocks) == 2
    assert all(item["alternative_path_selection_required"] for item in clocks)
    assert all(
        item["path_candidate_id"]
        in build_schema_evidence_catalog(schema).available_evidence_ids
        for item in recipes
    )
    assert not any(
        issue.code == "value_expression_join_unresolved"
        for issue in BlueprintConsistencyValidator().validate(schema, blueprint)
    )
    for event in blueprint.event_mappings:
        assert (
            expression_joins(blueprint, event.source_table, event.timestamp_expression)
            == []
        )
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE observations(id INTEGER PRIMARY KEY, first_key INTEGER,
                last_key INTEGER, event_type_id INTEGER);
            CREATE TABLE clock(id INTEGER PRIMARY KEY, elapsed INTEGER);
            CREATE TABLE kinds(id INTEGER PRIMARY KEY, label TEXT);
            INSERT INTO clock VALUES (10, 0), (20, 12);
            INSERT INTO kinds VALUES (1, 'Measured'), (2, 'Reviewed');
            INSERT INTO observations VALUES (1,10,20,1), (2,20,10,2), (3,99,99,1);
        """)
        db.create_function("ocel_timestamp", 2, normalize_timestamp)
        rows = db.execute(_events_sql(schema, blueprint)).fetchall()
        by_id = {row[0]: row for row in rows}
        assert by_id["First observed:1"][3] == "1970-01-01T00:00:00Z"
        assert by_id["Last observed:1"][3] == "1970-01-01T00:00:12Z"
        assert by_id["First observed:2"][3] == "1970-01-01T00:00:12Z"
        assert by_id["Last observed:2"][3] == "1970-01-01T00:00:00Z"
        assert "First observed:3" not in by_id
        assert "Last observed:3" not in by_id
        for event, audit in zip(
            blueprint.event_mappings, _event_row_audits(blueprint), strict=True
        ):
            raw = db.execute(
                "SELECT "
                + event.timestamp_expression
                + " FROM observations WHERE observations.id = 3"
            ).fetchone()
            assert raw == (None,)
            summary = db.execute(audit["sql"]).fetchone()
            assert summary[2] == 1  # existing audit exposes the missing clock row
        assert [row[2] for row in rows] == ["Measured", "Reviewed"] * 2
        attributes = db.execute(_event_attributes_sql(blueprint)).fetchall()
        assert [row[2] for row in attributes] == [1, 2] * 2
    report = activity_preservation_report(schema, blueprint)
    assert report["counts"] == {"attribute_with_explicit_abstraction": 2}
    assert activity_preservation_issues(schema, blueprint) == []
    assert all(
        item["representation_support"]["basis"] == "injective_source_label_lookup"
        for item in report["items"]
    )


@pytest.mark.parametrize("case", ["duplicate_labels", "incomplete_samples"])
def test_lookup_with_raw_ids_cannot_hide_unproven_or_noninjective_grouping(case):
    schema = source_schema()
    target = schema.get_table("kinds")
    if case == "duplicate_labels":
        target.sample_rows[1]["label"] = target.sample_rows[0]["label"]
    else:
        target.row_count = 3
    blueprint, _ = blueprint_from_recipes(schema)
    issues = activity_preservation_issues(schema, blueprint)
    assert issues and all(i.code == "activity_abstraction_unproven" for i in issues)
    assert all(i.blocking for i in issues)


def test_distinct_labels_covering_known_lookup_row_count_preserve_granularity():
    schema = source_schema()
    target = schema.get_table("kinds")
    target.sample_rows = target.sample_rows[:1]
    target.metadata["activity_discriminator_profiles"] = [
        {
            "column": "label",
            "sample_values": ["Measured", "Reviewed"],
            "complete": False,
        }
    ]
    blueprint, _ = blueprint_from_recipes(schema)
    assert activity_preservation_issues(schema, blueprint) == []
    target.metadata["row_count_is_lower_bound"] = True
    assert all(
        i.code == "activity_abstraction_unproven"
        for i in activity_preservation_issues(schema, blueprint)
    )


@pytest.mark.parametrize(
    "reference",
    [
        "event_type_id",
        "observations.event_type_id",
        '"observations"."event_type_id"',
        "`observations`.`event_type_id`",
        "[observations].[event_type_id]",
    ],
)
def test_own_source_column_spellings_preserve_injective_lookup(reference):
    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    for event in blueprint.event_mappings:
        event.activity_abstraction.discriminator_columns = [reference]
    before = blueprint.model_dump_json()
    assert activity_preservation_issues(schema, blueprint) == []
    assert activity_preservation_report(schema, blueprint)["counts"] == {
        "attribute_with_explicit_abstraction": 2
    }
    assert blueprint.model_dump_json() == before  # saved provider answer unchanged


@pytest.mark.parametrize(
    "reference",
    [
        "kinds.event_type_id",
        "observations.unknown",
        "observations.event_type_id + 0",
        "coalesce(observations.event_type_id, 0)",
    ],
)
def test_invalid_abstraction_references_remain_complete_blocking_work(reference):
    from app.validation.coverage_evidence import coverage_evidence_needs

    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    blueprint.event_mappings[0].activity_abstraction.discriminator_columns = [reference]
    invalid = next(
        i
        for i in activity_preservation_issues(schema, blueprint)
        if i.code == "activity_abstraction_invalid"
    )
    item = invalid.observed["items"][0]
    assert invalid.blocking and invalid.severity == "error"
    assert item["item_id"] and item["source"]
    assert item["supplied_column"] == reference
    assert item["known_source_column"] is False
    assert coverage_evidence_needs(invalid, schema) == []  # no guessed SQL scope


def test_inspected_discriminator_without_raw_attribute_is_actionable_and_blocking():
    from app.validation.coverage_evidence import coverage_evidence_needs

    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    blueprint.attribute_mappings = []
    blueprint.event_mappings[0].activity_abstraction.discriminator_columns = [
        "observations.event_type_id"
    ]
    invalid = next(
        i
        for i in activity_preservation_issues(schema, blueprint)
        if i.code == "activity_abstraction_invalid"
    )
    item = invalid.observed["items"][0]
    assert item["known_source_column"] is True
    assert item["source"] == "observations.event_type_id"
    needs = coverage_evidence_needs(invalid, schema)
    assert len(needs) == 1
    assert needs[0].blocking
    assert needs[0].columns == {"observations": ["event_type_id"]}
    assert needs[0].decision_item_ids == [item["item_id"]]


def test_source_lookup_citations_are_scoped_to_verified_matching_representation():
    from app.evidence.registry import validate_activity_abstraction_citations

    schema = source_schema()
    blueprint, recipes = blueprint_from_recipes(schema)
    label = next(
        item
        for item in recipes
        if item["purpose"] == "observed_activity_label_candidate"
    )
    event = blueprint.event_mappings[0]
    event.activity_abstraction.discriminator_columns = ["observations.event_type_id"]
    event.activity_abstraction.evidence_references = label["evidence_references"]
    validate_activity_abstraction_citations(schema, blueprint)
    before = blueprint.model_dump_json()
    assert activity_preservation_issues(schema, blueprint) == []
    assert blueprint.model_dump_json() == before

    event.activity_abstraction.evidence_references = ["column:clock.elapsed"]
    with pytest.raises(ValueError, match="unavailable discriminator evidence"):
        validate_activity_abstraction_citations(schema, blueprint)
    event.activity_abstraction.evidence_references = label["evidence_references"]
    event.activity_expression = "'guessed label'"
    with pytest.raises(ValueError, match="unavailable discriminator evidence"):
        validate_activity_abstraction_citations(schema, blueprint)


@pytest.mark.parametrize("reference", ["observations.unknown", "kinds.event_type_id"])
def test_unknown_discriminator_does_not_create_a_static_citation(reference):
    from app.evidence.registry import validate_activity_abstraction_citations

    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    event = blueprint.event_mappings[0]
    event.activity_abstraction.discriminator_columns = [reference]
    event.activity_abstraction.evidence_references = [
        "column:observations." + reference
    ]
    with pytest.raises(ValueError, match="unknown discriminator"):
        validate_activity_abstraction_citations(schema, blueprint)


@pytest.mark.parametrize("case", ["unknown_reference", "missing_raw_attribute"])
def test_invalid_activity_work_reaches_controller_without_key_error(monkeypatch, case):
    from types import SimpleNamespace

    from app.domain.models import ProcessCandidate, ProcessSelection
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.agent3_loop import Agent3EvidenceCoordinator
    from app.evidence.models import (
        BlueprintPlanningEnvelope,
        EvidencePolicy,
        PartialBlueprintProposal,
    )
    from app.validation import semantic_coverage

    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    event = blueprint.event_mappings[0]
    if case == "unknown_reference":
        event.activity_abstraction.discriminator_columns = ["observations.unknown"]
    else:
        blueprint.attribute_mappings = []
    candidate = ProcessCandidate(
        name=blueprint.target_process,
        description="Observed source recordings.",
        relevant_tables=schema.table_names,
        main_object_types=[],
        possible_event_types=[e.event_type for e in blueprint.event_mappings],
        confidence=0.5,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate=candidate,
        selection_mode="automatic",
        justification="Inspected source only.",
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="qualified-lookup",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        rationale="Source-backed label lookup.",
    )
    monkeypatch.setattr(semantic_coverage, "coverage_issues", lambda *a, **kw: [])
    coordinator = Agent3EvidenceCoordinator(
        profiler=SimpleNamespace(plan_tier2=lambda **kw: SimpleNamespace(requests=[])),
        probe_service=None,
    )
    revised = coordinator._coverage_plan(
        plan,
        schema,
        build_schema_evidence_catalog(schema),
        selection,
        SimpleNamespace(rounds=[], seen_request_signatures=[]),
        EvidencePolicy(enabled=True, adaptive_evidence_enabled=True),
        SimpleNamespace(execution_mode="llm"),
        "test-run",
        "test-source",
        "test-hash",
    )
    assert any(
        i.code == "activity_abstraction_invalid" and i.blocking
        for i in activity_preservation_issues(schema, blueprint)
    )
    if case == "missing_raw_attribute":
        assert revised.evidence_needs and all(
            n.blocking for n in revised.evidence_needs
        )
        assert revised.executable_blueprint is None
        assert revised.partial_blueprint_proposal == plan.partial_blueprint_proposal
    BlueprintPlanningEnvelope.model_validate(revised.model_dump())


@pytest.mark.parametrize(
    "change",
    [
        "nonunique_target",
        "fanout",
        "low_confidence",
        "inferred",
        "empty",
        "outside_scope",
    ],
)
def test_recipes_never_hide_nonfunctional_or_unsupported_lookup(change):
    schema = source_schema()
    scope = schema.table_names
    if change == "nonunique_target":
        schema.get_table("clock").primary_key = []
    if change == "empty":
        schema.get_table("clock").row_count = 0
    if change == "outside_scope":
        scope = ["observations", "kinds"]
    catalog = build_schema_evidence_catalog(schema)
    for path in catalog.path_candidates:
        if path.target_table == "clock":
            if change == "fanout":
                path.steps[0].expansion_possible = True
            if change == "low_confidence":
                path.steps[0].confidence = "low"
            if change == "inferred":
                path.steps[0].relation_basis = "inferred_value_profile"
    assert not any(
        item["lookup_table"] == "clock"
        for item in source_lookup_recipes(schema, catalog, scope)
    )


def test_direct_and_scalar_lookup_use_the_same_clock_consistency_guard():
    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    assert not list(inconsistent_time_contracts(blueprint))
    blueprint.event_mappings[1].time_contract = TimeContract(
        encoding="epoch_seconds", justification="A conflicting interpretation."
    )
    issues = list(inconsistent_time_contracts(blueprint))
    assert len(issues) == 1
    assert issues[0].observed["source_column"] == "clock.elapsed"
    blueprint.event_mappings[0].timestamp_expression = "clock.elapsed"
    blueprint.event_mappings[
        1
    ].timestamp_expression = (
        "(SELECT c.elapsed FROM clock c WHERE c.id = observations.last_key)"
    )
    assert len(list(inconsistent_time_contracts(blueprint))) == 1
    # Arithmetic is a genuine transformation; its resulting encoding can differ.
    blueprint.event_mappings[
        1
    ].timestamp_expression = (
        "(SELECT c.elapsed / 1000 FROM clock c WHERE c.id = observations.last_key)"
    )
    assert not list(inconsistent_time_contracts(blueprint))


def test_label_recipes_require_observed_discriminator_and_labels():
    schema = source_schema()
    schema.get_table("observations").sample_rows = [
        {"id": 1, "first_key": 10, "last_key": 20, "event_type_id": 1}
    ]
    assert not any(
        item["purpose"] == "observed_activity_label_candidate"
        for item in source_lookup_recipes(
            schema, build_schema_evidence_catalog(schema), schema.table_names
        )
    )
    schema = source_schema()
    schema.get_table("kinds").sample_rows = []
    assert not any(
        item["purpose"] == "observed_activity_label_candidate"
        for item in source_lookup_recipes(
            schema, build_schema_evidence_catalog(schema), schema.table_names
        )
    )


def test_initial_revision_and_legacy_planners_receive_lookup_recipes():
    from test_context_contracts import inputs

    from app.agents.blueprint import BlueprintAgent
    from app.agents.blueprint_delta import BlueprintDraft
    from app.evidence.models import CompactEvidenceBundle, PartialBlueprintProposal
    from app.llm.providers import MockProvider

    schema, selection, blueprint = inputs()
    catalog = build_schema_evidence_catalog(schema)
    signature = "sha256:" + "a" * 64
    agent = BlueprintAgent(MockProvider(), execution_mode="mock")
    agent.plan_with_evidence(
        schema, catalog, selection, input_artifact_signature=signature
    )
    assert "source_lookup_recipes" in agent.last_trace.input_snapshot
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        rationale="Initial",
    ).to_envelope(signature)
    payload = agent._blueprint_revision_payload(
        current,
        CompactEvidenceBundle(
            bundle_id="cached-bundle",
            stage="agent_3",
            round_number=1,
            items=[],
            selection_digest=signature,
        ),
        schema,
        catalog,
        selection,
        input_artifact_signature=signature,
        round_number=1,
    )
    assert "source_lookup_recipes" in payload
    agent.run(schema, selection)
    assert "source_lookup_recipes" in agent.last_trace.input_snapshot
