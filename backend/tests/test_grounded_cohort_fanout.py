"""High-degree recorded cohorts are not a Cartesian join; unproven ones block."""

import sqlite3

import pytest

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import (
    ExtractionBlueprint,
    RepairPlan,
    SchemaContext,
    SQLExecutionResult,
)
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.grounded_fanout import grounded_cohort_mappings
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.schema_evidence import build_schema_evidence_catalog


def _fixture(*, secondary_reverse=False, alternative=False):
    fk = [
        dict(
            source_table="observations",
            source_columns=["snapshot_id"],
            target_table="snapshots",
            target_columns=["id"],
        ),
        dict(
            source_table="observations",
            source_columns=["entity_id"],
            target_table="entities",
            target_columns=["id"],
        ),
    ]
    if alternative:
        fk.append(
            dict(
                source_table="observations",
                source_columns=["other_snapshot"],
                target_table="snapshots",
                target_columns=["id"],
            )
        )
    names = {
        "snapshots": ["id", "occurred_at"],
        "observations": ["id", "snapshot_id", "entity_id", "other_snapshot"],
        "entities": ["id"],
    }
    if secondary_reverse:
        fk[1] = dict(
            source_table="entities",
            source_columns=["observation_id"],
            target_table="observations",
            target_columns=["id"],
        )
        names["entities"].append("observation_id")
    schema = SchemaContext.model_validate(
        {
            "tables": [
                dict(
                    name=table,
                    primary_key=["id"],
                    columns=[
                        dict(
                            name=column,
                            data_type="TEXT" if column == "occurred_at" else "INTEGER",
                            is_primary_key=column == "id",
                        )
                        for column in columns
                    ],
                )
                for table, columns in names.items()
            ],
            "foreign_keys": fk,
        }
    )
    catalog = build_schema_evidence_catalog(schema)
    path = next(
        p
        for p in catalog.path_candidates
        if p.source_table == "snapshots"
        and p.target_table == "entities"
        and "observations.snapshot_id" in p.steps[0].condition
    )
    blueprint = ExtractionBlueprint.model_validate(
        {
            "target_process": "Recorded cohort",
            "extraction_scope": "All recorded rows",
            "object_mappings": [
                dict(
                    object_type="Snapshot",
                    source_table="snapshots",
                    object_id_expression="snapshots.id",
                    namespace_id=True,
                ),
                dict(
                    object_type="Entity",
                    source_table="entities",
                    object_id_expression="entities.id",
                ),
            ],
            "event_mappings": [
                dict(
                    event_type="Snapshot observed",
                    activity_label="Snapshot",
                    source_table="snapshots",
                    event_id_expression="snapshots.id",
                    timestamp_expression="snapshots.occurred_at",
                )
            ],
            "event_to_object_mappings": [
                dict(
                    event_type="Snapshot observed",
                    object_type="Entity",
                    object_id_expression="entities.id",
                    qualifier="participant",
                    qualifier_kind="object_role",
                    role_namespace_version="1.0",
                    role_key="participant",
                    qualifier_description="Recorded in this snapshot.",
                    join_path="recorded_members",
                    path_candidate_id=path.evidence_id,
                )
            ],
            "join_paths": [
                dict(
                    name="recorded_members",
                    base_table="snapshots",
                    joins=[
                        dict(
                            table=s.target_table,
                            condition=s.condition,
                            join_type="inner",
                        )
                        for s in path.steps
                    ],
                )
            ],
            "object_to_object_mappings": [],
            "attribute_mappings": [],
            "filters": [],
            "assumptions": [],
            "uncertainties": [],
        }
    )
    return schema, blueprint


def _execute(schema, blueprint, *, key_storage="numeric"):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    ddl = (
        "CREATE TABLE snapshots(id INTEGER PRIMARY KEY, occurred_at TEXT);"
        "CREATE TABLE observations(id INTEGER PRIMARY KEY, snapshot_id INTEGER, "
        "entity_id INTEGER, other_snapshot INTEGER);"
        "CREATE TABLE entities(id INTEGER PRIMARY KEY, observation_id INTEGER);"
        "INSERT INTO snapshots VALUES(1, '2025-01-01T00:00:00Z');"
    )
    if key_storage != "numeric":
        declared = "TEXT" if key_storage == "text_collation" else "INTEGER"
        ddl = ddl.replace("entity_id INTEGER", f"entity_id {declared} COLLATE NOCASE")
        ddl = ddl.replace(
            "entities(id INTEGER PRIMARY KEY,",
            f"entities(id {declared} PRIMARY KEY DESC,",
        )
    conn.executescript(ddl)
    if key_storage == "numeric":
        entities = [(i, i) for i in range(1, 31)]
        observations = [(i, i) for i in range(1, 31)]
    else:
        entities = [(key, i) for i in range(15) for key in [f"Key{i}", f"key{i}"]]
        observations = [(i, f"Key{i}") for i in range(15)]
        if key_storage == "unicode_collation":
            entities = [
                (key, i) for i in range(15) for key in [f"\u0661{i}e0", f"\u0661{i}E0"]
            ]
            observations = [(i, f"\u0661{i}e0") for i in range(15)]
        conn.executemany("INSERT INTO entities VALUES(?, ?)", entities)
        conn.executemany("INSERT INTO observations VALUES(?, 1, ?, 1)", observations)
        assert (
            conn.execute(
                "SELECT count(*) FROM observations JOIN entities "
                "ON observations.entity_id = entities.id"
            ).fetchone()[0]
            == 30
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM observations JOIN entities "
                "ON entities.id = observations.entity_id"
            ).fetchone()[0]
            == 15
        )
        entities = observations = []
    conn.executemany("INSERT INTO entities VALUES(?, ?)", entities)
    conn.executemany("INSERT INTO observations VALUES(?, 1, ?, 1)", observations)
    generated = SQLGenerationAgent().run(schema, blueprint)
    results = []
    for index, statement in enumerate(generated.extraction_plan.statements):
        cursor = conn.execute(statement.sql)
        rows = [dict(r) for r in cursor]
        accounting = [
            {
                **{k: v for k, v in audit.items() if k != "sql"},
                **dict(conn.execute(audit["sql"]).fetchone()),
            }
            for audit in statement.row_audits
        ]
        results.append(
            SQLExecutionResult(
                statement_index=index,
                sql=statement.sql,
                intermediate_table_name=statement.intermediate_table,
                success=True,
                columns=[d[0] for d in cursor.description],
                materialized_rows=rows,
                row_count=len(rows),
                preview_rows=rows[:1],
                execution_time_ms=0,
                diagnostics={
                    "materialization_complete": True,
                    "row_accounting": accounting,
                },
            )
        )
    conn.close()
    return generated, results


def _fanout(schema, blueprint, generated, results):
    return [
        i
        for i in MaterializedDataValidator().validate(
            schema, blueprint, generated, results
        )
        if i.code in {"mapping_grounded_cohort_fanout", "mapping_excessive_fanout"}
    ]


@pytest.mark.parametrize("alternative", [False, True])
def test_complete_recorded_fk_cohort_keeps_every_relation_and_discloses_high_ratio(
    alternative,
):
    schema, blueprint = _fixture(alternative=alternative)
    generated, results = _execute(schema, blueprint)
    issues = _fanout(schema, blueprint, generated, results)
    assert len(issues) == 1
    issue = issues[0]
    assert issue.code == "mapping_grounded_cohort_fanout" and not issue.blocking
    assert issue.observed["fanout_ratio"] == 30
    assert issue.observed["configured_ratio_threshold"] == 10
    assert issue.observed["relation_rows"] == 30
    proof = issue.observed["grounded_cohort"]
    assert proof["unique_referenced_target_keys"] is True
    assert proof["complete_deterministic_e2o_execution"] is True
    assert proof["business_semantics_independently_verified"] is False
    assert proof["authored_path_disambiguates_catalog_alternatives"] == alternative


@pytest.mark.parametrize(
    "mutation",
    [
        "untyped",
        "unknown_role",
        "missing_description",
        "no_path_id",
        "cartesian",
        "non_unique_target",
        "lossy_event_id",
        "lossy_object_id",
        "foreign_key_removed",
    ],
)
def test_unproven_join_or_semantics_cannot_waive_fanout(mutation):
    schema, blueprint = _fixture()
    generated, results = _execute(schema, blueprint)
    mapping = blueprint.event_to_object_mappings[0]
    if mutation == "untyped":
        mapping.qualifier_kind = "legacy_untyped"
    elif mutation == "unknown_role":
        mapping.role_key = "unknown-role"
    elif mutation == "missing_description":
        mapping.qualifier_description = None
    elif mutation == "no_path_id":
        mapping.path_candidate_id = None
    elif mutation == "cartesian":
        blueprint.join_paths[0].joins[0].condition = "1 = 1"
    elif mutation == "non_unique_target":
        schema.get_table("entities").primary_key = []
        schema.get_table("entities").columns[0].is_primary_key = False
    elif mutation == "lossy_event_id":
        blueprint.event_mappings[0].event_id_expression = "snapshots.id % 2"
    elif mutation == "lossy_object_id":
        next(
            o for o in blueprint.object_mappings if o.object_type == "Entity"
        ).object_id_expression = "entities.id % 2"
        mapping.object_id_expression = "entities.id % 2"
    elif mutation == "foreign_key_removed":
        schema.foreign_keys = schema.foreign_keys[:1]
    assert grounded_cohort_mappings(schema, blueprint, generated, results) == {}
    issues = _fanout(schema, blueprint, generated, results)
    assert issues[0].code == "mapping_excessive_fanout" and issues[0].blocking


def test_second_reverse_expansion_stays_blocking_with_declared_foreign_keys():
    schema, blueprint = _fixture(secondary_reverse=True)
    generated, results = _execute(schema, blueprint)
    assert _fanout(schema, blueprint, generated, results)[0].blocking


@pytest.mark.parametrize(
    "mutation",
    [
        "partial_rows",
        "missing_complete",
        "sql_changed",
        "qualifier_changed",
        "orphan_endpoint",
    ],
)
def test_executed_scope_and_endpoint_guards_cannot_be_forged_by_a_valid_path(mutation):
    schema, blueprint = _fixture()
    generated, results = _execute(schema, blueprint)
    e2o = next(
        r for r in results if r.intermediate_table_name == "event_object_relations"
    )
    if mutation == "partial_rows":
        e2o.materialized_rows = e2o.materialized_rows[:-1]
    elif mutation == "missing_complete":
        e2o.diagnostics = {}
    elif mutation == "sql_changed":
        e2o.sql += " LIMIT 1"
    elif mutation == "qualifier_changed":
        e2o.materialized_rows[0]["qualifier"] = "other"
    elif mutation == "orphan_endpoint":
        e2o.materialized_rows[0]["object_id"] = "not-observed"
    issues = _fanout(schema, blueprint, generated, results)
    assert issues[0].code == "mapping_excessive_fanout" and issues[0].blocking


def test_identity_collision_blocker_and_namespace_repair_preserve_cohort():
    schema, blueprint = _fixture()
    entity = next(m for m in blueprint.object_mappings if m.object_type == "Entity")
    blueprint.object_mappings.append(
        entity.model_copy(update={"object_type": "SecondaryEntity"})
    )
    generated, results = _execute(schema, blueprint)
    issues = MaterializedDataValidator().validate(schema, blueprint, generated, results)
    assert any(
        i.code == "duplicate_materialized_object_id" and i.blocking for i in issues
    )
    assert any(
        i.code == "mapping_grounded_cohort_fanout" and not i.blocking for i in issues
    )
    repaired, _ = apply_blueprint_repair_plan(
        blueprint,
        RepairPlan.model_validate(
            {
                "target_artifact": "extraction_blueprint",
                "reason": "Observed collision",
                "operations": [
                    {
                        "operation": "namespace_object_ids",
                        "reason": "Observed collision",
                    }
                ],
            }
        ),
    )
    repaired_sql, repaired_results = _execute(schema, repaired)
    after = MaterializedDataValidator().validate(
        schema, repaired, repaired_sql, repaired_results
    )
    assert not any(i.code == "duplicate_materialized_object_id" for i in after)
    assert (
        _fanout(schema, repaired, repaired_sql, repaired_results)[0].observed[
            "relation_rows"
        ]
        == 30
    )
    assert (
        sum(
            r.row_count
            for r in repaired_results
            if r.intermediate_table_name == "objects"
        )
        == 61
    )


def test_missing_expected_cohort_returns_normal_blocker_instead_of_exception():
    schema, blueprint = _fixture()
    generated, results = _execute(schema, blueprint)
    e2o = next(
        r for r in results if r.intermediate_table_name == "event_object_relations"
    )
    e2o.materialized_rows = []
    e2o.preview_rows = []
    e2o.row_count = 0
    issues = MaterializedDataValidator(enforce_semantic_expectations=True).validate(
        schema,
        blueprint,
        generated,
        results,
    )
    assert any(i.code == "expected_e2o_pair_zero_rows" and i.blocking for i in issues)


@pytest.mark.parametrize(
    "key_storage",
    [
        "text_collation",
        "dynamic_collation",
        "unicode_collation",
    ],
)
def test_actual_collation_counterexample_cannot_qualify_on_numeric_declaration_alone(
    key_storage,
):
    schema, blueprint = _fixture()
    if key_storage == "text_collation":
        schema.get_table("entities").columns[0].data_type = "TEXT"
        for column in schema.get_table("observations").columns:
            if column.name == "entity_id":
                column.data_type = "TEXT"
    generated, results = _execute(schema, blueprint, key_storage=key_storage)
    assert grounded_cohort_mappings(schema, blueprint, generated, results) == {}
    issue = _fanout(schema, blueprint, generated, results)[0]
    assert issue.code == "mapping_excessive_fanout" and issue.blocking
    assert issue.observed["relation_rows"] == 30


@pytest.mark.parametrize(
    "mutation",
    [
        "objects_missing",
        "objects_partial",
        "object_sql_filtered",
        "domain_audit_missing",
        "projection_collapsed_source_key",
    ],
)
def test_unknown_or_incomplete_target_domain_keeps_original_fanout_blocker(mutation):
    schema, blueprint = _fixture()
    generated, results = _execute(schema, blueprint)
    objects = next(r for r in results if r.intermediate_table_name == "objects")
    if mutation == "objects_missing":
        results = [r for r in results if r is not objects]
    elif mutation == "objects_partial":
        objects.diagnostics["materialization_complete"] = False
    elif mutation == "object_sql_filtered":
        objects.sql += " LIMIT 1"
    elif mutation == "domain_audit_missing":
        objects.diagnostics["row_accounting"] = []
    elif mutation == "projection_collapsed_source_key":
        for audit in objects.diagnostics["row_accounting"]:
            if audit["object_type"] == "Entity":
                audit["source_rows"] += 1
    assert grounded_cohort_mappings(schema, blueprint, generated, results) == {}
    assert _fanout(schema, blueprint, generated, results)[0].blocking


def test_cohort_warning_is_persisted_and_propagated_to_existing_quality_report():
    from types import SimpleNamespace

    from app.domain.models import ValidationReport
    from app.ocel.quality import _runtime_validation_issues

    schema, blueprint = _fixture()
    generated, results = _execute(schema, blueprint)
    warning = _fanout(schema, blueprint, generated, results)[0]
    report = ValidationReport(semantic_process_validation=[warning])
    restored = ValidationReport.model_validate_json(report.model_dump_json())
    selection = SimpleNamespace(selected_candidate=SimpleNamespace(candidate_id="test"))
    quality_issues = _runtime_validation_issues(restored, selection)
    assert quality_issues[0].severity == "warning" and not quality_issues[0].blocking
    assert quality_issues[0].observed["fanout_ratio"] == 30
    proof = quality_issues[0].observed["grounded_cohort"]
    assert (
        proof["path_candidate_id"]
        == blueprint.event_to_object_mappings[0].path_candidate_id
    )
    assert proof["business_semantics_independently_verified"] is False
    assert proof["sqlite_storage_types_independently_verified"] is False
