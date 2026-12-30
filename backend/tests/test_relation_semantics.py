import pytest

from app.agents import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ObjectObjectMapping,
    RepairPlan,
    SchemaContext,
    TableInfo,
    UpdateO2ORelationSemanticsOperation,
)
from app.domain.relation_semantics import (
    E2O_OBJECT_ROLE_NAMESPACE_VERSION,
    O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION,
    O2O_PREDICATE_NAMESPACE_VERSION,
)
from app.validation import build_schema_evidence_catalog
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.validators import BlueprintConsistencyValidator


def _schema() -> SchemaContext:
    return SchemaContext(
        tables=[
            TableInfo(
                name="records",
                columns=[
                    ColumnInfo(
                        name="record_id",
                        data_type="INTEGER",
                        is_primary_key=True,
                    ),
                    ColumnInfo(name="occurred_at", data_type="TIMESTAMP"),
                    ColumnInfo(name="container_id", data_type="INTEGER"),
                ],
                primary_key=["record_id"],
            ),
            TableInfo(
                name="containers",
                columns=[
                    ColumnInfo(
                        name="container_id",
                        data_type="INTEGER",
                        is_primary_key=True,
                    )
                ],
                primary_key=["container_id"],
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="records",
                source_columns=["container_id"],
                target_table="containers",
                target_columns=["container_id"],
            )
        ],
    )


def _blueprint(
    *,
    e2o: EventObjectMapping | None = None,
    o2o: ObjectObjectMapping | None = None,
    explicit_source_key: bool = True,
) -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process="Neutral process",
        extraction_scope="Neutral synthetic relation semantics.",
        object_mappings=[
            ObjectMapping(
                object_type="Record",
                source_table="records",
                object_id_expression="records.record_id",
            ),
            ObjectMapping(
                object_type="Container",
                source_table="containers",
                object_id_expression="containers.container_id",
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Record Observed",
                activity_label="Record Observed",
                source_table="records",
                event_id_expression=(
                    "'record-observed-' || CAST(records.record_id AS TEXT)"
                ),
                timestamp_expression="records.occurred_at",
                event_source_key_expression=(
                    "records.record_id" if explicit_source_key else None
                ),
            )
        ],
        event_to_object_mappings=[
            e2o
            or EventObjectMapping(
                event_type="Record Observed",
                object_type="Record",
                object_id_expression="records.record_id",
                qualifier="The record observed by this occurrence.",
                qualifier_kind="object_role",
                role_namespace_version=E2O_OBJECT_ROLE_NAMESPACE_VERSION,
                role_key="primary",
            )
        ],
        object_to_object_mappings=[o2o] if o2o is not None else [],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )


def test_legacy_e2o_remains_untyped_and_verb_is_warned() -> None:
    mapping = EventObjectMapping(
        event_type="Record Observed",
        object_type="Record",
        object_id_expression="records.record_id",
        qualifier="creates",
    )
    assert mapping.qualifier_kind == "legacy_untyped"
    assert "qualifier_kind" not in mapping.model_dump(mode="json")

    issues = BlueprintConsistencyValidator().validate(
        _schema(),
        _blueprint(e2o=mapping),
    )

    issue = next(
        item for item in issues if item.code == "e2o_qualifier_namespace_invalid"
    )
    assert issue.blocking is False
    assert issue.observed["qualifier"] == "creates"


def test_typed_e2o_role_and_registered_o2o_inverse_are_accepted() -> None:
    o2o = ObjectObjectMapping(
        source_object_type="Record",
        target_object_type="Container",
        source_object_id_expression="records.record_id",
        target_object_id_expression="records.container_id",
        qualifier="Record membership in a container.",
        predicate_namespace_version=O2O_PREDICATE_NAMESPACE_VERSION,
        relation_type="part_of",
        inverse_relation_type="contains",
        canonical_direction="inverse",
    )

    issues = BlueprintConsistencyValidator().validate(
        _schema(),
        _blueprint(o2o=o2o),
    )
    codes = {issue.code for issue in issues}

    assert "e2o_role_key_missing" not in codes
    assert "e2o_role_key_unknown" not in codes
    assert "o2o_predicate_unknown" not in codes
    assert "o2o_inverse_predicate_mismatch" not in codes
    assert "o2o_direction_predicate_mismatch" not in codes


def test_explicit_o2o_predicate_cannot_silently_conflict_with_its_qualifier():
    with pytest.raises(ValueError, match="conflicts"):
        ObjectObjectMapping(
            source_object_type="Container", target_object_type="Record",
            source_object_id_expression="containers.container_id",
            target_object_id_expression="records.record_id", qualifier="part_of",
            relation_type="contains", predicate_namespace_version="1.0",
        )


def test_unknown_o2o_predicate_routes_to_human_review() -> None:
    mapping = ObjectObjectMapping(
        source_object_type="Record",
        target_object_type="Container",
        source_object_id_expression="records.record_id",
        target_object_id_expression="records.container_id",
        qualifier="Unresolved relationship.",
        predicate_namespace_version=O2O_PREDICATE_NAMESPACE_VERSION,
        relation_type="mysteriously_relates_to",
        inverse_relation_type="mysteriously_related_from",
        canonical_direction="unresolved",
    )
    issues = BlueprintConsistencyValidator().validate(
        _schema(),
        _blueprint(o2o=mapping),
    )

    issue = next(item for item in issues if item.code == "o2o_predicate_unknown")
    assert issue.blocking is False
    assert issue.suggested_repair_target == "human_review"


def test_complete_domain_defined_o2o_predicate_is_accepted() -> None:
    mapping = ObjectObjectMapping(
        source_object_type="Record",
        target_object_type="Container",
        source_object_id_expression="records.record_id",
        target_object_id_expression="records.container_id",
        qualifier="stored_in",
        predicate_namespace_version=O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION,
        relation_type="stored_in",
        inverse_relation_type="stores",
        canonical_direction="forward",
        relation_description=(
            "The records.container_id foreign key identifies the storing container."
        ),
        path_candidate_id=_direct_path_id(),
    )

    issues = BlueprintConsistencyValidator().validate(
        _schema(),
        _blueprint(o2o=mapping),
    )
    codes = {issue.code for issue in issues}

    assert "o2o_predicate_unknown" not in codes
    assert "o2o_domain_predicate_evidence_insufficient" not in codes


def test_incomplete_domain_defined_o2o_predicate_requires_review() -> None:
    mapping = ObjectObjectMapping(
        source_object_type="Record",
        target_object_type="Container",
        source_object_id_expression="records.record_id",
        target_object_id_expression="records.container_id",
        qualifier="stored_in",
        predicate_namespace_version=O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION,
        relation_type="stored_in",
        inverse_relation_type="stored_in",
        canonical_direction="forward",
        path_candidate_id=_direct_path_id(),
    )

    issues = BlueprintConsistencyValidator().validate(
        _schema(),
        _blueprint(o2o=mapping),
    )

    issue = next(
        item
        for item in issues
        if item.code == "o2o_domain_predicate_evidence_insufficient"
    )
    assert issue.suggested_repair_target == "human_review"
    assert issue.blocking is False


def test_generic_reference_predicate_is_an_evidence_review_signal() -> None:
    mapping = ObjectObjectMapping(
        source_object_type="Record",
        target_object_type="Container",
        source_object_id_expression="records.record_id",
        target_object_id_expression="records.container_id",
        qualifier="references",
        predicate_namespace_version=O2O_PREDICATE_NAMESPACE_VERSION,
        relation_type="references",
        inverse_relation_type="referenced_by",
        canonical_direction="forward",
        path_candidate_id=_direct_path_id(),
    )

    issues = BlueprintConsistencyValidator().validate(
        _schema(),
        _blueprint(o2o=mapping),
    )
    issue = next(item for item in issues if item.code == "o2o_predicate_generic")

    assert issue.blocking is False
    assert issue.evidence[0].value["confidence"] == "medium"
    assert issue.supported_repair_strategies == [
        "targeted_llm_patch",
        "human_review",
    ]


def test_structured_patch_replaces_only_requested_o2o_semantics() -> None:
    generic = ObjectObjectMapping(
        source_object_type="Record",
        target_object_type="Container",
        source_object_id_expression="records.record_id",
        target_object_id_expression="records.container_id",
        qualifier="references",
        predicate_namespace_version=O2O_PREDICATE_NAMESPACE_VERSION,
        relation_type="references",
        inverse_relation_type="referenced_by",
        canonical_direction="forward",
        path_candidate_id=_direct_path_id(),
    )
    blueprint = _blueprint(o2o=generic)
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Use schema-grounded storage semantics.",
        operations=[
            UpdateO2ORelationSemanticsOperation(
                operation="update_o2o_relation_semantics",
                source_object_type="Record",
                target_object_type="Container",
                predicate_namespace_version=(
                    O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION
                ),
                relation_type="stored_in",
                inverse_relation_type="stores",
                canonical_direction="forward",
                relation_description=(
                    "The records.container_id foreign key identifies storage."
                ),
                reason="Replace a low-information fallback without changing scope.",
            )
        ],
    )

    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)
    relation = repaired.object_to_object_mappings[0]

    assert relation.relation_type == "stored_in"
    assert relation.qualifier == "stored_in"
    assert blueprint.object_to_object_mappings[0] == generic
    codes = {
        issue.code
        for issue in BlueprintConsistencyValidator().validate(_schema(), repaired)
    }
    assert "o2o_predicate_generic" not in codes
    assert "o2o_predicate_unknown" not in codes


def test_multihop_relation_accepts_matching_catalog_path_candidate() -> None:
    schema = DatasetManager().inspect_schema("pilot_order_to_cash")
    catalog = build_schema_evidence_catalog(schema)
    path = next(
        candidate
        for candidate in catalog.paths_between("payments", "customers")
        if candidate.shortest_path
    )
    join_path = JoinPath(
        name="payment_to_customer",
        base_table="payments",
        joins=[
            JoinStep(table=step.target_table, condition=step.condition)
            for step in path.steps
        ],
    )
    blueprint = ExtractionBlueprint(
        target_process="Collection context",
        extraction_scope="One event connected to contextual customer evidence.",
        object_mappings=[
            ObjectMapping(
                object_type="Customer",
                source_table="customers",
                object_id_expression="customers.customer_id",
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Payment Observed",
                activity_label="Payment Observed",
                source_table="payments",
                event_id_expression=(
                    "'payment-observed-' || CAST(payments.payment_id AS TEXT)"
                ),
                timestamp_expression="payments.paid_at",
                event_source_key_expression="payments.payment_id",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Payment Observed",
                object_type="Customer",
                object_id_expression="customers.customer_id",
                qualifier="Customer context for the observed payment.",
                qualifier_kind="object_role",
                role_namespace_version=E2O_OBJECT_ROLE_NAMESPACE_VERSION,
                role_key="context",
                join_path=join_path.name,
                path_candidate_id=path.evidence_id,
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[join_path],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )

    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    path_codes = {
        issue.code for issue in issues if issue.code.startswith("relation_path_")
    }
    assert path_codes == set()


def _direct_path_id() -> str:
    return next(
        candidate.evidence_id
        for candidate in build_schema_evidence_catalog(_schema()).paths_between(
            "records",
            "containers",
        )
        if candidate.shortest_path
    )


def test_unknown_path_candidate_and_missing_source_identity_are_explicit() -> None:
    mapping = EventObjectMapping(
        event_type="Record Observed",
        object_type="Container",
        object_id_expression="records.container_id",
        qualifier="Container context.",
        qualifier_kind="object_role",
        role_namespace_version=E2O_OBJECT_ROLE_NAMESPACE_VERSION,
        role_key="context",
        path_candidate_id="fk-path:unknown",
    )
    issues = BlueprintConsistencyValidator().validate(
        _schema(),
        _blueprint(e2o=mapping, explicit_source_key=False),
    )
    by_code = {issue.code: issue for issue in issues}

    assert by_code["relation_path_candidate_unknown"].blocking is True
    assert by_code["event_source_identity_missing"].blocking is False


def test_agent_4_source_pk_is_source_key_not_serialized_event_id() -> None:
    result = SQLGenerationAgent().run(_schema(), _blueprint())
    events_sql = result.extraction_plan.statements[0].sql

    assert "CAST(records.record_id AS TEXT) AS source_pk" in events_sql
    assert (
        "CAST('record-observed-' || CAST(records.record_id AS TEXT) AS TEXT) "
        "AS event_id"
    ) in events_sql
    source_pk_projection = next(
        projection
        for projection in events_sql.split(",")
        if "AS source_pk" in projection
    )
    assert "record-observed-" not in source_pk_projection


def test_subject_role_validates_and_reaches_materialization_sql():
    role = EventObjectMapping(
        event_type="Record Observed", object_type="Record",
        object_id_expression="records.record_id", qualifier="subject",
        qualifier_kind="object_role", role_namespace_version="1.0", role_key="subject",
    )
    blueprint = _blueprint(e2o=role)
    assert "e2o_role_key_unknown" not in {
        issue.code
        for issue in BlueprintConsistencyValidator().validate(_schema(), blueprint)
    }
    result = SQLGenerationAgent().run(_schema(), blueprint)
    assert any(
        "'subject' AS qualifier" in statement.sql
        for statement in result.extraction_plan.statements
    )


def test_agent_4_derives_composite_source_key_for_legacy_mapping() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="observations",
                columns=[
                    ColumnInfo(name="tenant_id", data_type="TEXT"),
                    ColumnInfo(name="sequence_id", data_type="INTEGER"),
                    ColumnInfo(name="observed_at", data_type="TIMESTAMP"),
                ],
                primary_key=["tenant_id", "sequence_id"],
            )
        ]
    )
    blueprint = ExtractionBlueprint(
        target_process="Composite observation",
        extraction_scope="Composite source identity.",
        object_mappings=[
            ObjectMapping(
                object_type="Observation",
                source_table="observations",
                object_id_expression=(
                    "observations.tenant_id || ':' || observations.sequence_id"
                ),
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="observations",
                event_id_expression=(
                    "'observed-' || observations.tenant_id || ':' || "
                    "observations.sequence_id"
                ),
                timestamp_expression="observations.observed_at",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Observed",
                object_type="Observation",
                object_id_expression=(
                    "observations.tenant_id || ':' || observations.sequence_id"
                ),
                qualifier="legacy relation",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )

    events_sql = SQLGenerationAgent().run(
        schema,
        blueprint,
    ).extraction_plan.statements[0].sql
    source_projection = next(
        projection
        for projection in events_sql.split(",")
        if "AS source_pk" in projection
    )

    assert "observations.tenant_id" in source_projection
    assert "observations.sequence_id" in source_projection
