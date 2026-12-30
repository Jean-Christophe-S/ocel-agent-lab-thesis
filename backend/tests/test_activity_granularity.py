import pytest

from app.domain.models import (
    ActivityAbstraction,
    AttributeMapping,
    ExtractionBlueprint,
    SchemaContext,
)
from app.validation.activity_granularity import (
    activity_preservation_issues,
    activity_preservation_report,
    activity_preservation_work,
)
from app.validation.repair_taxonomy import blueprint_repair_decision


def source(column="action_code", *, values=("A1", "A2"), annotated=False):
    return SchemaContext.model_validate(
        {
            "tables": [
                {
                    "name": "observations",
                    "columns": [
                        {"name": "id", "data_type": "INTEGER", "is_primary_key": True},
                        {"name": column, "data_type": "TEXT"},
                        {"name": "when_at", "data_type": "TEXT"},
                    ],
                    "primary_key": ["id"],
                    "row_count": len(values),
                    "sample_rows": [
                        {"id": i, column: value} for i, value in enumerate(values)
                    ],
                    "metadata": (
                        {
                            "activity_discriminator_profiles": [
                                {
                                    "column": column,
                                    "role_hint": "activity_hypothesis",
                                    "sample_values": list(values),
                                }
                            ]
                        }
                        if annotated
                        else {}
                    ),
                }
            ]
        }
    )


def blueprint():
    return ExtractionBlueprint.model_validate(
        {
            "target_process": "Observations",
            "extraction_scope": "Observed records",
            "object_mappings": [],
            "event_mappings": [
                {
                    "event_type": "Occurrence",
                    "activity_label": "Occurrence",
                    "source_table": "observations",
                    "event_id_expression": "observations.id",
                    "timestamp_expression": "observations.when_at",
                }
            ],
            "event_to_object_mappings": [],
            "object_to_object_mappings": [],
            "attribute_mappings": [],
            "join_paths": [],
            "filters": [],
            "assumptions": [],
            "uncertainties": [],
        }
    )


@pytest.mark.parametrize(
    "expression, condition",
    [
        (None, None),
        (None, "observations.when_at IS NOT NULL"),
        (
            "CASE WHEN observations.action_code = 'A1' "
            "THEN 'Observed' ELSE 'Observed' END",
            None,
        ),
    ],
)
def test_filters_and_lossy_case_cannot_hide_observed_activity_loss(
    expression, condition
):
    b = blueprint()
    b.event_mappings[0].activity_expression = expression
    b.event_mappings[0].where_condition = condition
    issue = activity_preservation_issues(source(), b)[0]
    assert issue.code == "activity_discriminator_unused"
    assert issue.observed["items"][0]["sample_values"] == ["A1", "A2"]
    assert blueprint_repair_decision(issue).automatic


def test_raw_quoted_activity_expression_retains_codes_without_inventing_meaning():
    b = blueprint()
    b.event_mappings[0].activity_expression = '"observations"."action_code"'
    report = activity_preservation_report(source(), b)
    assert report["counts"] == {"raw_activity_preserved": 1}
    assert activity_preservation_issues(source(), b) == []
    assert report["items"][0]["role_is_hypothesis"]


def test_named_column_alone_does_not_prove_activity_variation():
    assert activity_preservation_issues(source(values=("A1", "A1")), blueprint()) == []
    assert activity_preservation_issues(source(values=()), blueprint()) == []


def test_status_variation_is_not_automatically_promoted_to_activity():
    schema = source("status", values=("enabled", "disabled"))
    work = activity_preservation_work(schema)
    assert work["items"][0]["role_hint"] == "state_or_result_hypothesis"
    assert activity_preservation_issues(schema, blueprint()) == []


def test_anonymized_column_can_use_observed_explicit_profile_hypothesis():
    schema = source("c17", annotated=True)
    assert (
        activity_preservation_issues(schema, blueprint())[0].code
        == "activity_discriminator_unused"
    )
    assert activity_preservation_issues(source("c17"), blueprint()) == []


def test_coarse_label_requires_raw_attribute_and_explicit_abstraction():
    schema, b = source(), blueprint()
    b.attribute_mappings = [
        AttributeMapping(
            target_scope="event",
            target_type="Occurrence",
            attribute_name="source_action",
            source_expression="observations.action_code",
        )
    ]
    assert (
        activity_preservation_issues(schema, b)[0].code
        == "activity_abstraction_undocumented"
    )
    b.event_mappings[0].activity_abstraction = ActivityAbstraction(
        discriminator_columns=["action_code"],
        rationale="Codes retained as occurrence properties.",
        evidence_references=["column:observations.action_code"],
    )
    assert (
        activity_preservation_issues(schema, b)[0].code
        == "activity_abstraction_unproven"
    )
    schema.get_table("observations").columns[
        1
    ].description = "Categorical observation attribute, not an activity discriminator."
    assert activity_preservation_issues(schema, b) == []
    assert activity_preservation_report(schema, b)["counts"] == {
        "attribute_with_explicit_abstraction": 1
    }
    b.attribute_mappings[0].source_expression = "'constant'"
    assert "activity_abstraction_invalid" in {
        i.code for i in activity_preservation_issues(schema, b)
    }


def test_legacy_event_mapping_remains_compatible_and_read_only():
    schema, b = source(), blueprint()
    before = b.model_dump_json()
    activity_preservation_report(schema, b)
    assert b.model_dump_json() == before
    assert "activity_abstraction" not in b.event_mappings[0].model_dump()


def abstraction(column="action_code", reason="The business code meanings are unknown."):
    b = blueprint()
    b.attribute_mappings = [
        AttributeMapping(
            target_scope="event",
            target_type="Occurrence",
            attribute_name="raw_code",
            source_expression="observations." + column,
        )
    ]
    b.event_mappings[0].activity_abstraction = ActivityAbstraction(
        discriminator_columns=[column],
        rationale=reason,
        evidence_references=["column:observations." + column],
    )
    return b


@pytest.mark.parametrize(
    "column", ["action_code", "state_code", "result_code", "status_code"]
)
@pytest.mark.parametrize("values", [("Q7", "K9"), ("X", "Y"), (1, 2)])
def test_opaque_code_distinctions_block_name_only_grouping_and_annotation_removal(
    column, values
):
    schema, b = source(column, values=values), abstraction(column)
    issue = activity_preservation_issues(schema, b)[0]
    assert issue.code == "activity_abstraction_unproven"
    assert issue.blocking and issue.severity == "error"
    assert blueprint_repair_decision(issue).automatic
    assert "qualified raw" in issue.suggested_fix
    b.event_mappings[0].activity_abstraction = None
    assert (
        activity_preservation_issues(schema, b)[0].code
        == "activity_abstraction_undocumented"
    )
    b.event_mappings[0].activity_expression = "observations." + column
    assert activity_preservation_issues(schema, b) == []
    assert b.event_mappings[0].activity_label == "Occurrence"  # no guessed meaning


def test_source_declared_categorical_attribute_supports_grouping_not_model_claims():
    schema, b = source("result_code"), abstraction("result_code")
    column = schema.get_table("observations").columns[1]
    declaration = {
        "role": "result_attribute",
        "basis": "source_documentation",
        "source_reference": "Instrument schema section 3",
        "grouping_rationale": (
            "Diagnostic category is a property of each measurement occurrence."
        ),
    }
    column.metadata["activity_semantics"] = declaration
    before = schema.model_dump_json()
    assert activity_preservation_issues(schema, b) == []
    assert activity_preservation_report(schema, b)["counts"] == {
        "attribute_with_explicit_abstraction": 1
    }
    assert schema.model_dump_json() == before
    column.metadata["activity_semantics"] = {**declaration, "basis": "column_name_hint"}
    assert (
        activity_preservation_issues(schema, b)[0].code
        == "activity_abstraction_unproven"
    )


def test_model_rationale_and_source_name_hint_do_not_establish_a_group():
    schema, b = (
        source("state_code"),
        abstraction(
            "state_code",
            reason=(
                "This is a state, not an activity discriminator; "
                "all rows are observations."
            ),
        ),
    )
    column = schema.get_table("observations").columns[1]
    column.description = "State code with unknown business meaning."
    assert (
        activity_preservation_issues(schema, b)[0].code
        == "activity_abstraction_unproven"
    )
    assert b.event_mappings[0].activity_expression is None


def test_unproved_abstraction_routes_a_typed_source_question_without_raw_sql():
    from app.validation.coverage_evidence import coverage_evidence_needs

    schema = source("state_code")
    issue = activity_preservation_issues(schema, abstraction("state_code"))[0]
    needs = coverage_evidence_needs(issue, schema)
    assert len(needs) == 1
    assert needs[0].question_type == "top_values"
    assert needs[0].columns == {"observations": ["state_code"]}
    assert needs[0].decision_item_ids == ["activity:Occurrence:observations.state_code"]


def test_anonymized_observed_discriminator_cannot_group_without_source_support():
    schema = source("c17", annotated=True)
    assert (
        activity_preservation_issues(schema, abstraction("c17"))[0].code
        == "activity_abstraction_unproven"
    )


def test_reference_identity_samples_are_exact_bounded_and_skip_sensitive_paths():
    from app.datasets.complex_profiles import _reference_identity_samples

    samples = _reference_identity_samples(
        [
            '{"links":["Asset-1", "Asset-2", "Asset-1"], "secret":["Hidden-9"]}',
            "not-json",
            '{"links":["status", null, 4]}',
        ]
    )
    assert samples == ["Asset-1", "Asset-2"]
    import json

    large = json.dumps(["Asset-" + str(i) for i in range(300)])
    assert len(_reference_identity_samples([large])) <= 128
