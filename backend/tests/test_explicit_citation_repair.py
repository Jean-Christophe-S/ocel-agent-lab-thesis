import pytest
from test_explicit_o2o_source import setup

from app.agents.validation_repair import ValidationRepairAgent
from app.domain.models import RepairStrategy
from app.llm.providers import MockProvider
from app.validation.explicit_citation_repair import (
    citation_only_repair_plan,
    validate_citation_only_component_change,
)
from app.validation.explicit_o2o import validate_explicit_relation_source
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.validation.validators import BlueprintConsistencyValidator


def fixture(tmp_path, *, citations=None, rows=None):
    manager, schema, path, blueprint = setup(tmp_path, json_source=False, rows=rows)
    blueprint.event_mappings[0].event_id_expression = "'observation:' || t0.k"
    relation = blueprint.object_to_object_mappings[0]
    relation.relation_source.evidence_references = (
        citations
        if citations is not None
        else [
            "column:t2.l",
            "column:t2.r",
            "column:t0.k",
            "column:t1.k",
        ]
    )
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    issue = next(i for i in issues if i.code == "json_reference_contract_invalid")
    return manager, schema, path, blueprint, issue


def test_diagnostics_identify_exact_relation_and_missing_or_invalid_handles(tmp_path):
    _, schema, _, blueprint, issue = fixture(tmp_path)
    assert issue.affected_mapping_ids == ["o2o:A:B"]
    assert issue.observed["invalid_citations"] == [
        "column:t0.k",
        "column:t1.k",
    ]
    assert issue.observed["missing_endpoint_columns"] == []
    assert issue.expected["endpoint_local_citations"] == ["column:t2.l", "column:t2.r"]
    assert (
        blueprint_repair_decision(
            issue, schema_context=schema, blueprint=blueprint
        ).strategy
        == RepairStrategy.DETERMINISTIC_PATCH
    )


def test_registered_agent_repairs_only_superfluous_citations_without_provider(tmp_path):
    _, schema, _, blueprint, issue = fixture(tmp_path)
    provider = MockProvider()
    result = ValidationRepairAgent(provider).run_blueprint_repair(
        schema, blueprint, [issue]
    )
    assert provider.requests == []
    revised = result.repaired_blueprint
    assert not any(
        i.code == "json_reference_contract_invalid"
        for i in result.validation_issues_after_repair
    )
    before = blueprint.model_dump(mode="json")
    after = revised.model_dump(mode="json")
    assert after["object_to_object_mappings"][0]["relation_source"][
        "evidence_references"
    ] == ["column:t2.l", "column:t2.r"]
    after["object_to_object_mappings"][0]["relation_source"]["evidence_references"] = (
        before["object_to_object_mappings"][0]["relation_source"]["evidence_references"]
    )
    assert after == before
    validate_explicit_relation_source(schema, revised.object_to_object_mappings[0])


def test_missing_endpoint_evidence_is_not_added_deterministically(tmp_path):
    _, schema, _, blueprint, issue = fixture(tmp_path, citations=["column:t2.l"])
    assert issue.observed["missing_endpoint_columns"] == ["r"]
    assert citation_only_repair_plan(schema, blueprint, [issue]) is None
    decision = blueprint_repair_decision(
        issue, schema_context=schema, blueprint=blueprint
    )
    assert decision.automatic and decision.strategy == RepairStrategy.TARGETED_LLM_PATCH


def test_citation_repair_authority_cannot_change_endpoint_or_predicate(tmp_path):
    _, schema, _, blueprint, issue = fixture(tmp_path)
    revised = blueprint.model_copy(deep=True)
    revised.object_to_object_mappings[0].relation_source.evidence_references = [
        "column:t2.l",
        "column:t2.r",
    ]
    revised.object_to_object_mappings[0].relation_type = "invented_business_role"
    with pytest.raises(ValueError, match="preserve every field|exactly match"):
        validate_citation_only_component_change(schema, blueprint, revised, [issue])


def test_duplicate_relation_identity_is_not_auto_repaired(tmp_path):
    _, schema, _, blueprint, issue = fixture(tmp_path)
    other = blueprint.object_to_object_mappings[0].model_copy(deep=True)
    blueprint.object_to_object_mappings.append(other)
    issues = [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "json_reference_contract_invalid"
    ]
    assert len(issues) == 2
    assert {i.affected_mapping_ids[0] for i in issues} == {"o2o:A:B", "o2o:A:B:2"}
    assert citation_only_repair_plan(schema, blueprint, [issue]) is None
    assert not blueprint_repair_decision(
        issue, schema_context=schema, blueprint=blueprint
    ).automatic


def test_orphan_membership_gate_still_blocks_after_citation_repair(tmp_path):
    from app.agents.sql_generation import SQLGenerationAgent
    from app.validation import MaterializedDataValidator, SQLExecutionTool

    manager, schema, _, blueprint, issue = fixture(tmp_path, rows=[("A-1", "B-999")])
    revised = (
        ValidationRepairAgent(MockProvider())
        .run_blueprint_repair(schema, blueprint, [issue])
        .repaired_blueprint
    )
    sql = SQLGenerationAgent().run(schema, revised)
    results = SQLExecutionTool(manager).execute_generated_sql("opaque", sql)
    issues = MaterializedDataValidator().validate(schema, revised, sql, results)
    assert any(
        i.blocking and i.code == "dangling_materialized_o2o_target" for i in issues
    )


def parallel_blueprint(tmp_path):
    _, schema, _, blueprint, _ = fixture(tmp_path)
    template = blueprint.object_to_object_mappings[0]
    blueprint.object_to_object_mappings = []
    for index in range(11):
        relation = template.model_copy(deep=True)
        relation.qualifier = f"source_role_{index}"
        blueprint.object_to_object_mappings.append(relation)
    issues = [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "json_reference_contract_invalid"
    ]
    return schema, blueprint, issues


def test_eleven_parallel_role_contracts_are_all_reported_and_fixed_in_one_attempt(
    tmp_path,
):
    from app.agents.sql_generation import SQLGenerationAgent

    schema, blueprint, issues = parallel_blueprint(tmp_path)
    assert len(issues) == 11
    assert len({i.issue_id for i in issues}) == 11
    assert len({i.observed["mapping_signature"] for i in issues}) == 11
    assert {i.affected_mapping_ids[0] for i in issues} == {
        "o2o:A:B",
        *[f"o2o:A:B:{ordinal}" for ordinal in range(2, 12)],
    }
    assert all(
        i.observed["contract_kind"] == "explicit_scalar_o2o_citations" for i in issues
    )
    with pytest.raises(ValueError, match="unavailable or unrelated"):
        SQLGenerationAgent().run(schema, blueprint)
    provider = MockProvider()
    result = ValidationRepairAgent(provider).run_blueprint_repair(
        schema, blueprint, issues
    )
    assert provider.requests == []
    assert len(result.repair_plan.operations) == 1
    assert len(result.repair_plan.operations[0].replacements) == 11
    assert set(result.repair_plan.triggering_issue_ids) == {i.issue_id for i in issues}
    assert not any(
        i.code == "json_reference_contract_invalid"
        for i in result.validation_issues_after_repair
    )
    before = blueprint.model_dump(mode="json")
    after = result.repaired_blueprint.model_dump(mode="json")
    for old, revised in zip(
        before["object_to_object_mappings"],
        after["object_to_object_mappings"],
        strict=True,
    ):
        assert revised["relation_source"]["evidence_references"] == [
            "column:t2.l",
            "column:t2.r",
        ]
        revised["relation_source"]["evidence_references"] = old["relation_source"][
            "evidence_references"
        ]
    assert before == after
    assert (
        SQLGenerationAgent()
        .run(schema, result.repaired_blueprint)
        .generated_sql_statements
    )


def test_parallel_mapping_signature_cannot_repair_stale_or_reordered_handle(tmp_path):
    schema, blueprint, issues = parallel_blueprint(tmp_path)
    blueprint.object_to_object_mappings[0], blueprint.object_to_object_mappings[1] = (
        blueprint.object_to_object_mappings[1],
        blueprint.object_to_object_mappings[0],
    )
    assert citation_only_repair_plan(schema, blueprint, issues[:2]) is None


def test_other_reference_contract_failure_remains_visible_after_citation_collection(
    tmp_path,
):
    from app.domain.models import JsonReferenceSource

    schema, blueprint, _ = parallel_blueprint(tmp_path)
    # Independent invalid JSON identity binding must not disappear merely because
    # the preceding scalar source contracts also have citation errors.
    blueprint.object_mappings[0].reference_sources = [
        JsonReferenceSource(
            source_table="t0",
            json_column="p",
            value_prefix="A-",
            evidence_references=["column:t0.p"],
        )
    ]
    issues = [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "json_reference_contract_invalid"
    ]
    typed = [
        i
        for i in issues
        if (i.observed or {}).get("contract_kind") == "explicit_scalar_o2o_citations"
    ]
    generic = [i for i in issues if i.issue_id == "json-reference-contract"]
    assert len(typed) == 11
    assert len(generic) == 1
    assert "Reference object source/id" in generic[0].message


def test_bad_explicit_source_cannot_hide_later_scoped_citation_errors(tmp_path):
    schema, blueprint, _ = parallel_blueprint(tmp_path)
    broken = blueprint.object_to_object_mappings[0].model_copy(deep=True)
    broken.qualifier = "separate_invalid_source"
    broken.source_object_id_expression = "t2.r"
    blueprint.object_to_object_mappings.insert(0, broken)
    issues = [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "json_reference_contract_invalid"
    ]
    typed = [
        i
        for i in issues
        if (i.observed or {}).get("contract_kind") == "explicit_scalar_o2o_citations"
    ]
    generic = [i for i in issues if i.issue_id == "json-reference-contract"]
    assert len(typed) == 11
    assert len(generic) == 1
    assert "exactly its two columns" in generic[0].message


def test_unknown_provenance_is_not_silently_erased(tmp_path):
    _, schema, _, blueprint, issue = fixture(
        tmp_path, citations=["column:t2.l", "column:t2.r", "evidence-invented"]
    )
    assert issue.observed["invalid_citations"] == ["evidence-invented"]
    assert citation_only_repair_plan(schema, blueprint, [issue]) is None
    revised = blueprint.model_copy(deep=True)
    revised.object_to_object_mappings[0].relation_source.evidence_references = [
        "column:t2.l",
        "column:t2.r",
    ]
    with pytest.raises(ValueError, match="exactly match"):
        validate_citation_only_component_change(schema, blueprint, revised, [issue])
