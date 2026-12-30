"""Citation-only repair never changes endpoint identity, meaning or membership gates."""

from app.domain.models import RepairPlan, ReviseBlueprintComponentsOperation
from app.evidence.signatures import stable_signature
from app.validation.explicit_o2o import (
    ExplicitRelationCitationError,
    explicit_relation_citation_details,
    validate_explicit_relation_source,
)


def explicit_o2o_components(blueprint):
    """Use the existing component-key ordering, retaining parallel role handles."""
    counts = {}
    for mapping in blueprint.object_to_object_mappings:
        base = f"o2o:{mapping.source_object_type}:{mapping.target_object_type}"
        ordinal = counts[base] = counts.get(base, 0) + 1
        yield (base if ordinal == 1 else f"{base}:{ordinal}"), mapping


def scoped_citation_mapping(schema, blueprint, issue):
    observed = issue.observed if isinstance(issue.observed, dict) else {}
    if (
        issue.code != "json_reference_contract_invalid"
        or observed.get("contract_kind") != "explicit_scalar_o2o_citations"
        or len(issue.affected_mapping_ids) != 1
    ):
        return None
    signature = observed.get("mapping_signature")
    matches = [
        (key, mapping)
        for key, mapping in explicit_o2o_components(blueprint)
        if stable_signature(mapping) == signature
    ]
    # A signature must uniquely name the current component AND its existing
    # supplied handle. Exact duplicate mappings and stale/reordered handles stay
    # ineligible; parallel roles with distinct full signatures remain addressable.
    if len(matches) != 1 or matches[0][0] != issue.affected_mapping_ids[0]:
        return None
    mapping = matches[0][1]
    if mapping is None or mapping.relation_source is None:
        return None
    try:
        validate_explicit_relation_source(schema, mapping)
    except ExplicitRelationCitationError:
        return mapping
    except (ValueError, KeyError):
        pass
    return None


def citation_only_correction(schema, mapping):
    source = mapping.relation_source
    if source is None:
        return None
    details = explicit_relation_citation_details(schema, source)
    # Existing exact local citations are mandatory. Never invent missing evidence
    # or interpret a foreign-table/probe citation as endpoint membership proof.
    if not (
        set(details["required_local_column_citations"])
        <= set(source.evidence_references)
        and details["invalid_citations"]
    ):
        return None
    invalid = set(details["invalid_citations"])
    # A deterministic metadata correction may remove ONLY exact inspected
    # column handles. Unknown strings/probes/aliases remain blocking; never
    # silently erase potentially forged provenance to pass validation.
    inspected_columns = {
        f"column:{table.name}.{column.name}"
        for table in schema.tables
        for column in table.columns
    }
    if not invalid <= inspected_columns:
        return None
    revised = mapping.model_copy(deep=True)
    revised.relation_source.evidence_references = [
        key for key in source.evidence_references if key not in invalid
    ]
    try:
        validate_explicit_relation_source(schema, revised)
    except (ValueError, KeyError):
        return None
    return revised


def citation_only_repair_plan(schema, blueprint, issues):
    replacements, issue_ids, evidence = [], [], set()
    components = list(explicit_o2o_components(blueprint))
    seen = set()
    for issue in issues:
        mapping = scoped_citation_mapping(schema, blueprint, issue)
        revised = (
            citation_only_correction(schema, mapping) if mapping is not None else None
        )
        if revised is None:
            continue
        matches = [key for key, value in components if value is mapping]
        if len(matches) != 1 or matches[0] in seen:
            continue
        seen.add(matches[0])
        replacements.append(
            {"component_key": matches[0], "value": revised.model_dump(mode="json")}
        )
        issue_ids.append(issue.issue_id)
        evidence.update(
            explicit_relation_citation_details(schema, mapping.relation_source)[
                "required_local_column_citations"
            ]
        )
    if not replacements:
        return None
    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason=(
            "Remove only unrelated source-contract citations already accompanied "
            "by both inspected local endpoint columns."
        ),
        triggering_issue_ids=issue_ids,
        operations=[
            ReviseBlueprintComponentsOperation(
                operation="revise_blueprint_components",
                before_signature=stable_signature(blueprint),
                replacements=replacements,
                evidence_ids=sorted(evidence),
                reason=(
                    "Citation-only source-contract correction; "
                    "no mapping or membership changes."
                ),
            )
        ],
    )


def validate_citation_only_component_change(schema, before, after, issues):
    eligible = {
        stable_signature(mapping)
        for issue in issues
        if (mapping := scoped_citation_mapping(schema, before, issue)) is not None
    }
    if not eligible:
        return
    original = before.model_dump(mode="json")
    candidate = after.model_dump(mode="json")
    if len(original["object_to_object_mappings"]) != len(
        candidate["object_to_object_mappings"]
    ):
        raise ValueError("Citation repair cannot add or remove relations.")
    changed = False
    for old, new in zip(
        original["object_to_object_mappings"],
        candidate["object_to_object_mappings"],
        strict=True,
    ):
        if old == new:
            continue
        if stable_signature(old) not in eligible or new.get("relation_source") is None:
            raise ValueError(
                "Citation repair can only edit its uniquely identified source contract."
            )
        from app.domain.models import ObjectObjectMapping

        expected = citation_only_correction(
            schema, ObjectObjectMapping.model_validate(old)
        )
        if expected is None or new != expected.model_dump(mode="json"):
            raise ValueError(
                "Citation repair must exactly match the "
                "inspected-column-only correction."
            )
        validate_explicit_relation_source(
            schema, ObjectObjectMapping.model_validate(new)
        )
        new["relation_source"]["evidence_references"] = old["relation_source"][
            "evidence_references"
        ]
        changed = True
    if not changed or candidate != original:
        raise ValueError(
            "Citation repair must preserve every field except targeted "
            "source evidence references."
        )
