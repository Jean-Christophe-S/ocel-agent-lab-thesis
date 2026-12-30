"""Merge small model revisions while the controller owns preserved components."""

from copy import deepcopy

from pydantic import Field, GetJsonSchemaHandler, ValidationError, model_validator
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema

from app.agents.base import StructuredOutputValidationError
from app.domain.models import (
    ArtifactModel,
    AttributeMapping,
    BlueprintComponentPatch,
    BlueprintComponentReplacement,
    CoverageDecision,
    EventIdentityRule,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    JoinPath,
    ObjectMapping,
    ObjectObjectMapping,
)
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    EvidenceNeed,
    PartialBlueprintProposal,
)
from app.evidence.signatures import stable_signature

ComponentReplacement = BlueprintComponentReplacement

_COMPONENT_MODELS = {
    "object": ObjectMapping,
    "event": EventMapping,
    "e2o": EventObjectMapping,
    "o2o": ObjectObjectMapping,
    "attribute": AttributeMapping,
    "join": JoinPath,
    "identity_rule": EventIdentityRule,
    "coverage_decision": CoverageDecision,
}
_STRING_COMPONENT_KINDS = {"filter", "assumption", "uncertainty", "scope"}


def _revision_components(proposal):
    from app.evidence.agent3_loop import (
        Agent3ComponentConflictError,
        Agent3EvidenceLoopError,
        _component_payloads,
    )

    try:
        return _component_payloads(proposal)
    except Agent3ComponentConflictError as exc:
        raise StructuredOutputValidationError(
            list(exc.messages),
            correction_context={"conflicting_component_keys": list(exc.component_keys)},
        ) from exc
    except Agent3EvidenceLoopError as exc:
        raise ValueError(str(exc)) from exc


class BlueprintDelta(BlueprintComponentPatch):
    evidence_needs: list[EvidenceNeed] = Field(default_factory=list, max_length=3)
    unresolved_decisions: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    finalize: bool = False
    rationale: str

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        schema = handler(schema)
        # Generate all value models together so Pydantic owns shared/colliding refs.
        typed_values = handler(
            core_schema.tuple_schema(
                [model.__pydantic_core_schema__ for model in _COMPONENT_MODELS.values()]
            )
        )["prefixItems"]
        values = dict(zip(_COMPONENT_MODELS, typed_values, strict=True))
        values.update(
            {kind: {"type": "string"} for kind in sorted(_STRING_COMPONENT_KINDS)}
        )
        for field, selector in (
            ("additions", "kind"),
            ("replacements", "component_key"),
        ):
            items = schema["properties"][field]["items"]
            # Do not change the inherited patch models' shared definitions.
            item_schema = deepcopy(handler.resolve_ref_schema(items))
            item_schema["properties"]["value"] = {
                "description": (
                    "Complete component value matching the selector in oneOf."
                )
            }
            allowed = (
                item_schema["properties"]["kind"]["enum"]
                if field == "additions"
                else values
            )
            item_schema["oneOf"] = [
                {
                    "properties": {
                        selector: (
                            {"const": kind}
                            if selector == "kind"
                            else {
                                # Match exactly the prefix used by split(":", 1).
                                "pattern": f"^{kind}(?::|(?![\\s\\S]))"
                            }
                        ),
                        "value": values[kind],
                    },
                    "required": [selector, "value"],
                }
                for kind in allowed
            ]
            schema["properties"][field]["items"] = item_schema
        return schema

    @model_validator(mode="after")
    def validate_component_values(self):
        changes = [
            (("additions", i, "value"), a.kind, a.value)
            for i, a in enumerate(self.additions)
        ]
        changes.extend(
            (("replacements", i, "value"), r.component_key.split(":", 1)[0], r.value)
            for i, r in enumerate(self.replacements)
        )
        errors = []
        for location, kind, value in changes:
            try:
                if kind in _COMPONENT_MODELS:
                    _COMPONENT_MODELS[kind].model_validate(value)
                elif kind in _STRING_COMPONENT_KINDS:
                    if not isinstance(value, str):
                        raise ValueError(f"{kind} component requires a string value.")
                else:
                    raise ValueError(f"Unknown blueprint component kind: {kind}")
            except ValidationError as exc:
                errors.extend(
                    {**error, "loc": (*location, *error["loc"])}
                    for error in exc.errors(include_url=False)
                )
            except ValueError as exc:
                errors.append(
                    {
                        "type": "value_error",
                        "loc": location,
                        "input": value,
                        "ctx": {"error": exc},
                    }
                )
        if errors:
            raise ValidationError.from_exception_data(type(self).__name__, errors)

        return self


class BlueprintDraft(ArtifactModel):
    partial_blueprint_proposal: PartialBlueprintProposal
    evidence_needs: list[EvidenceNeed] = Field(default_factory=list, max_length=3)
    unresolved_decisions: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    finalize: bool = False
    rationale: str

    def to_envelope(self, signature: str) -> BlueprintPlanningEnvelope:
        data = self.partial_blueprint_proposal.model_dump()
        return BlueprintPlanningEnvelope(
            plan_id="plan-" + stable_signature(data).removeprefix("sha256:")[:20],
            input_artifact_signature=signature,
            partial_blueprint_proposal=self.partial_blueprint_proposal,
            executable_blueprint=(
                ExtractionBlueprint.model_validate(data)
                if self.finalize and not any(n.blocking for n in self.evidence_needs)
                else None
            ),
            evidence_needs=self.evidence_needs,
            unresolved_decisions=self.unresolved_decisions,
            evidence_ids=self.evidence_ids,
            summary_ids=self.summary_ids,
            rationale=self.rationale,
        )


def merge_delta(
    current: BlueprintPlanningEnvelope, delta: BlueprintDelta, input_signature: str
) -> BlueprintPlanningEnvelope:
    before = _revision_components(current.partial_blueprint_proposal)
    components = dict(before)
    keys = [change.component_key for change in delta.replacements]
    if len(keys) != len(set(keys)):
        raise ValueError("A component can only be replaced once per revision.")
    removed = {item.component_key for item in delta.removals}
    if len(removed) != len(delta.removals) or removed & set(keys):
        raise ValueError("Duplicate or conflicting component edits.")
    for key in removed:
        if key not in before or key == "scope":
            raise ValueError("Cannot remove an unknown component or selected scope.")
        del components[key]
    for change in delta.replacements:
        if change.component_key not in before:
            raise ValueError("Revision must reference a supplied component key.")
        if change.value is None:
            raise ValueError("Evidence revisions cannot delete components.")
        kind = change.component_key.split(":", 1)[0]
        identity_fields = {
            "identity_rule": ["canonical_event_type"],
            "coverage_decision": ["item_id"],
            "object": ["object_type"],
            "event": ["event_type"],
            "e2o": ["event_type", "object_type"],
            "o2o": ["source_object_type", "target_object_type"],
            "attribute": ["target_scope", "target_type", "attribute_name"],
            "join": ["name"],
        }.get(kind, [])
        original = before[change.component_key]
        if (kind == "filter" and change.value != original) or any(
            not isinstance(change.value, dict)
            or original.get(field) != change.value.get(field)
            for field in identity_fields
        ):
            raise ValueError("A replacement cannot alter component identity.")
        components[change.component_key] = change.value
    data = {"target_process": current.partial_blueprint_proposal.target_process}
    fields = {
        "identity_rule": "event_identity_rules",
        "coverage_decision": "coverage_decisions",
        "object": "object_mappings",
        "event": "event_mappings",
        "e2o": "event_to_object_mappings",
        "o2o": "object_to_object_mappings",
        "attribute": "attribute_mappings",
        "join": "join_paths",
        "filter": "filters",
        "assumption": "assumptions",
        "uncertainty": "uncertainties",
    }
    for key, value in components.items():
        if key == "scope":
            data["extraction_scope"] = value
        else:
            kind = key.split(":", 1)[0]
            values = data.setdefault(fields[kind], [])
            # Two explicitly replaced caveats can converge on identical text.
            # Coalesce only exact explanatory notes, never executable facts.
            if kind not in {"assumption", "uncertainty"} or value not in values:
                values.append(value)
    # Check replacements before additions: identities cannot be changed implicitly.
    replaced = PartialBlueprintProposal.model_validate(data)
    replaced_components = _revision_components(replaced)

    added_count = 0
    for addition in delta.additions:
        values = data.setdefault(fields[addition.kind], [])
        # Repeating an exact explanatory note is an idempotent operation, not
        # a second mapping. Keep the original note and its component identity.
        # Filters, mappings and even slightly different notes remain strict.
        if addition.kind in {"assumption", "uncertainty"} and addition.value in values:
            continue
        values.append(addition.value)
        added_count += 1
    proposal = PartialBlueprintProposal.model_validate(data)
    try:
        after = _revision_components(proposal)
    except StructuredOutputValidationError as exc:
        context = exc.correction_context or {}
        conflicting_keys = context.get("conflicting_component_keys", [])
        exc.correction_context = {
            **context,
            "current_component_keys": sorted(before),
            "current_components": {
                key: before[key] for key in conflicting_keys if key in before
            },
            "instructions": (
                "Correct all reported conflicts together. Existing component keys "
                "cannot be additions. To extend an existing object with another "
                "supported reference source, use a complete typed replacement "
                "preserving its existing reference_sources and unrelated facts. "
                "For a new key repeated within this response, supply one coherent "
                "addition. Do not rename identities or delete supported mappings "
                "to bypass uniqueness. Inventory keys are not source evidence; "
                "all ordinary source and acceptance checks still apply."
            ),
        }
        raise
    # Mapping additions stay unique; only exact explanatory note repeats above
    # are idempotent. Never drop a preserved mapping or relax its source proof.
    if len(after) != len(replaced_components) + added_count:
        raise ValueError("Component additions must be unique.")
    changed = sorted(
        key for key in before.keys() | after.keys() if before.get(key) != after.get(key)
    )
    executable = (
        ExtractionBlueprint.model_validate(proposal.model_dump())
        if delta.finalize and not any(n.blocking for n in delta.evidence_needs)
        else None
    )
    return BlueprintPlanningEnvelope(
        plan_id="plan-" + stable_signature(data).removeprefix("sha256:")[:20],
        input_artifact_signature=input_signature,
        partial_blueprint_proposal=proposal,
        executable_blueprint=executable,
        evidence_needs=delta.evidence_needs,
        unresolved_decisions=delta.unresolved_decisions,
        revised_component_keys=changed,
        preserved_component_keys=sorted(set(before) - set(changed)),
        evidence_ids=delta.evidence_ids,
        summary_ids=delta.summary_ids,
        rationale=delta.rationale,
    )
