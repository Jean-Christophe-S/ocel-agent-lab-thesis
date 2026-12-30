"""Deterministic, evidence-grounded semantic alignment primitives.

The module deliberately contains no LLM, embedding, edit-distance, or benchmark-
specific matching.  It turns reviewed registry rules and record-level provenance
into auditable one-to-one alignments.  Callers decide which aligned facts are
eligible for a primary score.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


RuleStatus = Literal["accepted", "ambiguous", "deprecated", "rejected"]
RuleBasis = Literal[
    "schema_evidence",
    "business_documentation",
    "reviewed_reference",
    "protocol_decision",
    "development_benchmark",
]
ConceptCategory = Literal[
    "processes",
    "event_types",
    "object_types",
    "attributes",
    "e2o_roles",
]
AlignmentStatus = Literal["aligned", "ambiguous", "unmatched"]
MatchLevel = Literal["semantic", "canonical", "exact"]


def normalize_label(value: Any) -> str:
    """Apply only protocol-declared lexical normalization, never fuzzy matching."""

    rendered = str(value).strip().casefold()
    rendered = re.sub(r"[\s_-]+", " ", rendered)
    return " ".join(rendered.split())


def normalize_identifier(value: Any) -> str:
    return str(value).strip()


def normalize_timestamp(value: Any) -> str:
    rendered = str(value).strip()
    return rendered.replace("+00:00", "Z")


class RegistryModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SemanticConceptRule(RegistryModel):
    rule_id: str = Field(min_length=1)
    concept_id: str = Field(min_length=1)
    canonical_label: str = Field(min_length=1)
    accepted_labels: list[str] = Field(default_factory=list)
    basis: RuleBasis
    provenance: list[str] = Field(min_length=1)
    status: RuleStatus = "accepted"
    scope: list[str] = Field(default_factory=lambda: ["*"])

    @model_validator(mode="after")
    def validate_labels(self) -> SemanticConceptRule:
        labels = [self.canonical_label, *self.accepted_labels]
        normalized = [normalize_label(label) for label in labels]
        if any(not label for label in normalized):
            raise ValueError(f"empty normalized label in rule {self.rule_id}")
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"duplicate normalized label in rule {self.rule_id}")
        return self


class O2ORelationConceptRule(RegistryModel):
    rule_id: str = Field(min_length=1)
    concept_id: str = Field(min_length=1)
    canonical_forward_label: str = Field(min_length=1)
    forward_labels: list[str] = Field(default_factory=list)
    inverse_labels: list[str] = Field(default_factory=list)
    source_object_concepts: list[str] = Field(default_factory=list)
    target_object_concepts: list[str] = Field(default_factory=list)
    basis: RuleBasis
    provenance: list[str] = Field(min_length=1)
    status: RuleStatus = "accepted"
    scope: list[str] = Field(default_factory=lambda: ["*"])

    @model_validator(mode="after")
    def validate_predicates(self) -> O2ORelationConceptRule:
        forward = [
            normalize_label(self.canonical_forward_label),
            *(normalize_label(label) for label in self.forward_labels),
        ]
        inverse = [normalize_label(label) for label in self.inverse_labels]
        if not all(forward) or not all(inverse):
            raise ValueError(f"empty normalized predicate in rule {self.rule_id}")
        if len(forward) != len(set(forward)):
            raise ValueError(f"duplicate forward predicate in rule {self.rule_id}")
        if len(inverse) != len(set(inverse)):
            raise ValueError(f"duplicate inverse predicate in rule {self.rule_id}")
        collisions = set(forward) & set(inverse)
        if collisions:
            raise ValueError(
                f"forward/inverse collision in rule {self.rule_id}: "
                + ", ".join(sorted(collisions))
            )
        return self


class SemanticEquivalenceRegistry(RegistryModel):
    registry_id: str = Field(min_length=1)
    registry_version: str = Field(min_length=1)
    protocol_version: str = Field(min_length=1)
    frozen_before_formal_evaluation: bool
    development_status: str = Field(min_length=1)
    processes: list[SemanticConceptRule] = Field(default_factory=list)
    event_types: list[SemanticConceptRule] = Field(default_factory=list)
    object_types: list[SemanticConceptRule] = Field(default_factory=list)
    attributes: list[SemanticConceptRule] = Field(default_factory=list)
    e2o_roles: list[SemanticConceptRule] = Field(default_factory=list)
    o2o_relations: list[O2ORelationConceptRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_registry(self) -> SemanticEquivalenceRegistry:
        rules: list[SemanticConceptRule | O2ORelationConceptRule] = [
            *self.processes,
            *self.event_types,
            *self.object_types,
            *self.attributes,
            *self.e2o_roles,
            *self.o2o_relations,
        ]
        _require_unique("rule_id", [rule.rule_id for rule in rules])
        for category in (
            "processes",
            "event_types",
            "object_types",
            "attributes",
            "e2o_roles",
        ):
            category_rules = getattr(self, category)
            _require_unique(
                f"{category} concept_id",
                [rule.concept_id for rule in category_rules],
            )
            active_labels: dict[str, str] = {}
            for rule in category_rules:
                if rule.status != "accepted":
                    continue
                for label in [rule.canonical_label, *rule.accepted_labels]:
                    key = normalize_label(label)
                    owner = active_labels.get(key)
                    if owner is not None and owner != rule.concept_id:
                        raise ValueError(
                            f"conflicting active {category} label {label!r}: "
                            f"{owner} and {rule.concept_id}"
                        )
                    active_labels[key] = rule.concept_id
        _require_unique(
            "o2o relation concept_id",
            [rule.concept_id for rule in self.o2o_relations],
        )
        predicate_owners: dict[str, tuple[str, str]] = {}
        for rule in self.o2o_relations:
            if rule.status != "accepted":
                continue
            directions = {
                "forward": [rule.canonical_forward_label, *rule.forward_labels],
                "inverse": rule.inverse_labels,
            }
            for direction, labels in directions.items():
                for label in labels:
                    key = normalize_label(label)
                    owner = predicate_owners.get(key)
                    current = (rule.concept_id, direction)
                    if owner is not None and owner != current:
                        raise ValueError(
                            f"conflicting active O2O predicate {label!r}: "
                            f"{owner} and {current}"
                        )
                    predicate_owners[key] = current
        return self

    @classmethod
    def load(cls, path: Path) -> SemanticEquivalenceRegistry:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(payload)

    def digest(self) -> str:
        payload = self.model_dump(mode="json")
        for category in (
            "processes",
            "event_types",
            "object_types",
            "attributes",
            "e2o_roles",
            "o2o_relations",
        ):
            payload[category] = sorted(
                payload[category], key=lambda item: item["rule_id"]
            )
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"

    def match_concept(
        self,
        category: ConceptCategory,
        label: Any,
        *,
        scope: str = "*",
    ) -> ConceptMatch:
        key = normalize_label(label)
        candidates = []
        for rule in getattr(self, category):
            if not _scope_applies(rule.scope, scope):
                continue
            labels = {
                normalize_label(rule.canonical_label),
                *(normalize_label(item) for item in rule.accepted_labels),
            }
            if key in labels:
                candidates.append(rule)
        accepted = [rule for rule in candidates if rule.status == "accepted"]
        if len(accepted) == 1:
            rule = accepted[0]
            exact = key == normalize_label(rule.canonical_label)
            return ConceptMatch(
                status="exact" if exact else "registered",
                input_label=str(label),
                normalized_label=key,
                concept_id=rule.concept_id,
                canonical_label=rule.canonical_label,
                rule_id=rule.rule_id,
                basis=rule.basis,
                provenance=rule.provenance,
            )
        if candidates:
            return ConceptMatch(
                status="ambiguous",
                input_label=str(label),
                normalized_label=key,
                candidate_rule_ids=sorted(rule.rule_id for rule in candidates),
            )
        return ConceptMatch(
            status="unregistered",
            input_label=str(label),
            normalized_label=key,
        )

    def match_o2o(
        self,
        predicate: Any,
        *,
        source_object_concept: str | None = None,
        target_object_concept: str | None = None,
        scope: str = "*",
    ) -> RelationMatch:
        key = normalize_label(predicate)
        candidates: list[tuple[O2ORelationConceptRule, str]] = []
        for rule in self.o2o_relations:
            if not _scope_applies(rule.scope, scope):
                continue
            forward = {
                normalize_label(rule.canonical_forward_label),
                *(normalize_label(item) for item in rule.forward_labels),
            }
            inverse = {normalize_label(item) for item in rule.inverse_labels}
            direction = (
                "forward" if key in forward else "inverse" if key in inverse else None
            )
            if direction is None:
                continue
            if direction == "forward":
                source_ok = _endpoint_applies(
                    rule.source_object_concepts, source_object_concept
                )
                target_ok = _endpoint_applies(
                    rule.target_object_concepts, target_object_concept
                )
            else:
                source_ok = _endpoint_applies(
                    rule.target_object_concepts, source_object_concept
                )
                target_ok = _endpoint_applies(
                    rule.source_object_concepts, target_object_concept
                )
            if source_ok and target_ok:
                candidates.append((rule, direction))
        accepted = [item for item in candidates if item[0].status == "accepted"]
        if len(accepted) == 1:
            rule, direction = accepted[0]
            return RelationMatch(
                status="registered",
                input_predicate=str(predicate),
                normalized_predicate=key,
                concept_id=rule.concept_id,
                canonical_forward_label=rule.canonical_forward_label,
                direction=direction,
                rule_id=rule.rule_id,
                basis=rule.basis,
                provenance=rule.provenance,
            )
        if candidates:
            return RelationMatch(
                status="ambiguous",
                input_predicate=str(predicate),
                normalized_predicate=key,
                candidate_rule_ids=sorted(rule.rule_id for rule, _ in candidates),
            )
        return RelationMatch(
            status="unregistered",
            input_predicate=str(predicate),
            normalized_predicate=key,
        )


class ConceptMatch(RegistryModel):
    status: Literal["exact", "registered", "ambiguous", "unregistered"]
    input_label: str
    normalized_label: str
    concept_id: str | None = None
    canonical_label: str | None = None
    rule_id: str | None = None
    basis: RuleBasis | None = None
    provenance: list[str] = Field(default_factory=list)
    candidate_rule_ids: list[str] = Field(default_factory=list)


class RelationMatch(RegistryModel):
    status: Literal["registered", "ambiguous", "unregistered"]
    input_predicate: str
    normalized_predicate: str
    concept_id: str | None = None
    canonical_forward_label: str | None = None
    direction: Literal["forward", "inverse"] | None = None
    rule_id: str | None = None
    basis: RuleBasis | None = None
    provenance: list[str] = Field(default_factory=list)
    candidate_rule_ids: list[str] = Field(default_factory=list)


class InstanceEvidence(RegistryModel):
    instance_id: str = Field(min_length=1)
    type_label: str = Field(min_length=1)
    source_table: str | None = None
    source_key: str | None = None
    correspondence_key: str | None = None
    timestamp: str | None = None
    stable_attributes: dict[str, str] = Field(default_factory=dict)
    structural_features: list[str] = Field(default_factory=list)


class InstanceAlignmentDecision(RegistryModel):
    prediction_id: str | None = None
    reference_id: str | None = None
    status: AlignmentStatus
    evidence_level: Literal[
        "source_provenance",
        "correspondence_key",
        "stable_fingerprint",
        "exact_identifier",
        "none",
    ]
    reason: str
    match_levels: list[MatchLevel] = Field(default_factory=list)
    evidence_key: list[str] = Field(default_factory=list)
    candidate_prediction_ids: list[str] = Field(default_factory=list)
    candidate_reference_ids: list[str] = Field(default_factory=list)


class InstanceAlignmentResult(RegistryModel):
    mapping: dict[str, str]
    decisions: list[InstanceAlignmentDecision]
    aligned_count: int = Field(ge=0)
    ambiguous_count: int = Field(ge=0)
    unmatched_prediction_ids: list[str]
    unmatched_reference_ids: list[str]


class TypePairEvidence(RegistryModel):
    prediction_type: str
    reference_type: str
    aligned_instance_overlap: int = Field(ge=0)
    source_provenance_overlap: int = Field(ge=0)
    prediction_instance_count: int = Field(ge=0)
    reference_instance_count: int = Field(ge=0)
    instance_overlap_f1: float = Field(ge=0.0, le=1.0)
    registry_concept_match: bool
    structural_jaccard: float = Field(ge=0.0, le=1.0)
    prediction_structural_features: list[str] = Field(default_factory=list)
    reference_structural_features: list[str] = Field(default_factory=list)
    integer_weight: int = Field(ge=0)
    registry_rule_ids: list[str] = Field(default_factory=list)


class TypeAlignmentDecision(RegistryModel):
    prediction_type: str | None = None
    reference_type: str | None = None
    status: AlignmentStatus
    reason: str
    match_levels: list[MatchLevel] = Field(default_factory=list)
    pair_evidence: TypePairEvidence | None = None
    tied_alternatives: list[str] = Field(default_factory=list)


class TypeAlignmentResult(RegistryModel):
    mapping: dict[str, str]
    decisions: list[TypeAlignmentDecision]
    maximum_weight: int = Field(ge=0)
    globally_ambiguous: bool
    matching_rule: str = (
        "exact lexicographic maximum-weight one-to-one bipartite assignment; the "
        "sum of pair-level instance F1 is primary, followed by provenance-aligned "
        "instances, aligned instances, reviewed registry equivalence, and structural "
        "Jaccard; globally tied edges receive no semantic credit"
    )
    objective_priority: list[str] = Field(
        default_factory=lambda: [
            "pair_instance_f1",
            "provenance_aligned_instances",
            "aligned_instances",
            "registry_concept_matches",
            "structural_jaccard",
        ]
    )
    weight_encoding: str = (
        "exact rational units with assignment-size-bounded dynamic radices"
    )


class AttributeEvidence(RegistryModel):
    attribute_name: str = Field(min_length=1)
    owner_type: str = Field(min_length=1)
    source_lineage: str | None = None
    observed_values: list[str] = Field(default_factory=list)
    semantic_role: str | None = None
    temporal_behavior: str | None = None

    @property
    def evidence_id(self) -> str:
        return f"{self.owner_type}\x1f{self.attribute_name}"


class AttributePairEvidence(RegistryModel):
    prediction_attribute: str
    reference_attribute: str
    owner_aligned: bool
    lineage_match: bool
    value_jaccard: float = Field(ge=0.0, le=1.0)
    registry_concept_match: bool
    semantic_role_match: bool
    temporal_behavior_match: bool
    prediction_lineage: str | None = None
    reference_lineage: str | None = None
    prediction_value_count: int = Field(ge=0)
    reference_value_count: int = Field(ge=0)
    integer_weight: int = Field(ge=0)
    registry_rule_ids: list[str] = Field(default_factory=list)


class AttributeAlignmentDecision(RegistryModel):
    prediction_attribute: str | None = None
    reference_attribute: str | None = None
    status: AlignmentStatus
    reason: str
    match_levels: list[MatchLevel] = Field(default_factory=list)
    pair_evidence: AttributePairEvidence | None = None
    tied_alternatives: list[str] = Field(default_factory=list)


class AttributeAlignmentResult(RegistryModel):
    mapping: dict[str, str]
    decisions: list[AttributeAlignmentDecision]
    maximum_weight: int = Field(ge=0)
    globally_ambiguous: bool
    matching_rule: str = (
        "maximum-weight one-to-one assignment within aligned owners; exact source "
        "lineage and observed-value overlap precede reviewed registry aliases; ties "
        "receive no semantic credit"
    )


class AlignmentAuditReport(RegistryModel):
    schema_version: str = "semantic-alignment-audit-v1"
    scorer_protocol_version: str
    registry_id: str
    registry_version: str
    registry_digest: str
    event_instances: InstanceAlignmentResult
    object_instances: InstanceAlignmentResult
    event_types: TypeAlignmentResult
    object_types: TypeAlignmentResult
    event_attributes: AttributeAlignmentResult
    object_attributes: AttributeAlignmentResult


def align_instances(
    prediction: Iterable[InstanceEvidence],
    reference: Iterable[InstanceEvidence],
) -> InstanceAlignmentResult:
    """Align instances by successively weaker, unique, deterministic evidence."""

    prediction_records = list(prediction)
    reference_records = list(reference)
    predicted = {item.instance_id: item for item in prediction_records}
    expected = {item.instance_id: item for item in reference_records}
    if len(predicted) != len(prediction_records):
        raise ValueError("prediction instance IDs must be unique")
    if len(expected) != len(reference_records):
        raise ValueError("reference instance IDs must be unique")
    remaining_prediction = set(predicted)
    remaining_reference = set(expected)
    mapping: dict[str, str] = {}
    decisions: list[InstanceAlignmentDecision] = []
    strategies = (
        ("source_provenance", _source_key),
        ("correspondence_key", _correspondence_key),
        ("stable_fingerprint", _stable_fingerprint),
        ("exact_identifier", _exact_identifier_key),
    )
    ambiguous_groups: dict[
        tuple[str, tuple[str, ...]], tuple[list[str], list[str]]
    ] = {}
    for level, key_function in strategies:
        prediction_index = _instance_index(
            (predicted[item] for item in remaining_prediction), key_function
        )
        reference_index = _instance_index(
            (expected[item] for item in remaining_reference), key_function
        )
        for key in sorted(set(prediction_index) & set(reference_index)):
            prediction_ids = sorted(prediction_index[key])
            reference_ids = sorted(reference_index[key])
            if len(prediction_ids) == len(reference_ids) == 1:
                prediction_id = prediction_ids[0]
                reference_id = reference_ids[0]
                mapping[prediction_id] = reference_id
                remaining_prediction.remove(prediction_id)
                remaining_reference.remove(reference_id)
                decisions.append(
                    InstanceAlignmentDecision(
                        prediction_id=prediction_id,
                        reference_id=reference_id,
                        status="aligned",
                        evidence_level=level,
                        reason=f"unique {level.replace('_', ' ')} correspondence",
                        match_levels=[
                            "semantic",
                            *(
                                ["canonical", "exact"]
                                if prediction_id == reference_id
                                else []
                            ),
                        ],
                        evidence_key=list(key),
                    )
                )
            elif prediction_ids and reference_ids:
                ambiguous_groups[(level, key)] = (prediction_ids, reference_ids)
    covered_prediction: set[str] = set()
    covered_reference: set[str] = set()
    for (level, key), (prediction_ids, reference_ids) in sorted(
        ambiguous_groups.items()
    ):
        unresolved_prediction = sorted(set(prediction_ids) & remaining_prediction)
        unresolved_reference = sorted(set(reference_ids) & remaining_reference)
        if not unresolved_prediction or not unresolved_reference:
            continue
        covered_prediction.update(unresolved_prediction)
        covered_reference.update(unresolved_reference)
        decisions.append(
            InstanceAlignmentDecision(
                status="ambiguous",
                evidence_level=level,
                reason="evidence does not establish a unique one-to-one correspondence",
                evidence_key=list(key),
                candidate_prediction_ids=unresolved_prediction,
                candidate_reference_ids=unresolved_reference,
            )
        )
    for prediction_id in sorted(remaining_prediction - covered_prediction):
        decisions.append(
            InstanceAlignmentDecision(
                prediction_id=prediction_id,
                status="unmatched",
                evidence_level="none",
                reason="no reviewed or record-level evidence established correspondence",
            )
        )
    for reference_id in sorted(remaining_reference - covered_reference):
        decisions.append(
            InstanceAlignmentDecision(
                reference_id=reference_id,
                status="unmatched",
                evidence_level="none",
                reason="no prediction instance had sufficient correspondence evidence",
            )
        )
    decisions.sort(
        key=lambda item: (
            item.status,
            item.prediction_id or "",
            item.reference_id or "",
            item.evidence_level,
            item.evidence_key,
        )
    )
    return InstanceAlignmentResult(
        mapping=dict(sorted(mapping.items())),
        decisions=decisions,
        aligned_count=len(mapping),
        ambiguous_count=sum(item.status == "ambiguous" for item in decisions),
        unmatched_prediction_ids=sorted(remaining_prediction),
        unmatched_reference_ids=sorted(remaining_reference),
    )


def align_types(
    prediction: Iterable[InstanceEvidence],
    reference: Iterable[InstanceEvidence],
    instance_mapping: Mapping[str, str],
    registry: SemanticEquivalenceRegistry,
    category: Literal["event_types", "object_types"],
    *,
    scope: str = "*",
    instance_evidence_levels: Mapping[str, str] | None = None,
) -> TypeAlignmentResult:
    """Globally align type labels using a maximum-weight bijective assignment."""

    predicted = list(prediction)
    expected = list(reference)
    prediction_types = sorted({item.type_label for item in predicted})
    reference_types = sorted({item.type_label for item in expected})
    prediction_by_type = _records_by_type(predicted)
    reference_by_type = _records_by_type(expected)
    evidence_levels = instance_evidence_levels or {}
    evidence: dict[tuple[int, int], TypePairEvidence] = {}
    for prediction_index, prediction_type in enumerate(prediction_types):
        prediction_records = prediction_by_type[prediction_type]
        for reference_index, reference_type in enumerate(reference_types):
            reference_records = reference_by_type[reference_type]
            reference_instance_ids = {
                candidate.instance_id for candidate in reference_records
            }
            overlap = sum(
                1
                for item in prediction_records
                if instance_mapping.get(item.instance_id)
                in reference_instance_ids
            )
            provenance_overlap = sum(
                1
                for item in prediction_records
                if instance_mapping.get(item.instance_id)
                in reference_instance_ids
                and evidence_levels.get(item.instance_id) == "source_provenance"
            )
            overlap_f1 = _f1(
                overlap,
                len(prediction_records) - overlap,
                len(reference_records) - overlap,
            )
            prediction_match = registry.match_concept(
                category, prediction_type, scope=scope
            )
            reference_match = registry.match_concept(
                category, reference_type, scope=scope
            )
            registry_match = bool(
                prediction_match.concept_id
                and prediction_match.concept_id == reference_match.concept_id
            )
            prediction_structure = {
                feature
                for item in prediction_records
                for feature in item.structural_features
            }
            reference_structure = {
                feature
                for item in reference_records
                for feature in item.structural_features
            }
            structural = _jaccard(prediction_structure, reference_structure)
            pair = TypePairEvidence(
                prediction_type=prediction_type,
                reference_type=reference_type,
                aligned_instance_overlap=overlap,
                source_provenance_overlap=provenance_overlap,
                prediction_instance_count=len(prediction_records),
                reference_instance_count=len(reference_records),
                instance_overlap_f1=overlap_f1,
                registry_concept_match=registry_match,
                structural_jaccard=structural,
                prediction_structural_features=sorted(prediction_structure),
                reference_structural_features=sorted(reference_structure),
                integer_weight=0,
                registry_rule_ids=sorted(
                    {
                        item
                        for item in (
                            prediction_match.rule_id,
                            reference_match.rule_id,
                        )
                        if item is not None
                    }
                ),
            )
            evidence[(prediction_index, reference_index)] = pair
    weights = _encode_type_pair_weights(
        evidence,
        row_count=len(prediction_types),
        column_count=len(reference_types),
    )
    evidence = {
        key: pair.model_copy(update={"integer_weight": weights[key]})
        for key, pair in evidence.items()
    }
    matrix = [
        [
            weights[(prediction_index, reference_index)]
            for reference_index in range(len(reference_types))
        ]
        for prediction_index in range(len(prediction_types))
    ]
    assignment, maximum_weight = _maximum_weight_assignment(matrix)
    tied_edges: dict[int, set[int]] = defaultdict(set)
    for prediction_index, reference_index in assignment.items():
        if prediction_index >= len(prediction_types) or reference_index >= len(
            reference_types
        ):
            continue
        alternative, alternative_weight = _maximum_weight_assignment(
            matrix, forbidden={(prediction_index, reference_index)}
        )
        if alternative_weight == maximum_weight and alternative != assignment:
            tied_edges[prediction_index].add(reference_index)
            alternative_reference = alternative.get(prediction_index)
            if alternative_reference is not None and alternative_reference < len(
                reference_types
            ):
                tied_edges[prediction_index].add(alternative_reference)
    mapping: dict[str, str] = {}
    decisions: list[TypeAlignmentDecision] = []
    matched_references: set[int] = set()
    for prediction_index, prediction_type in enumerate(prediction_types):
        reference_index = assignment.get(prediction_index)
        if reference_index is None or reference_index >= len(reference_types):
            decisions.append(
                TypeAlignmentDecision(
                    prediction_type=prediction_type,
                    status="unmatched",
                    reason="maximum-weight bijection assigns this type to a dummy node",
                )
            )
            continue
        pair = evidence[(prediction_index, reference_index)]
        if pair.integer_weight == 0:
            decisions.append(
                TypeAlignmentDecision(
                    prediction_type=prediction_type,
                    reference_type=reference_types[reference_index],
                    status="unmatched",
                    reason="no instance, registry, or structural evidence supports the pair",
                    pair_evidence=pair,
                )
            )
            continue
        matched_references.add(reference_index)
        if prediction_index in tied_edges:
            alternatives = sorted(
                reference_types[index]
                for index in tied_edges[prediction_index]
                if index < len(reference_types)
            )
            decisions.append(
                TypeAlignmentDecision(
                    prediction_type=prediction_type,
                    reference_type=reference_types[reference_index],
                    status="ambiguous",
                    reason="multiple global bijections have identical maximum evidence",
                    pair_evidence=pair,
                    tied_alternatives=alternatives,
                )
            )
            continue
        reference_type = reference_types[reference_index]
        mapping[prediction_type] = reference_type
        decisions.append(
            TypeAlignmentDecision(
                prediction_type=prediction_type,
                reference_type=reference_type,
                status="aligned",
                reason="unique edge in the maximum-weight global bijection",
                match_levels=[
                    "semantic",
                    *(["canonical"] if pair.registry_concept_match else []),
                    *(["exact"] if prediction_type == reference_type else []),
                ],
                pair_evidence=pair,
            )
        )
    for reference_index, reference_type in enumerate(reference_types):
        if reference_index not in matched_references:
            decisions.append(
                TypeAlignmentDecision(
                    reference_type=reference_type,
                    status="unmatched",
                    reason="no uniquely supported prediction type was assigned",
                )
            )
    decisions.sort(
        key=lambda item: (
            item.status,
            item.prediction_type or "",
            item.reference_type or "",
        )
    )
    return TypeAlignmentResult(
        mapping=dict(sorted(mapping.items())),
        decisions=decisions,
        maximum_weight=maximum_weight,
        globally_ambiguous=bool(tied_edges),
    )


def align_attributes(
    prediction: Iterable[AttributeEvidence],
    reference: Iterable[AttributeEvidence],
    owner_type_mapping: Mapping[str, str],
    registry: SemanticEquivalenceRegistry,
    *,
    scope: str = "*",
) -> AttributeAlignmentResult:
    """Align attributes only when owner and deterministic evidence support it."""

    predicted = sorted(prediction, key=lambda item: item.evidence_id)
    expected = sorted(reference, key=lambda item: item.evidence_id)
    prediction_ids = [item.evidence_id for item in predicted]
    reference_ids = [item.evidence_id for item in expected]
    _require_unique("prediction attribute evidence_id", prediction_ids)
    _require_unique("reference attribute evidence_id", reference_ids)
    matrix: list[list[int]] = []
    evidence: dict[tuple[int, int], AttributePairEvidence] = {}
    for prediction_index, prediction_item in enumerate(predicted):
        row = []
        for reference_index, reference_item in enumerate(expected):
            owner_aligned = (
                owner_type_mapping.get(prediction_item.owner_type)
                == reference_item.owner_type
            )
            lineage_match = bool(
                prediction_item.source_lineage
                and reference_item.source_lineage
                and normalize_label(prediction_item.source_lineage)
                == normalize_label(reference_item.source_lineage)
            )
            value_jaccard = _jaccard(
                {
                    normalize_identifier(value)
                    for value in prediction_item.observed_values
                },
                {
                    normalize_identifier(value)
                    for value in reference_item.observed_values
                },
            )
            prediction_match = registry.match_concept(
                "attributes", prediction_item.attribute_name, scope=scope
            )
            reference_match = registry.match_concept(
                "attributes", reference_item.attribute_name, scope=scope
            )
            registry_match = bool(
                prediction_match.concept_id
                and prediction_match.concept_id == reference_match.concept_id
            )
            semantic_role_match = bool(
                prediction_item.semantic_role
                and reference_item.semantic_role
                and prediction_item.semantic_role == reference_item.semantic_role
            )
            temporal_behavior_match = bool(
                prediction_item.temporal_behavior
                and reference_item.temporal_behavior
                and prediction_item.temporal_behavior
                == reference_item.temporal_behavior
            )
            # Values corroborate a match but cannot create one: common constants
            # and low-cardinality domains are not identity evidence.
            supported = owner_aligned and (lineage_match or registry_match)
            weight = (
                1_000_000_000
                + int(lineage_match) * 10_000_000
                + int(registry_match) * 1_000_000
                + int(semantic_role_match) * 100_000
                + int(temporal_behavior_match) * 10_000
                + round(value_jaccard * 100)
                if supported
                else 0
            )
            evidence[(prediction_index, reference_index)] = AttributePairEvidence(
                prediction_attribute=prediction_item.evidence_id,
                reference_attribute=reference_item.evidence_id,
                owner_aligned=owner_aligned,
                lineage_match=lineage_match,
                value_jaccard=value_jaccard,
                registry_concept_match=registry_match,
                semantic_role_match=semantic_role_match,
                temporal_behavior_match=temporal_behavior_match,
                prediction_lineage=prediction_item.source_lineage,
                reference_lineage=reference_item.source_lineage,
                prediction_value_count=len(set(prediction_item.observed_values)),
                reference_value_count=len(set(reference_item.observed_values)),
                integer_weight=weight,
                registry_rule_ids=sorted(
                    {
                        rule_id
                        for rule_id in (
                            prediction_match.rule_id,
                            reference_match.rule_id,
                        )
                        if rule_id is not None
                    }
                ),
            )
            row.append(weight)
        matrix.append(row)
    assignment, maximum_weight = _maximum_weight_assignment(matrix)
    tied: dict[int, set[int]] = defaultdict(set)
    for prediction_index, reference_index in assignment.items():
        if prediction_index >= len(predicted) or reference_index >= len(expected):
            continue
        alternative, alternative_weight = _maximum_weight_assignment(
            matrix, forbidden={(prediction_index, reference_index)}
        )
        if alternative_weight == maximum_weight and alternative != assignment:
            tied[prediction_index].add(reference_index)
            alternative_reference = alternative.get(prediction_index)
            if alternative_reference is not None and alternative_reference < len(
                expected
            ):
                tied[prediction_index].add(alternative_reference)
    mapping: dict[str, str] = {}
    decisions: list[AttributeAlignmentDecision] = []
    matched_reference: set[int] = set()
    for prediction_index, prediction_item in enumerate(predicted):
        reference_index = assignment.get(prediction_index)
        if reference_index is None or reference_index >= len(expected):
            decisions.append(
                AttributeAlignmentDecision(
                    prediction_attribute=prediction_item.evidence_id,
                    status="unmatched",
                    reason="maximum-weight assignment uses a dummy node",
                )
            )
            continue
        pair = evidence[(prediction_index, reference_index)]
        if pair.integer_weight == 0:
            decisions.append(
                AttributeAlignmentDecision(
                    prediction_attribute=prediction_item.evidence_id,
                    reference_attribute=expected[reference_index].evidence_id,
                    status="unmatched",
                    reason="owner, lineage, values, and registry do not ground a match",
                    pair_evidence=pair,
                )
            )
            continue
        matched_reference.add(reference_index)
        if prediction_index in tied:
            decisions.append(
                AttributeAlignmentDecision(
                    prediction_attribute=prediction_item.evidence_id,
                    reference_attribute=expected[reference_index].evidence_id,
                    status="ambiguous",
                    reason="multiple global attribute assignments have equal evidence",
                    pair_evidence=pair,
                    tied_alternatives=sorted(
                        expected[index].evidence_id for index in tied[prediction_index]
                    ),
                )
            )
            continue
        mapping[prediction_item.evidence_id] = expected[reference_index].evidence_id
        decisions.append(
            AttributeAlignmentDecision(
                prediction_attribute=prediction_item.evidence_id,
                reference_attribute=expected[reference_index].evidence_id,
                status="aligned",
                reason="unique evidence-grounded assignment within the aligned owner",
                match_levels=[
                    "semantic",
                    *(["canonical"] if pair.registry_concept_match else []),
                    *(
                        ["exact"]
                        if prediction_item.evidence_id
                        == expected[reference_index].evidence_id
                        else []
                    ),
                ],
                pair_evidence=pair,
            )
        )
    for reference_index, reference_item in enumerate(expected):
        if reference_index not in matched_reference:
            decisions.append(
                AttributeAlignmentDecision(
                    reference_attribute=reference_item.evidence_id,
                    status="unmatched",
                    reason="no uniquely supported prediction attribute was assigned",
                )
            )
    decisions.sort(
        key=lambda item: (
            item.status,
            item.prediction_attribute or "",
            item.reference_attribute or "",
        )
    )
    return AttributeAlignmentResult(
        mapping=dict(sorted(mapping.items())),
        decisions=decisions,
        maximum_weight=maximum_weight,
        globally_ambiguous=bool(tied),
    )


def canonical_relation_key(
    source: str,
    target: str,
    predicate: str,
    registry: SemanticEquivalenceRegistry,
    *,
    source_object_concept: str | None = None,
    target_object_concept: str | None = None,
    scope: str = "*",
) -> tuple[str, str, str] | None:
    match = registry.match_o2o(
        predicate,
        source_object_concept=source_object_concept,
        target_object_concept=target_object_concept,
        scope=scope,
    )
    if match.status != "registered" or match.concept_id is None:
        return None
    if match.direction == "inverse":
        source, target = target, source
    return source, target, match.concept_id


def _require_unique(name: str, values: list[str]) -> None:
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate {name}: {', '.join(duplicates)}")


def _scope_applies(scopes: list[str], scope: str) -> bool:
    return "*" in scopes or scope in scopes


def _endpoint_applies(allowed: list[str], actual: str | None) -> bool:
    return not allowed or actual is None or actual in allowed


def _source_key(item: InstanceEvidence) -> tuple[str, ...] | None:
    if item.source_table is None or item.source_key is None:
        return None
    return normalize_label(item.source_table), normalize_identifier(item.source_key)


def _correspondence_key(item: InstanceEvidence) -> tuple[str, ...] | None:
    if item.correspondence_key is None:
        return None
    return (normalize_identifier(item.correspondence_key),)


def _stable_fingerprint(item: InstanceEvidence) -> tuple[str, ...] | None:
    parts = []
    if item.timestamp is not None:
        parts.append(f"time={normalize_timestamp(item.timestamp)}")
    parts.extend(
        f"{normalize_label(key)}={normalize_identifier(value)}"
        for key, value in sorted(item.stable_attributes.items())
    )
    parts.extend(f"structure={value}" for value in sorted(item.structural_features))
    if item.stable_attributes:
        return tuple(parts)
    if item.timestamp is not None and item.structural_features:
        return tuple(parts)
    return None


def _exact_identifier_key(item: InstanceEvidence) -> tuple[str, ...]:
    return (normalize_identifier(item.instance_id),)


def _instance_index(
    records: Iterable[InstanceEvidence],
    key_function: Any,
) -> dict[tuple[str, ...], list[str]]:
    result: defaultdict[tuple[str, ...], list[str]] = defaultdict(list)
    for item in sorted(records, key=lambda record: record.instance_id):
        key = key_function(item)
        if key is not None:
            result[key].append(item.instance_id)
    return dict(result)


def _records_by_type(
    records: Iterable[InstanceEvidence],
) -> dict[str, list[InstanceEvidence]]:
    result: defaultdict[str, list[InstanceEvidence]] = defaultdict(list)
    for item in records:
        result[item.type_label].append(item)
    return dict(result)


def _f1(true_positive: int, false_positive: int, false_negative: int) -> float:
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else (1.0 if false_negative == 0 else 0.0)
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else (1.0 if false_positive == 0 else 0.0)
    )
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


def _fraction_units(
    values: Mapping[tuple[int, int], Fraction],
) -> dict[tuple[int, int], int]:
    """Represent a finite set of rational values on one exact integer scale."""

    denominator = 1
    for value in values.values():
        denominator = math.lcm(denominator, value.denominator)
    return {
        key: value.numerator * (denominator // value.denominator)
        for key, value in values.items()
    }


def _encode_type_pair_weights(
    evidence: Mapping[tuple[int, int], TypePairEvidence],
    *,
    row_count: int,
    column_count: int,
) -> dict[tuple[int, int], int]:
    """Encode the documented type-alignment objective exactly.

    The Hungarian solver accepts one integer per edge. Pair F1 and structural
    Jaccard are first represented as exact rational units. Each higher-priority
    component is then combined with a radix larger than the greatest possible
    sum of all already-encoded lower-priority evidence in any assignment. This
    is equivalent to lexicographically maximizing the aggregate component vector
    and makes no assumption about dataset cardinality.
    """

    if not evidence:
        return {}
    assignment_cardinality = min(row_count, column_count)
    pair_f1 = {
        key: (
            Fraction(
                2 * pair.aligned_instance_overlap,
                pair.prediction_instance_count + pair.reference_instance_count,
            )
            if pair.prediction_instance_count + pair.reference_instance_count
            else Fraction(0)
        )
        for key, pair in evidence.items()
    }
    structural_jaccard = {}
    for key, pair in evidence.items():
        prediction_features = set(pair.prediction_structural_features)
        reference_features = set(pair.reference_structural_features)
        union = prediction_features | reference_features
        structural_jaccard[key] = (
            Fraction(len(prediction_features & reference_features), len(union))
            if union
            else Fraction(0)
        )

    components = [
        _fraction_units(pair_f1),
        {key: pair.source_provenance_overlap for key, pair in evidence.items()},
        {key: pair.aligned_instance_overlap for key, pair in evidence.items()},
        {key: int(pair.registry_concept_match) for key, pair in evidence.items()},
        _fraction_units(structural_jaccard),
    ]
    encoded = components[-1]
    for higher_priority in reversed(components[:-1]):
        lower_assignment_bound = assignment_cardinality * max(
            encoded.values(), default=0
        )
        radix = lower_assignment_bound + 1
        encoded = {
            key: higher_priority[key] * radix + encoded[key] for key in evidence
        }
    return encoded


def _maximum_weight_assignment(
    matrix: list[list[int]],
    *,
    forbidden: set[tuple[int, int]] | None = None,
) -> tuple[dict[int, int], int]:
    """Return a deterministic maximum-weight square-padded Hungarian matching."""

    row_count = len(matrix)
    column_count = max((len(row) for row in matrix), default=0)
    size = max(row_count, column_count)
    if size == 0:
        return {}, 0
    forbidden = forbidden or set()
    maximum = max((value for row in matrix for value in row), default=0)
    impossible = maximum + 10**15
    costs = [[maximum for _ in range(size)] for _ in range(size)]
    for row in range(row_count):
        for column in range(len(matrix[row])):
            costs[row][column] = (
                impossible
                if (row, column) in forbidden
                else maximum - matrix[row][column]
            )
    # Hungarian algorithm for minimum-cost assignment (1-indexed potentials).
    u = [0] * (size + 1)
    v = [0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for row in range(1, size + 1):
        p[0] = row
        column0 = 0
        minimum = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = math.inf
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = costs[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    way[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    assignment = {
        p[column] - 1: column - 1 for column in range(1, size + 1) if p[column] > 0
    }
    total = 0
    for row, column in assignment.items():
        if row < row_count and column < len(matrix[row]):
            if (row, column) in forbidden:
                return assignment, -1
            total += matrix[row][column]
    return assignment, total
