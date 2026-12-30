from __future__ import annotations

import copy

import pytest
from experiments.benchmarks.pilot_order_to_cash.scoring_v3 import (
    load_semantic_registry,
)
from experiments.evaluation.semantic_alignment import (
    AttributeEvidence,
    InstanceEvidence,
    SemanticEquivalenceRegistry,
    TypePairEvidence,
    _encode_type_pair_weights,
    _maximum_weight_assignment,
    align_attributes,
    align_instances,
    align_types,
    canonical_relation_key,
    normalize_label,
)
from pydantic import ValidationError


def _instance(
    identifier: str,
    type_label: str,
    *,
    table: str | None = None,
    key: str | None = None,
    timestamp: str | None = None,
    structural_features: list[str] | None = None,
) -> InstanceEvidence:
    return InstanceEvidence(
        instance_id=identifier,
        type_label=type_label,
        source_table=table,
        source_key=key,
        timestamp=timestamp,
        structural_features=structural_features or [],
    )


def test_label_normalization_and_registry_synonyms_are_deterministic() -> None:
    registry = load_semantic_registry()

    assert normalize_label("  Sales_Order--Created ") == "sales order created"
    assert (
        registry.match_concept(
            "event_types", "Sales_Order-Created", scope="pilot_order_to_cash"
        ).concept_id
        == "event:order-created"
    )
    assert (
        registry.match_concept(
            "object_types", "Line Item", scope="pilot_order_to_cash"
        ).concept_id
        == "object:order-item"
    )


def test_registry_rejects_active_label_and_direction_conflicts() -> None:
    registry = load_semantic_registry()
    payload = registry.model_dump(mode="json")
    conflicting = copy.deepcopy(payload["object_types"][0])
    conflicting["rule_id"] = "conflict-rule"
    conflicting["concept_id"] = "object:other-customer"
    payload["object_types"].append(conflicting)

    with pytest.raises(ValidationError, match="conflicting active object_types"):
        SemanticEquivalenceRegistry.model_validate(payload)

    payload = registry.model_dump(mode="json")
    payload["o2o_relations"][0]["inverse_labels"].append("places")
    with pytest.raises(ValidationError, match="forward/inverse collision"):
        SemanticEquivalenceRegistry.model_validate(payload)


def test_registry_order_does_not_change_digest_or_matches() -> None:
    registry = load_semantic_registry()
    payload = registry.model_dump(mode="json")
    for category in (
        "processes",
        "event_types",
        "object_types",
        "attributes",
        "e2o_roles",
        "o2o_relations",
    ):
        payload[category] = list(reversed(payload[category]))
    reordered = SemanticEquivalenceRegistry.model_validate(payload)

    assert reordered.digest() == registry.digest()
    assert reordered.match_concept(
        "event_types", "Shipment Sent", scope="pilot_order_to_cash"
    ) == registry.match_concept(
        "event_types", "Shipment Sent", scope="pilot_order_to_cash"
    )


def test_instance_alignment_prioritizes_unique_provenance_over_labels() -> None:
    reference = [
        _instance("ref-a", "Order Created", table="orders", key="O1"),
        _instance("ref-b", "Order Confirmed", table="orders", key="O2"),
    ]
    prediction = [
        _instance("pred-z", "Semantically Similar", table="orders", key="O2"),
        _instance("pred-y", "Entirely Renamed", table="orders", key="O1"),
    ]

    result = align_instances(prediction, reference)

    assert result.mapping == {"pred-y": "ref-a", "pred-z": "ref-b"}
    assert all(
        item.evidence_level == "source_provenance"
        for item in result.decisions
        if item.status == "aligned"
    )


def test_similar_names_with_different_provenance_are_not_equated() -> None:
    result = align_instances(
        [_instance("prediction", "Order Created", table="orders", key="P9")],
        [_instance("reference", "Order Creation", table="orders", key="R1")],
    )

    assert result.mapping == {}
    assert result.unmatched_prediction_ids == ["prediction"]


def test_ambiguous_fingerprints_are_not_randomly_matched() -> None:
    prediction = [
        _instance(
            "p1",
            "A",
            timestamp="2026-01-01T00:00:00Z",
            structural_features=["e2o-object:o1"],
        ),
        _instance(
            "p2",
            "A",
            timestamp="2026-01-01T00:00:00Z",
            structural_features=["e2o-object:o1"],
        ),
    ]
    reference = [
        _instance(
            "r1",
            "B",
            timestamp="2026-01-01T00:00:00Z",
            structural_features=["e2o-object:o1"],
        ),
        _instance(
            "r2",
            "B",
            timestamp="2026-01-01T00:00:00Z",
            structural_features=["e2o-object:o1"],
        ),
    ]

    first = align_instances(prediction, reference)
    second = align_instances(reversed(prediction), reversed(reference))

    assert first.mapping == second.mapping == {}
    assert first.ambiguous_count == second.ambiguous_count == 1
    assert first.decisions == second.decisions


def test_timestamp_alone_is_not_accepted_as_an_instance_fingerprint() -> None:
    result = align_instances(
        [_instance("p1", "Renamed", timestamp="2026-01-01T00:00:00Z")],
        [_instance("r1", "Reference", timestamp="2026-01-01T00:00:00Z")],
    )

    assert result.mapping == {}
    assert result.unmatched_prediction_ids == ["p1"]


def test_missing_provenance_uses_exact_identifier_only_when_unique() -> None:
    result = align_instances(
        [_instance("shared-id", "Renamed")],
        [_instance("shared-id", "Reference")],
    )

    assert result.mapping == {"shared-id": "shared-id"}
    assert result.decisions[0].evidence_level == "exact_identifier"


def test_global_type_alignment_handles_renames_and_object_types() -> None:
    registry = load_semantic_registry()
    reference = [
        _instance("r1", "Order", table="orders", key="1"),
        _instance("r2", "Payment", table="payments", key="2"),
    ]
    prediction = [
        _instance("p1", "CommercialDocument", table="orders", key="1"),
        _instance("p2", "SettlementRecord", table="payments", key="2"),
    ]
    instances = align_instances(prediction, reference)

    result = align_types(
        prediction,
        reference,
        instances.mapping,
        registry,
        "object_types",
        scope="pilot_order_to_cash",
    )

    assert result.mapping == {
        "CommercialDocument": "Order",
        "SettlementRecord": "Payment",
    }
    assert not result.globally_ambiguous


def test_type_pair_f1_remains_primary_above_one_hundred_thousand_instances() -> None:
    """Large absolute overlaps must not reverse the declared type-pair objective."""

    more_overlap_lower_f1 = TypePairEvidence(
        prediction_type="Prediction",
        reference_type="LargeReference",
        aligned_instance_overlap=50_000,
        source_provenance_overlap=50_000,
        prediction_instance_count=100_000,
        reference_instance_count=1_000_000,
        instance_overlap_f1=100_000 / 1_100_000,
        registry_concept_match=False,
        structural_jaccard=0.0,
        integer_weight=0,
    )
    less_overlap_higher_f1 = TypePairEvidence(
        prediction_type="Prediction",
        reference_type="FocusedReference",
        aligned_instance_overlap=40_000,
        source_provenance_overlap=40_000,
        prediction_instance_count=100_000,
        reference_instance_count=40_000,
        instance_overlap_f1=80_000 / 140_000,
        registry_concept_match=False,
        structural_jaccard=0.0,
        integer_weight=0,
    )
    evidence = {
        (0, 0): more_overlap_lower_f1,
        (0, 1): less_overlap_higher_f1,
    }

    old_fixed_scale_weights = [
        round(pair.instance_overlap_f1 * 1_000_000_000_000)
        + pair.source_provenance_overlap * 1_000_000_000
        + pair.aligned_instance_overlap * 1_000_000
        for pair in evidence.values()
    ]
    assert old_fixed_scale_weights[0] > old_fixed_scale_weights[1]

    weights = _encode_type_pair_weights(evidence, row_count=1, column_count=2)
    assignment, _ = _maximum_weight_assignment(
        [[weights[(0, 0)], weights[(0, 1)]]]
    )

    assert less_overlap_higher_f1.instance_overlap_f1 > 0.5
    assert more_overlap_lower_f1.aligned_instance_overlap > 40_000
    assert assignment[0] == 1


def test_type_split_and_merge_do_not_create_a_perfect_bijection() -> None:
    registry = load_semantic_registry()
    reference_split = [
        _instance(f"r{i}", "Order", table="orders", key=str(i)) for i in range(4)
    ]
    prediction_split = [
        _instance(f"p{i}", "OrderHead", table="orders", key=str(i)) for i in range(2)
    ] + [
        _instance(f"p{i}", "OrderTail", table="orders", key=str(i)) for i in range(2, 4)
    ]
    instances = align_instances(prediction_split, reference_split)
    split = align_types(
        prediction_split,
        reference_split,
        instances.mapping,
        registry,
        "object_types",
        scope="pilot_order_to_cash",
    )

    reference_merge = [
        _instance("r-order", "Order", table="records", key="1"),
        _instance("r-invoice", "Invoice", table="records", key="2"),
    ]
    prediction_merge = [
        _instance("p1", "Document", table="records", key="1"),
        _instance("p2", "Document", table="records", key="2"),
    ]
    merge_instances = align_instances(prediction_merge, reference_merge)
    merge = align_types(
        prediction_merge,
        reference_merge,
        merge_instances.mapping,
        registry,
        "object_types",
        scope="pilot_order_to_cash",
    )

    assert len(split.mapping) < 2
    assert split.globally_ambiguous
    assert merge.mapping == {}
    assert merge.globally_ambiguous
    assert any(item.status in {"ambiguous", "unmatched"} for item in merge.decisions)


def test_attribute_alignment_uses_owner_lineage_and_values() -> None:
    registry = load_semantic_registry()
    prediction = [
        AttributeEvidence(
            attribute_name="gross_value",
            owner_type="SalesDoc",
            source_lineage="orders.total_amount",
            observed_values=["10.00", "20.00"],
        )
    ]
    reference = [
        AttributeEvidence(
            attribute_name="total_amount",
            owner_type="Order",
            source_lineage="orders.total_amount",
            observed_values=["10.00", "20.00"],
        )
    ]

    result = align_attributes(
        prediction,
        reference,
        {"SalesDoc": "Order"},
        registry,
        scope="pilot_order_to_cash",
    )

    assert result.mapping == {"SalesDoc\x1fgross_value": "Order\x1ftotal_amount"}
    evidence = result.decisions[0].pair_evidence
    assert evidence is not None and evidence.lineage_match
    assert evidence.value_jaccard == 1.0


def test_low_cardinality_value_without_lineage_or_registry_does_not_align() -> None:
    registry = load_semantic_registry()
    result = align_attributes(
        [
            AttributeEvidence(
                attribute_name="enabled_flag",
                owner_type="Order",
                observed_values=["1"],
            )
        ],
        [
            AttributeEvidence(
                attribute_name="priority_flag",
                owner_type="Order",
                observed_values=["1"],
            )
        ],
        {"Order": "Order"},
        registry,
        scope="pilot_order_to_cash",
    )

    assert result.mapping == {}
    decision = next(item for item in result.decisions if item.pair_evidence is not None)
    assert decision.pair_evidence is not None
    assert decision.pair_evidence.value_jaccard == 1.0


def test_registered_inverse_is_canonical_but_unregistered_inverse_is_not() -> None:
    registry = load_semantic_registry()

    registered = canonical_relation_key(
        "payment-1",
        "invoice-1",
        "settles",
        registry,
        source_object_concept="object:payment",
        target_object_concept="object:invoice",
        scope="pilot_order_to_cash",
    )
    unregistered = canonical_relation_key(
        "payment-1",
        "invoice-1",
        "clears debt for",
        registry,
        source_object_concept="object:payment",
        target_object_concept="object:invoice",
        scope="pilot_order_to_cash",
    )

    assert registered == (
        "invoice-1",
        "payment-1",
        "o2o:invoice-settled-by-payment",
    )
    assert unregistered is None
