"""Require one interpretation for repeated uses of the same source clock."""

from app.domain.models import ValidationIssue
from app.validation.expression_joins import untransformed_value_column


def inconsistent_time_contracts(blueprint):
    clocks = {}
    for mapping in blueprint.event_mappings:
        contract = mapping.time_contract
        reference = untransformed_value_column(mapping.timestamp_expression)
        # Different transformations can legitimately use different encodings.
        if not contract or reference is None:
            continue
        table, column = reference
        basis = (
            contract.encoding, contract.timezone, contract.format, contract.origin,
            contract.timezone_basis, contract.serialization_coordinate,
        )
        prior = clocks.setdefault((table, column), (basis, mapping.event_type))
        if prior[0] != basis:
            yield ValidationIssue(
                issue_id=f"time-contract-conflict:{mapping.event_type}",
                category="blueprint_consistency_validation",
                severity="error",
                code="source_time_contract_conflict",
                stage="agent3_blueprint",
                message=(
                    f"{table}.{column} has conflicting time interpretations "
                    f"in {prior[1]} and {mapping.event_type}."
                ),
                affected_artifact="extraction_blueprint",
                affected_mapping_ids=[
                    "event_mapping:" + prior[1],
                    "event_mapping:" + mapping.event_type,
                ],
                suggested_repair_target="agent3_blueprint",
                likely_root_cause="agent3_mapping",
                supported_repair_strategies=["targeted_llm_patch", "human_review"],
                observed={"source_column": f"{table}.{column}"},
                blocking=True,
            )
