"""Supplement existing acquisition rounds with bounded raw-tuple proof work."""

from app.agents.occurrence_associations import occurrence_association_recipes
from app.evidence.models import EvidenceNeed, EvidencePriority, EvidenceStage
from app.evidence.profiling import EvidenceProfilingError
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.validation.expression_joins import untransformed_value_column

MAX_SUPPLEMENTAL_REQUESTS = 4
_UNMET_REASONS = {
    "previously_attempted": (
        "Already attempted; only verified saved results can certify the association."
    ),
    "scheduled_by_existing_need": (
        "An ordinary need already schedules this proof; "
        "result and certification are pending."
    ),
    "deferred_no_fresh_acquisition_round": (
        "No existing fresh acquisition round; "
        "no extra round or provider call is opened."
    ),
    "deferred_request_cap": (
        "The existing round or four-request supplemental cap is full."
    ),
    "deferred_hard_budget": (
        "Remaining hard resources cannot admit this proof "
        "after reserving all ordinary requests."
    ),
    "queued": (
        "Acquisition is pending; a successful probe alone "
        "does not certify an association."
    ),
    "deferred_unsupported_probe": (
        "The typed profiler rejected this supplemental proof; ordinary work continues."
    ),
}


def supplement_association_proofs(
    *,
    schema,
    selection,
    proposal,
    profiler,
    catalog,
    policy,
    checkpoint,
    budget,
    ordinary_requests,
    run_id,
    dataset_id,
    dataset_hash,
):
    """Never add a round/provider call, replace ordinary work or certify a match.

    Only existing typed probes are planned here. Actual acquisition, source
    binding, budgets and persistence remain the normal evidence service's job.
    Certification still requires its saved full pairs in verified_associations.
    """
    diagnostics = {
        "strategy": "bounded_association_proofs@1",
        "provider_calls_added": 0,
        "source_identity_certified": False,
        "supplemental_request_cap": MAX_SUPPLEMENTAL_REQUESTS,
        "obligations": [],
    }
    if not policy.enabled or not policy.adaptive_evidence_enabled:
        diagnostics["status"] = "disabled"
        return [], [], diagnostics
    seen = set(checkpoint.seen_request_signatures)
    ordinary_signatures = {evidence_request_signature(r) for r in ordinary_requests}
    available = budget.remaining().model_dump()
    # Preserve the ordinary round's complete worst-case admission first.
    for request in ordinary_requests:
        for resource in available:
            available[resource] -= getattr(request.budget_request, resource)
    slots = max(0, policy.max_requests_per_round - len(ordinary_requests))
    supplemental_plans, supplemental_needs = [], []
    local = set()
    for recipe in occurrence_association_recipes(schema, selection, proposal):
        anchor = recipe["canonical_source_table"]
        secondary = recipe["association_source_table"]
        events = [m for m in proposal.event_mappings if m.source_table == anchor]
        if (
            len(events) != 1
            or events[0].time_contract is None
            or events[0].exclude_if_coincident_with is not None
            or any(m.source_table == secondary for m in proposal.event_mappings)
        ):
            continue  # Do not merge independent secondary events or choose a clock.
        if events[0].where_condition and (
            events[0].where_condition.strip()
            != events[0].timestamp_expression + " IS NOT NULL"
        ):
            continue
        edges = _mapped_declared_edges(schema, proposal, secondary, recipe)
        if not edges:
            continue
        definitions = list(recipe["verification_probes"])
        definitions.extend(
            {
                "question_type": "source_overlap",
                "tables": [secondary, edge["target_table"]],
                "columns": {
                    secondary: edge["source_columns"],
                    edge["target_table"]: edge["target_columns"],
                },
                "expected_result_shape": "relation_metrics",
            }
            for edge in edges
        )
        for definition in definitions:
            need = EvidenceNeed(
                **definition,
                need_id="association-proof-"
                + stable_signature(definition).removeprefix("sha256:")[:24],
                stage=EvidenceStage.AGENT_3,
                requesting_component="occurrence_association_proof",
                question=(
                    "Does the complete raw tuple select one canonical row "
                    "and preserve its additional source references?"
                ),
                rationale=(
                    "The selected source has a sample-grounded association recipe. "
                    "Existence alone does not prove complete target uniqueness; "
                    "bounded or ambiguous results remain unresolved."
                ),
                decision_to_support=(
                    "Acquire functional source proof for the existing deterministic "
                    "association controller; do not invent an event "
                    "or semantic identity."
                ),
                priority=EvidencePriority.HIGH,
                blocking=False,
            )
            try:
                plan = profiler.plan_tier2(
                    need=need,
                    catalog=catalog,
                    policy=policy,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    dataset_hash=dataset_hash,
                )
            except EvidenceProfilingError:
                diagnostics["obligations"].append(
                    {
                        "origin": "deterministic_controller",
                        "need_id": need.need_id,
                        "canonical_source_table": anchor,
                        "association_source_table": secondary,
                        "probe_type": need.question_type.value,
                        "status": "deferred_unsupported_probe",
                    }
                )
                continue
            request = plan.requests[0]
            signature = evidence_request_signature(request)
            if signature in local:
                continue
            local.add(signature)
            entry = {
                "origin": "deterministic_controller",
                "need_id": need.need_id,
                "request_signature": signature,
                "canonical_source_table": anchor,
                "association_source_table": secondary,
                "probe_type": request.probe_type.value,
            }
            diagnostics["obligations"].append(entry)
            if signature in seen:
                entry["status"] = "previously_attempted"
                continue  # A seen signature is never promoted to certified proof.
            if signature in ordinary_signatures:
                entry["status"] = "scheduled_by_existing_need"
                continue
            if not ordinary_requests:
                entry["status"] = "deferred_no_fresh_acquisition_round"
                continue
            if len(supplemental_plans) >= min(MAX_SUPPLEMENTAL_REQUESTS, slots):
                entry["status"] = "deferred_request_cap"
                continue
            if any(
                getattr(request.budget_request, resource) > remaining
                for resource, remaining in available.items()
            ):
                entry["status"] = "deferred_hard_budget"
                continue
            for resource in available:
                available[resource] -= getattr(request.budget_request, resource)
            entry["status"] = "queued"
            entry["request_id"] = request.request_id
            supplemental_plans.append(plan)
            supplemental_needs.append(need)
    diagnostics["queued_request_count"] = len(supplemental_plans)
    for entry in diagnostics["obligations"]:
        entry["unmet_reason"] = _UNMET_REASONS[entry["status"]]
    diagnostics["status"] = "queued" if supplemental_plans else "no_supplemental_work"
    return supplemental_plans, supplemental_needs, diagnostics


def _mapped_declared_edges(schema, proposal, secondary, recipe):
    edges = []
    for edge in recipe["additional_association_edges"]:
        target = edge["target_table"]
        if len(edge["source_columns"]) != 1:
            continue
        declared = any(
            fk.source_table == secondary
            and fk.target_table == target
            and fk.source_columns == edge["source_columns"]
            and fk.target_columns == edge["target_columns"]
            for fk in [*schema.foreign_keys, *schema.get_table(secondary).foreign_keys]
        )
        if not declared or set(schema.get_table(target).primary_key) != set(
            edge["target_columns"]
        ):
            continue
        if any(
            obj.source_table == target
            and not obj.reference_sources
            and untransformed_value_column(obj.object_id_expression)
            == (target, edge["target_columns"][0])
            for obj in proposal.object_mappings
        ):
            edges.append(edge)
    return edges
