from app.agents.base import (
    AgentExecutionError,
    BaseAgent,
    StructuredOutputValidationError,
)
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.agents.execution_checks import execution_check_contract
from app.agents.identity_aliases import identity_alias_work
from app.agents.o2o_planning import o2o_decision_work
from app.agents.occurrence_clocks import occurrence_clock_work
from app.agents.occurrence_identity import occurrence_identity_work
from app.agents.qualifier_review import qualifier_decision_work
from app.domain.extraction_input import extraction_input_payload
from app.domain.models import (
    AttributeMapping,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessSelection,
    SchemaContext,
    SchemaEvidenceCatalog,
)
from app.domain.source_identity import composite_key_recipes
from app.domain.source_lookups import source_lookup_recipes
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    CompactEvidenceBundle,
    PartialBlueprintProposal,
)
from app.evidence.signatures import stable_signature
from app.validation.activity_granularity import activity_preservation_work
from app.validation.clock_hypotheses import (
    CLOCK_INTERPRETATION_GUIDANCE,
    clock_hypothesis_context,
)
from app.validation.schema_evidence import build_schema_evidence_catalog


def _checked_need_contract(envelope, schema, catalog, selection):
    # Validate before leaving the structured-response boundary, so malformed
    # optional metadata gets the existing single correction instead of a crash
    # at the later evidence-loop boundary. This does not relax source checks.
    from app.evidence.agent3_loop import Agent3PlanValidationError, _validate_needs

    try:
        _validate_needs(envelope, schema, catalog, selection)
    except Agent3PlanValidationError as exc:
        raise StructuredOutputValidationError(
            [str(exc)], correction_context={
                "contract_error_code": exc.code,
                "instruction": (
                    "Correct the typed evidence-need contract. Copy decision_item_ids "
                    "only from supplied coverage/activity work item IDs. They are "
                    "optional: leave them empty when no exact item was supplied; "
                    "real tables and columns still bind the probe. Do not invent "
                    "IDs from a timestamp/column name, weaken a real blocker, "
                    "remove mappings or fabricate evidence to fix metadata."
                ),
            },
        ) from exc
    return envelope


class BlueprintAgent(BaseAgent):
    """Agent 3: turn the chosen process into an extraction blueprint artifact."""

    agent_name = "agent_3_blueprint"
    prompt_file = "agent_3_blueprint.md"

    def __init__(self, *args, execution_mode: str = "deterministic", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.execution_mode = execution_mode

    def plan_with_evidence(
        self,
        schema_context: SchemaContext,
        evidence_catalog: SchemaEvidenceCatalog,
        process_selection: ProcessSelection,
        *,
        input_artifact_signature: str,
    ) -> BlueprintPlanningEnvelope:
        """Return a partial plan, typed needs, and an optional executable Blueprint."""
        payload = {
            "task": "blueprint_evidence_planning",
            "execution_check_contract": execution_check_contract(),
            "identity_alias_work": identity_alias_work(
                schema_context, selection=process_selection
            ),
            "clock_interpretation_work": clock_hypothesis_context(
                schema_context, evidence_catalog
            ),
            "clock_interpretation_guidance": CLOCK_INTERPRETATION_GUIDANCE,
            "input_artifact_signature": input_artifact_signature,
            "schema_context": schema_context,
            "composite_key_recipes": composite_key_recipes(
                schema_context, process_selection.selected_candidate.relevant_tables
            ),
            "schema_evidence_catalog": evidence_catalog,
            "source_lookup_recipes": source_lookup_recipes(
                schema_context,
                evidence_catalog,
                process_selection.selected_candidate.relevant_tables,
            ),
            "process_selection": process_selection,
            "occurrence_identity_work": occurrence_identity_work(
                schema_context, process_selection
            ),
            "activity_preservation_work": activity_preservation_work(
                schema_context,
                selection=process_selection,
            ),
            "o2o_decision_work": o2o_decision_work(
                schema_context,
                PartialBlueprintProposal(
                    target_process=process_selection.selected_process_name,
                ),
                process_selection,
            ),
            "coverage_decision_work": _coverage_decision_work(
                schema_context,
                PartialBlueprintProposal(
                    target_process=process_selection.selected_process_name,
                ),
                process_selection,
            ),
            "constraints": {
                "blocking_needs_allow_no_executable_blueprint": True,
                "no_raw_sql": True,
                "maximum_evidence_needs": 3,
            },
        }
        if self.execution_mode in {"deterministic", "mock"}:
            blueprint = _deterministic_blueprint(process_selection)
            output = BlueprintPlanningEnvelope(
                plan_id=_planning_identifier(payload),
                input_artifact_signature=input_artifact_signature,
                partial_blueprint_proposal=(
                    PartialBlueprintProposal.from_blueprint(blueprint)
                ),
                executable_blueprint=blueprint,
                rationale="The provider-free generator produced an executable plan.",
            )
            self._record_generated_output(
                input_payload=payload,
                output=output,
                execution_mode=self.execution_mode,
                output_source=(
                    "deterministic_generator"
                    if self.execution_mode == "deterministic"
                    else "mock_generator"
                ),
            )
            self._rename_planning_trace()
            return output
        structured = self._request_structured_output(
            input_payload=payload,
            response_model=BlueprintDraft,
            retry_on_parse_failure=True,
            validate_output=lambda draft: _checked_need_contract(
                draft.to_envelope(input_artifact_signature), schema_context,
                evidence_catalog, process_selection,
            ),
        )
        if structured is None:
            raise AgentExecutionError(
                "Agent 3 evidence planning did not produce a valid structured plan."
            )
        structured = structured.to_envelope(input_artifact_signature)
        self._record_final_output(structured)
        self._rename_planning_trace()
        return structured

    def revise_evidence_plan(
        self,
        current_plan: BlueprintPlanningEnvelope,
        evidence_bundle: CompactEvidenceBundle,
        schema_context: SchemaContext,
        evidence_catalog: SchemaEvidenceCatalog,
        process_selection: ProcessSelection,
        *,
        input_artifact_signature: str,
        round_number: int,
    ) -> BlueprintPlanningEnvelope:
        """Revise only evidence-affected planning components."""
        payload = self._blueprint_revision_payload(
            current_plan,
            evidence_bundle,
            schema_context,
            evidence_catalog,
            process_selection,
            input_artifact_signature=input_artifact_signature,
            round_number=round_number,
        )
        if self.execution_mode in {"deterministic", "mock"}:
            raise AgentExecutionError(
                "Provider-free Agent 3 cannot invent an evidence revision."
            )
        structured = self._request_structured_output(
            input_payload=payload,
            response_model=BlueprintDelta,
            retry_on_parse_failure=True,
            evidence_validation_context=(schema_context, evidence_catalog),
            validate_output=lambda delta: _checked_need_contract(
                merge_delta(current_plan, delta, input_artifact_signature),
                schema_context, evidence_catalog, process_selection,
            ),
        )
        if structured is None:
            raise AgentExecutionError(
                "Agent 3 evidence revision did not produce a valid structured plan."
            )
        try:
            structured = merge_delta(current_plan, structured, input_artifact_signature)
        except ValueError as exc:
            if self.last_trace is not None:
                self.last_trace.validation_errors.append(str(exc))
                self.last_trace.error_message = "Invalid evidence revision: " + str(exc)
            raise AgentExecutionError("Invalid evidence revision: " + str(exc)) from exc
        self._record_final_output(structured)
        self._rename_revision_trace()
        return structured

    def evidence_revision_prompt_upper_bound(
        self,
        current_plan: BlueprintPlanningEnvelope,
        evidence_bundle: CompactEvidenceBundle,
        schema_context: SchemaContext,
        evidence_catalog: SchemaEvidenceCatalog,
        process_selection: ProcessSelection,
        *,
        input_artifact_signature: str,
        round_number: int,
    ) -> int:
        payload = self._blueprint_revision_payload(
            current_plan,
            evidence_bundle,
            schema_context,
            evidence_catalog,
            process_selection,
            input_artifact_signature=input_artifact_signature,
            round_number=round_number,
        )
        return self.structured_prompt_utf8_upper_bound(
            payload,
            BlueprintDelta,
        )

    @staticmethod
    def _blueprint_revision_payload(
        current_plan: BlueprintPlanningEnvelope,
        evidence_bundle: CompactEvidenceBundle,
        schema_context: SchemaContext,
        evidence_catalog: SchemaEvidenceCatalog,
        process_selection: ProcessSelection,
        *,
        input_artifact_signature: str,
        round_number: int,
    ) -> dict[str, object]:
        # The coordinator imports this agent, so resolve its canonical key
        # function at call time rather than duplicating the identity grammar.
        from app.evidence.agent3_loop import _component_payloads

        component_keys = sorted(
            _component_payloads(current_plan.partial_blueprint_proposal)
        )
        return {
            **extraction_input_payload(schema_context),
            "task": "targeted_blueprint_evidence_revision",
            "identity_alias_work": identity_alias_work(
                schema_context,
                current_plan.partial_blueprint_proposal,
                process_selection,
            ),
            "execution_check_contract": execution_check_contract(),
            "clock_interpretation_work": clock_hypothesis_context(
                schema_context, evidence_catalog
            ),
            "clock_interpretation_guidance": CLOCK_INTERPRETATION_GUIDANCE,
            "round_number": round_number,
            "input_artifact_signature": input_artifact_signature,
            "current_components": _component_payloads(
                current_plan.partial_blueprint_proposal
            ),
            "current_component_keys": component_keys,
            "occurrence_clock_work": occurrence_clock_work(
                current_plan.partial_blueprint_proposal
            ),
            "qualifier_decision_work": qualifier_decision_work(
                current_plan.partial_blueprint_proposal, round_number=round_number
            ),
            "new_evidence_bundle": evidence_bundle,
            "plan_completion_check": {
                "active": evidence_bundle.remaining_evidence_rounds == 0 or any(
                    need.requesting_component == "blueprint_finalization"
                    for need in current_plan.evidence_needs
                ),
                "remaining_evidence_rounds": evidence_bundle.remaining_evidence_rounds,
                "instruction": (
                    "This is controller feedback, not fresh database evidence. "
                    "If no concrete blocking evidence is missing, explicitly "
                    "finalize the supported draft and retain uncertainties. "
                    "Otherwise request a concrete typed permitted probe. "
                    "A reserved final-round check does not add another round: "
                    "finalize=True must explicitly clear pending needs, while "
                    "optional source omissions remain in coverage decisions and "
                    "uncertainties. If blocked, name a truly blocking need. "
                    "Do not guess optional mappings, invent citations, or "
                    "silently remove supported facts to obtain an export."
                    " When remaining_evidence_rounds is zero, interpret the "
                    "evidence in this response now; there is no subsequent "
                    "query/revision round. If the current evidence resolves "
                    "the blockers, finalize the supported draft explicitly. "
                    "Keep optional extensions unresolved with item-level "
                    "reasons instead of promising another query. If an "
                    "existing mapping still lacks required proof, do not "
                    "finalize: report that concrete blocker. No validator "
                    "or coverage requirement is waived by the round budget."
                ),
            },
            "activity_preservation_work": activity_preservation_work(
                schema_context,
                current_plan.partial_blueprint_proposal,
                process_selection,
            ),
            "coverage_decision_work": _coverage_decision_work(
                schema_context,
                current_plan.partial_blueprint_proposal,
                process_selection,
                evidence_bundle=evidence_bundle,
                evidence_needs=current_plan.evidence_needs,
            ),
            "o2o_decision_work": o2o_decision_work(
                schema_context,
                current_plan.partial_blueprint_proposal,
                process_selection,
                active_item_ids=(
                    {
                        item_id
                        for need in current_plan.evidence_needs
                        if need.requesting_component == "source_o2o_decision"
                        for item_id in need.decision_item_ids
                    }
                    if any(
                        need.requesting_component == "source_o2o_decision"
                        for need in current_plan.evidence_needs
                    )
                    else None
                ),
            ),
            "composite_key_recipes": composite_key_recipes(
                schema_context, process_selection.selected_candidate.relevant_tables
            ),
            "relevant_schema": _relevant_schema_snapshot(
                current_plan,
                schema_context,
                process_selection,
            ),
            "relevant_catalog": _relevant_catalog_snapshot(
                current_plan,
                evidence_catalog,
                process_selection,
            ),
            "source_lookup_recipes": source_lookup_recipes(
                schema_context,
                evidence_catalog,
                process_selection.selected_candidate.relevant_tables,
            ),
            "process_selection": process_selection,
            "occurrence_identity_work": occurrence_identity_work(
                schema_context,
                process_selection,
                current_plan.partial_blueprint_proposal,
            ),
            "constraints": {
                "preserve_unaffected_components": True,
                "existing_component_keys_are_not_additions": True,
                "extend_reference_sources_by_complete_object_replacement": True,
                "return_only_replacements_and_evidence_metadata": False,
                "allow_bounded_additions_and_explicit_removals": True,
                "filter_changes_require_explicit_removal_and_addition": True,
                "annotation_replacements_allowed": ["assumptions", "uncertainties"],
                "planning_metadata_is_not_a_component_key": [
                    "evidence_needs",
                    "unresolved_decisions",
                    "evidence_ids",
                    "summary_ids",
                    "rationale",
                ],
                "blocking_needs_allow_no_executable_blueprint": True,
                "no_raw_sql": True,
                "maximum_evidence_needs": 3,
                "profile_completion_is_not_mapping_completion": True,
                "omissions_require_item_id_reason_and_evidence": True,
            },
        }

    def _rename_planning_trace(self) -> None:
        if self.last_trace is not None:
            self.last_trace.step_name = "agent_3_blueprint_planning"

    def _rename_revision_trace(self) -> None:
        if self.last_trace is not None:
            self.last_trace.step_name = "agent_3_evidence_revision"

    def run(
        self,
        schema_context: SchemaContext,
        process_selection: ProcessSelection,
    ) -> ExtractionBlueprint:
        """Produce a deterministic or LLM-backed extraction blueprint."""
        evidence_catalog = build_schema_evidence_catalog(schema_context)
        input_payload = {
            "schema_context": schema_context,
            "identity_alias_work": identity_alias_work(
                schema_context, selection=process_selection
            ),
            "execution_check_contract": execution_check_contract(),
            "clock_interpretation_work": clock_hypothesis_context(
                schema_context, evidence_catalog
            ),
            "clock_interpretation_guidance": CLOCK_INTERPRETATION_GUIDANCE,
            "composite_key_recipes": composite_key_recipes(
                schema_context, process_selection.selected_candidate.relevant_tables
            ),
            "schema_evidence_catalog": evidence_catalog,
            "source_lookup_recipes": source_lookup_recipes(
                schema_context,
                evidence_catalog,
                process_selection.selected_candidate.relevant_tables,
            ),
            "process_selection": process_selection,
            "occurrence_identity_work": occurrence_identity_work(
                schema_context, process_selection
            ),
            "o2o_decision_work": o2o_decision_work(
                schema_context,
                PartialBlueprintProposal(
                    target_process=process_selection.selected_process_name,
                ),
                process_selection,
            ),
        }
        if self.execution_mode in {"deterministic", "mock"}:
            output = _deterministic_blueprint(process_selection)
            self._record_generated_output(
                input_payload=input_payload,
                output=output,
                execution_mode=self.execution_mode,
                output_source=(
                    "deterministic_generator"
                    if self.execution_mode == "deterministic"
                    else "mock_generator"
                ),
            )
            return output

        if self.execution_mode != "llm":
            raise ValueError(
                "Agent 3 execution_mode must be 'deterministic', 'mock', or 'llm'."
            )

        structured = self._request_structured_output(
            input_payload=input_payload,
            response_model=ExtractionBlueprint,
            retry_on_parse_failure=True,
        )
        if structured is not None:
            self._record_final_output(structured)
            return structured

        output = _deterministic_blueprint(process_selection)
        self._record_final_output(output, fallback_used=True)
        return output


def _planning_identifier(payload: object) -> str:
    digest = stable_signature(payload).removeprefix("sha256:")[:24]
    return f"blueprint-plan-{digest}"


def _coverage_decision_work(
    schema,
    proposal,
    selection,
    *,
    evidence_bundle=None,
    evidence_needs=None,
):
    """Small work list; the controller retains the complete, untruncated ledger."""
    from app.validation.reference_identity import reference_identity_advice
    from app.validation.semantic_coverage import event_payload_items, source_coverage

    report = source_coverage(schema, proposal, selection)
    payload_ids = {item["item_id"] for item in event_payload_items(report, proposal)}
    pending = [
        item
        for item in report["items"]
        if (
            item["kind"] in {"table", "reference", "event", "relation"}
            or item["item_id"] in payload_ids
        )
        and item["status"] == "unresolved"
        and (
            not item.get("rationale")
            or item.get("needs_identity_decision")
            or item.get("needs_association_decision")
        )
    ]
    all_pending_count = len(pending)
    batch_ids = [
        item_id for need in evidence_needs or [] for item_id in need.decision_item_ids
    ]
    if batch_ids:
        pending_by_id = {item["item_id"]: item for item in pending}
        pending = [
            pending_by_id[item_id] for item_id in batch_ids if item_id in pending_by_id
        ]
    elif evidence_bundle is not None and evidence_bundle.items:
        observed_tables = {t for item in evidence_bundle.items for t in item.tables}
        pending = [
            item
            for item in pending
            if item.get("source", "").partition(".")[0] in observed_tables
            or item.get("source_table") in observed_tables
        ]
    return {
        "mode": "interpret_saved_evidence"
        if evidence_bundle is not None
        and evidence_bundle.bundle_id.startswith("agent3-decision-")
        else "investigate_source_evidence",
        "items": pending[:64],
        "active_item_ids": [item["item_id"] for item in pending[:64]],
        "total_pending_count": all_pending_count,
        "omitted_pending_count": max(0, all_pending_count - len(pending[:64])),
        "batch_is_complete_ledger": False,
        "attribute_accounting": report["counts"]["attribute"],
        "event_payload_review": any(
            need.requesting_component == "source_payload_decision"
            for need in evidence_needs or []
        ),
        "reference_identity_advisor": reference_identity_advice(
            schema,
            proposal,
            selection,
            evidence_bundle=evidence_bundle,
            active_item_ids={item["item_id"] for item in pending[:64]},
        ),
        "instructions": (
            "A completed profile is not a completed mapping decision. For listed "
            "items, add supported mappings and event-object links, or record a "
            "coverage_decision with its exact item_id, concrete reason and an "
            "available evidence ID. Unresolved remains partial. Unknown business "
            "names alone do not exclude observed stable literal identities. "
            "Do not manufacture events from technical recording timestamps or "
            "assume that every reference family is a proven business object type. "
            "Payload values in composite keys still require a typed attribute "
            "or an explicit identity-only/exclusion decision; an encoded source_pk "
            "is provenance, not typed payload preservation. This review supplies "
            "no new rows and does not require all columns to become attributes."
        ),
        "semantic_correctness": "not_established_by_source_accounting",
    }


def _relevant_schema_snapshot(
    plan: BlueprintPlanningEnvelope,
    schema: SchemaContext,
    selection: ProcessSelection | None = None,
) -> dict[str, object]:
    included = _revision_tables(plan, selection)
    tables = []
    for table_name in sorted(included):
        table = schema.get_table(table_name)
        tables.append(
            {
                "name": table.name,
                "description": table.description,
                "columns": [
                    column.model_dump(mode="json", exclude={"profile"})
                    for column in table.columns
                ],
                "primary_key": table.primary_key,
                "foreign_keys": [
                    foreign_key.model_dump(mode="json")
                    for foreign_key in table.foreign_keys
                ],
                "metadata": {
                    key: value
                    for key, value in table.metadata.items()
                    if key
                    in {
                        "occupancy",
                        "row_count_lower_bound",
                        "json_structure_profiles",
                        "activity_discriminator_profiles",
                        "composite_time_candidates",
                    }
                },
            }
        )
    return {
        "tables": tables,
        "context_view": {
            "included_tables": sorted(included),
            "all_schema_tables": schema.table_names,
            "columns_complete_for_included_tables": True,
            "row_samples_included": False,
            "profiles_are_bounded": True,
            "note": (
                "Evidence requests focus probes, not the available schema. "
                "Omitted tables are not evidence of absence."
            ),
        },
    }


def _revision_tables(plan, selection):
    tables = {table for need in plan.evidence_needs for table in need.tables}
    proposal = plan.partial_blueprint_proposal
    tables.update(
        m.source_table for m in [*proposal.object_mappings, *proposal.event_mappings]
    )
    tables.update(
        s.source_table for m in proposal.object_mappings for s in m.reference_sources
    )
    tables.update(
        m.relation_source.source_table
        for m in proposal.object_to_object_mappings
        if m.relation_source is not None
    )
    tables.update(t for path in proposal.join_paths for t in path.tables)
    if selection is not None:
        tables.update(selection.selected_candidate.relevant_tables)
    return tables


def _relevant_catalog_snapshot(
    plan: BlueprintPlanningEnvelope,
    catalog: SchemaEvidenceCatalog,
    selection: ProcessSelection | None = None,
) -> dict[str, object]:
    tables = _revision_tables(plan, selection)
    path_ids = {
        path_id
        for need in plan.evidence_needs
        for path_id in need.join_path_candidate_ids
    }
    return {
        "table_evidence": [
            item.model_dump(mode="json")
            for item in catalog.table_evidence
            if item.source_table in tables
        ],
        "timestamp_evidence": [
            item.model_dump(mode="json")
            for item in catalog.timestamp_evidence
            if item.source_table in tables
        ],
        "source_keys": [
            item.model_dump(mode="json")
            for item in catalog.source_keys
            if item.source_table in tables
        ],
        "path_candidates": [
            item.model_dump(mode="json")
            for item in catalog.path_candidates
            if item.evidence_id in path_ids or set(item.path_tables) <= tables
        ],
        "json_structure_evidence": [
            item
            for item in catalog.json_structure_evidence
            if item.get("source_table") in tables
        ],
        "inferred_relations": [
            item.model_dump(mode="json")
            for item in catalog.inferred_relations
            if item.source_table in tables
            and item.target_table in tables
            and item.automatic_path_eligible
        ],
    }


def _deterministic_blueprint(selection: ProcessSelection) -> ExtractionBlueprint:
    process_name = selection.selected_candidate.name
    if process_name == "Shipment Handling":
        return _shipment_blueprint(process_name)
    if process_name == "Payment Collection":
        return _payment_blueprint(process_name)
    return _order_to_cash_blueprint(process_name)


def _event(
    event_type: str,
    source_table: str,
    id_expression: str,
    timestamp_expression: str,
) -> EventMapping:
    return EventMapping(
        event_type=event_type,
        activity_label=event_type,
        source_table=source_table,
        event_id_expression=id_expression,
        timestamp_expression=timestamp_expression,
    )


def _order_to_cash_blueprint(process_name: str) -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process=process_name,
        extraction_scope=(
            "Customer orders from creation and item entry through shipment, "
            "invoicing, and payment receipt."
        ),
        object_mappings=[
            ObjectMapping(
                object_type="Order",
                source_table="orders",
                object_id_expression="orders.order_id",
                description="Sales order object.",
                object_role="primary",
                expected_lifecycle_coverage=[
                    "Order Created",
                    "Item Added",
                    "Shipment Sent",
                    "Shipment Delivered",
                    "Invoice Issued",
                    "Payment Received",
                ],
            ),
            ObjectMapping(
                object_type="Customer",
                source_table="customers",
                object_id_expression="customers.customer_id",
                description="Customer master object.",
                object_role="context",
                expected_lifecycle_coverage=[
                    "Order Created",
                    "Item Added",
                    "Shipment Sent",
                    "Shipment Delivered",
                    "Invoice Issued",
                    "Payment Received",
                ],
            ),
            ObjectMapping(
                object_type="Item",
                source_table="order_items",
                object_id_expression="order_items.order_item_id",
                description="Line item belonging to an order.",
                object_role="participating",
                expected_lifecycle_coverage=["Item Added"],
            ),
            ObjectMapping(
                object_type="Product",
                source_table="products",
                object_id_expression="products.product_id",
                description="Product referenced by an order item.",
                object_role="reference",
            ),
            ObjectMapping(
                object_type="Shipment",
                source_table="shipments",
                object_id_expression="shipments.shipment_id",
                description="Shipment fulfilling an order.",
                object_role="participating",
                expected_lifecycle_coverage=[
                    "Shipment Sent",
                    "Shipment Delivered",
                ],
            ),
            ObjectMapping(
                object_type="Invoice",
                source_table="invoices",
                object_id_expression="invoices.invoice_id",
                description="Invoice object.",
                object_role="participating",
                expected_lifecycle_coverage=[
                    "Invoice Issued",
                    "Payment Received",
                ],
            ),
            ObjectMapping(
                object_type="Payment",
                source_table="payments",
                object_id_expression="payments.payment_id",
                description="Payment object.",
                object_role="participating",
                expected_lifecycle_coverage=["Payment Received"],
            ),
        ],
        event_mappings=[
            _event(
                "Order Created",
                "orders",
                "'order-created-' || CAST(orders.order_id AS TEXT)",
                "orders.order_created_at",
            ),
            _event(
                "Item Added",
                "order_items",
                "'item-added-' || CAST(order_items.order_item_id AS TEXT)",
                "order_items.item_created_at",
            ),
            _event(
                "Shipment Sent",
                "shipments",
                "'shipment-sent-' || CAST(shipments.shipment_id AS TEXT)",
                "shipments.shipped_at",
            ),
            EventMapping(
                event_type="Shipment Delivered",
                activity_label="Shipment Delivered",
                source_table="shipments",
                event_id_expression=(
                    "'shipment-delivered-' || CAST(shipments.shipment_id AS TEXT)"
                ),
                timestamp_expression="shipments.delivered_at",
                where_condition="shipments.delivered_at IS NOT NULL",
            ),
            _event(
                "Invoice Issued",
                "invoices",
                "'invoice-issued-' || CAST(invoices.invoice_id AS TEXT)",
                "invoices.issued_at",
            ),
            _event(
                "Payment Received",
                "payments",
                "'payment-received-' || CAST(payments.payment_id AS TEXT)",
                "payments.paid_at",
            ),
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Order Created",
                object_type="Order",
                object_id_expression="orders.order_id",
                qualifier="creates",
            ),
            EventObjectMapping(
                event_type="Order Created",
                object_type="Customer",
                object_id_expression="orders.customer_id",
                qualifier="placed by",
            ),
            EventObjectMapping(
                event_type="Item Added",
                object_type="Item",
                object_id_expression="order_items.order_item_id",
                qualifier="creates",
            ),
            EventObjectMapping(
                event_type="Item Added",
                object_type="Order",
                object_id_expression="order_items.order_id",
                qualifier="item of",
                join_path="item_to_order",
            ),
            EventObjectMapping(
                event_type="Item Added",
                object_type="Customer",
                object_id_expression="orders.customer_id",
                qualifier="placed by",
                join_path="item_to_customer",
            ),
            EventObjectMapping(
                event_type="Shipment Sent",
                object_type="Shipment",
                object_id_expression="shipments.shipment_id",
                qualifier="updates",
            ),
            EventObjectMapping(
                event_type="Shipment Sent",
                object_type="Order",
                object_id_expression="shipments.order_id",
                qualifier="fulfills",
                join_path="shipment_to_order",
            ),
            EventObjectMapping(
                event_type="Shipment Sent",
                object_type="Customer",
                object_id_expression="orders.customer_id",
                qualifier="shipped to",
                join_path="shipment_to_customer",
            ),
            EventObjectMapping(
                event_type="Shipment Delivered",
                object_type="Shipment",
                object_id_expression="shipments.shipment_id",
                qualifier="updates",
            ),
            EventObjectMapping(
                event_type="Shipment Delivered",
                object_type="Order",
                object_id_expression="shipments.order_id",
                qualifier="fulfills",
                join_path="shipment_to_order",
            ),
            EventObjectMapping(
                event_type="Shipment Delivered",
                object_type="Customer",
                object_id_expression="orders.customer_id",
                qualifier="delivered to",
                join_path="shipment_to_customer",
            ),
            EventObjectMapping(
                event_type="Invoice Issued",
                object_type="Invoice",
                object_id_expression="invoices.invoice_id",
                qualifier="creates",
            ),
            EventObjectMapping(
                event_type="Invoice Issued",
                object_type="Order",
                object_id_expression="invoices.order_id",
                qualifier="bills",
                join_path="invoice_to_order",
            ),
            EventObjectMapping(
                event_type="Invoice Issued",
                object_type="Customer",
                object_id_expression="orders.customer_id",
                qualifier="billed to",
                join_path="invoice_to_customer",
            ),
            EventObjectMapping(
                event_type="Payment Received",
                object_type="Payment",
                object_id_expression="payments.payment_id",
                qualifier="records",
            ),
            EventObjectMapping(
                event_type="Payment Received",
                object_type="Invoice",
                object_id_expression="payments.invoice_id",
                qualifier="settles",
                join_path="payment_to_invoice",
            ),
            EventObjectMapping(
                event_type="Payment Received",
                object_type="Order",
                object_id_expression="invoices.order_id",
                qualifier="paid for",
                join_path="payment_to_order",
            ),
            EventObjectMapping(
                event_type="Payment Received",
                object_type="Customer",
                object_id_expression="orders.customer_id",
                qualifier="paid by",
                join_path="payment_to_customer",
            ),
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Order",
                target_object_type="Customer",
                source_object_id_expression="orders.order_id",
                target_object_id_expression="orders.customer_id",
                qualifier="placed by",
                join_path="order_to_customer",
            ),
            ObjectObjectMapping(
                source_object_type="Item",
                target_object_type="Order",
                source_object_id_expression="order_items.order_item_id",
                target_object_id_expression="order_items.order_id",
                qualifier="part of",
                join_path="item_to_order",
            ),
            ObjectObjectMapping(
                source_object_type="Item",
                target_object_type="Product",
                source_object_id_expression="order_items.order_item_id",
                target_object_id_expression="order_items.product_id",
                qualifier="refers to",
                join_path="item_to_product",
            ),
            ObjectObjectMapping(
                source_object_type="Shipment",
                target_object_type="Order",
                source_object_id_expression="shipments.shipment_id",
                target_object_id_expression="shipments.order_id",
                qualifier="fulfills",
                join_path="shipment_to_order",
            ),
            ObjectObjectMapping(
                source_object_type="Invoice",
                target_object_type="Order",
                source_object_id_expression="invoices.invoice_id",
                target_object_id_expression="invoices.order_id",
                qualifier="bills",
                join_path="invoice_to_order",
            ),
            ObjectObjectMapping(
                source_object_type="Payment",
                target_object_type="Invoice",
                source_object_id_expression="payments.payment_id",
                target_object_id_expression="payments.invoice_id",
                qualifier="settles",
                join_path="payment_to_invoice",
            ),
        ],
        attribute_mappings=[
            AttributeMapping(
                target_scope="object",
                target_type="Customer",
                attribute_name="customer_name",
                source_expression="customers.customer_name",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Customer",
                attribute_name="segment",
                source_expression="customers.segment",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Order",
                attribute_name="order_number",
                source_expression="orders.order_number",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Order",
                attribute_name="order_status",
                source_expression="orders.order_status",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Item",
                attribute_name="quantity",
                source_expression="order_items.quantity",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Item",
                attribute_name="unit_price",
                source_expression="order_items.unit_price",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Product",
                attribute_name="sku",
                source_expression="products.sku",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Product",
                attribute_name="product_name",
                source_expression="products.product_name",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Product",
                attribute_name="category",
                source_expression="products.category",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Invoice",
                attribute_name="invoice_number",
                source_expression="invoices.invoice_number",
            ),
            AttributeMapping(
                target_scope="object",
                target_type="Invoice",
                attribute_name="invoice_status",
                source_expression="invoices.invoice_status",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Item Added",
                attribute_name="quantity",
                source_expression="order_items.quantity",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Item Added",
                attribute_name="unit_price",
                source_expression="order_items.unit_price",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Shipment Sent",
                attribute_name="carrier",
                source_expression="shipments.carrier",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Shipment Sent",
                attribute_name="tracking_number",
                source_expression="shipments.tracking_number",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Invoice Issued",
                attribute_name="amount",
                source_expression="invoices.amount",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Payment Received",
                attribute_name="amount",
                source_expression="payments.amount",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Payment Received",
                attribute_name="payment_method",
                source_expression="payments.payment_method",
            ),
        ],
        join_paths=[
            JoinPath(
                name="order_to_customer",
                base_table="orders",
                joins=[
                    JoinStep(
                        table="customers",
                        condition="orders.customer_id = customers.customer_id",
                        join_type="inner",
                    )
                ],
            ),
            JoinPath(
                name="item_to_order",
                base_table="order_items",
                joins=[
                    JoinStep(
                        table="orders",
                        condition="order_items.order_id = orders.order_id",
                        join_type="inner",
                    )
                ],
            ),
            JoinPath(
                name="item_to_product",
                base_table="order_items",
                joins=[
                    JoinStep(
                        table="products",
                        condition="order_items.product_id = products.product_id",
                        join_type="inner",
                    )
                ],
            ),
            JoinPath(
                name="item_to_customer",
                base_table="order_items",
                joins=[
                    JoinStep(
                        table="orders",
                        condition="order_items.order_id = orders.order_id",
                        join_type="inner",
                    ),
                    JoinStep(
                        table="customers",
                        condition="orders.customer_id = customers.customer_id",
                        join_type="inner",
                    ),
                ],
            ),
            JoinPath(
                name="shipment_to_order",
                base_table="shipments",
                joins=[
                    JoinStep(
                        table="orders",
                        condition="shipments.order_id = orders.order_id",
                        join_type="inner",
                    )
                ],
            ),
            JoinPath(
                name="shipment_to_customer",
                base_table="shipments",
                joins=[
                    JoinStep(
                        table="orders",
                        condition="shipments.order_id = orders.order_id",
                        join_type="inner",
                    ),
                    JoinStep(
                        table="customers",
                        condition="orders.customer_id = customers.customer_id",
                        join_type="inner",
                    ),
                ],
            ),
            JoinPath(
                name="invoice_to_order",
                base_table="invoices",
                joins=[
                    JoinStep(
                        table="orders",
                        condition="invoices.order_id = orders.order_id",
                        join_type="inner",
                    )
                ],
            ),
            JoinPath(
                name="invoice_to_customer",
                base_table="invoices",
                joins=[
                    JoinStep(
                        table="orders",
                        condition="invoices.order_id = orders.order_id",
                        join_type="inner",
                    ),
                    JoinStep(
                        table="customers",
                        condition="orders.customer_id = customers.customer_id",
                        join_type="inner",
                    ),
                ],
            ),
            JoinPath(
                name="payment_to_invoice",
                base_table="payments",
                joins=[
                    JoinStep(
                        table="invoices",
                        condition="payments.invoice_id = invoices.invoice_id",
                        join_type="inner",
                    )
                ],
            ),
            JoinPath(
                name="payment_to_order",
                base_table="payments",
                joins=[
                    JoinStep(
                        table="invoices",
                        condition="payments.invoice_id = invoices.invoice_id",
                        join_type="inner",
                    ),
                    JoinStep(
                        table="orders",
                        condition="invoices.order_id = orders.order_id",
                        join_type="inner",
                    ),
                ],
            ),
            JoinPath(
                name="payment_to_customer",
                base_table="payments",
                joins=[
                    JoinStep(
                        table="invoices",
                        condition="payments.invoice_id = invoices.invoice_id",
                        join_type="inner",
                    ),
                    JoinStep(
                        table="orders",
                        condition="invoices.order_id = orders.order_id",
                        join_type="inner",
                    ),
                    JoinStep(
                        table="customers",
                        condition="orders.customer_id = customers.customer_id",
                        join_type="inner",
                    ),
                ],
            ),
        ],
        filters=[],
        assumptions=[
            "Each timestamp-bearing source row produces at most one event per "
            "configured event mapping.",
            "Foreign-key values identify persistent OCEL object relationships.",
            "Shipment Delivered exists only when delivered_at is non-null.",
        ],
        uncertainties=[
            "Order and invoice status columns contain current state rather than "
            "historical state changes.",
            "Partial and repeated payments are represented as individual payment "
            "rows without reconciliation semantics.",
            "Intermediate shipment status changes are not available in the source.",
            "Customer and product master-data changes are not modeled as events.",
        ],
    )


def _shipment_blueprint(process_name: str) -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process=process_name,
        extraction_scope="Shipment creation through delivery.",
        object_mappings=[
            ObjectMapping(
                object_type="Order",
                source_table="orders",
                object_id_expression="orders.order_id",
                object_role="context",
                expected_lifecycle_coverage=[
                    "Shipment Created",
                    "Shipment Delivered",
                ],
            ),
            ObjectMapping(
                object_type="Shipment",
                source_table="shipments",
                object_id_expression="shipments.shipment_id",
                object_role="primary",
                expected_lifecycle_coverage=[
                    "Shipment Created",
                    "Shipment Delivered",
                ],
            ),
        ],
        event_mappings=[
            _event(
                "Shipment Created",
                "shipments",
                "'shipment-created-' || CAST(shipments.shipment_id AS TEXT)",
                "shipments.shipped_at",
            ),
            _event(
                "Shipment Delivered",
                "shipments",
                "'shipment-delivered-' || CAST(shipments.shipment_id AS TEXT)",
                "shipments.delivered_at",
            ),
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Shipment Created",
                object_type="Shipment",
                object_id_expression="shipments.shipment_id",
                qualifier="creates",
            ),
            EventObjectMapping(
                event_type="Shipment Delivered",
                object_type="Shipment",
                object_id_expression="shipments.shipment_id",
                qualifier="updates",
            ),
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Shipment",
                target_object_type="Order",
                source_object_id_expression="shipments.shipment_id",
                target_object_id_expression="shipments.order_id",
                qualifier="fulfills",
                join_path="order_to_shipment",
            )
        ],
        attribute_mappings=[],
        join_paths=[
            JoinPath(
                name="order_to_shipment",
                base_table="orders",
                joins=[
                    JoinStep(
                        table="shipments",
                        condition="orders.order_id = shipments.order_id",
                        join_type="inner",
                    )
                ],
            )
        ],
        filters=[],
        assumptions=["Shipment delivery is optional for in-transit shipments."],
        uncertainties=["Carrier status changes are not represented."],
    )


def _payment_blueprint(process_name: str) -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process=process_name,
        extraction_scope="Invoice issue through payment receipt.",
        object_mappings=[
            ObjectMapping(
                object_type="Invoice",
                source_table="invoices",
                object_id_expression="invoices.invoice_id",
                object_role="context",
                expected_lifecycle_coverage=[
                    "Invoice Issued",
                    "Payment Received",
                ],
            ),
            ObjectMapping(
                object_type="Payment",
                source_table="payments",
                object_id_expression="payments.payment_id",
                object_role="participating",
                expected_lifecycle_coverage=["Payment Received"],
            ),
        ],
        event_mappings=[
            _event(
                "Invoice Issued",
                "invoices",
                "invoices.invoice_id",
                "invoices.issued_at",
            ),
            _event(
                "Payment Received",
                "payments",
                "payments.payment_id",
                "payments.paid_at",
            ),
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Invoice Issued",
                object_type="Invoice",
                object_id_expression="invoices.invoice_id",
                qualifier="creates",
            ),
            EventObjectMapping(
                event_type="Payment Received",
                object_type="Payment",
                object_id_expression="payments.payment_id",
                qualifier="records",
            ),
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Payment",
                target_object_type="Invoice",
                source_object_id_expression="payments.payment_id",
                target_object_id_expression="payments.invoice_id",
                qualifier="settles",
                join_path="invoice_to_payment",
            )
        ],
        attribute_mappings=[],
        join_paths=[
            JoinPath(
                name="invoice_to_payment",
                base_table="invoices",
                joins=[
                    JoinStep(
                        table="payments",
                        condition="invoices.invoice_id = payments.invoice_id",
                        join_type="inner",
                    )
                ],
            )
        ],
        filters=[],
        assumptions=["Payment rows represent payment receipt events."],
        uncertainties=["Partial payment semantics are simplified."],
    )
