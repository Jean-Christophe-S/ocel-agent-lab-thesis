from app.agents.base import AgentExecutionError, BaseAgent
from app.domain.extraction_input import extraction_input_payload
from app.domain.models import (
    ProcessCandidate,
    ProcessCandidateList,
    ProcessEventHint,
    SchemaContext,
    SchemaEvidenceCatalog,
    TimestampDisposition,
)
from app.evidence.models import (
    CandidateEvidenceRevisionEnvelope,
    CandidateRevisionPlan,
    CompactEvidenceBundle,
)
from app.evidence.signatures import stable_signature
from app.validation.discovery_scope import connected_scopes, scope_gaps
from app.validation.schema_evidence import build_schema_evidence_catalog


class CandidateProcessAgent(BaseAgent):
    """Agent 1: identify plausible business processes from a schema snapshot."""

    agent_name = "agent_1_candidate_processes"
    prompt_file = "agent_1_candidate_processes.md"

    def __init__(self, *args, execution_mode: str = "llm", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.execution_mode = execution_mode
        self.discovery_context = None

    def run(
        self,
        schema_context: SchemaContext,
        evidence_catalog: SchemaEvidenceCatalog | None = None,
    ) -> ProcessCandidateList:
        """Return candidate processes using either Grok/xAI or the mock generator."""
        catalog = evidence_catalog or build_schema_evidence_catalog(schema_context)
        self.discovery_context = (schema_context, catalog)
        if self.execution_mode == "mock":
            output = _complete_timestamp_dispositions(
                _deterministic_candidates(schema_context),
                catalog,
            )
            self._record_generated_output(
                input_payload={
                    "schema_context": schema_context,
                    "schema_evidence_catalog": catalog,
                },
                output=output,
                execution_mode="mock",
                output_source="mock_generator",
            )
            return output

        structured = self._request_structured_output(
            input_payload={
                "schema_context": schema_context,
                "schema_evidence_catalog": catalog,
                "populated_scope_opportunities": connected_scopes(
                    schema_context, catalog
                ),
            },
            response_model=ProcessCandidateList,
            retry_on_parse_failure=True,
        )
        if structured is not None:
            self._record_final_output(structured)
            return structured
        # A deterministic fallback keeps exploratory runs inspectable even when the
        # first LLM response cannot be parsed into the thesis artifact schema.
        output = _complete_timestamp_dispositions(
            _deterministic_candidates(schema_context),
            catalog,
        )
        self._record_final_output(output, fallback_used=True)
        return output

    def propose_evidence_revision(
        self,
        candidates: ProcessCandidateList,
        evidence_bundle: CompactEvidenceBundle,
        *,
        input_artifact_signature: str,
        round_number: int,
    ) -> CandidateEvidenceRevisionEnvelope:
        """Return only a bounded structured patch and optional typed needs."""
        payload = self._evidence_revision_payload(
            candidates,
            evidence_bundle,
            input_artifact_signature=input_artifact_signature,
            round_number=round_number,
        )
        if self.execution_mode == "mock":
            output = CandidateEvidenceRevisionEnvelope(
                revision_plan=CandidateRevisionPlan(
                    plan_id=(
                        "candidate-revision-plan-"
                        f"{stable_signature(payload).removeprefix('sha256:')[:20]}"
                    ),
                    input_artifact_signature=input_artifact_signature,
                    operations=[],
                    triggering_evidence_ids=[
                        item.evidence_id for item in evidence_bundle.items
                    ],
                    triggering_summary_ids=[
                        item.summary_id for item in evidence_bundle.items
                    ],
                ),
                evidence_needs=[],
                unresolved_decisions=[],
                rationale=(
                    "The deterministic mock mode records the evidence but does not "
                    "invent a semantic candidate revision."
                ),
            )
            self._record_generated_output(
                input_payload=payload,
                output=output,
                execution_mode="mock",
                output_source="mock_generator",
            )
            if self.last_trace is not None:
                self.last_trace.step_name = "agent_1_evidence_revision"
            return output

        structured = self._request_structured_output(
            input_payload=payload,
            response_model=CandidateEvidenceRevisionEnvelope,
            retry_on_parse_failure=True,
            evidence_validation_context=self.discovery_context,
        )
        if structured is None:
            raise AgentExecutionError(
                "Agent 1 evidence revision did not produce a valid structured plan."
            )
        self._record_final_output(structured)
        if self.last_trace is not None:
            self.last_trace.step_name = "agent_1_evidence_revision"
        return structured

    def evidence_revision_prompt_upper_bound(
        self,
        candidates: ProcessCandidateList,
        evidence_bundle: CompactEvidenceBundle,
        *,
        input_artifact_signature: str,
        round_number: int,
    ) -> int:
        payload = self._evidence_revision_payload(
            candidates,
            evidence_bundle,
            input_artifact_signature=input_artifact_signature,
            round_number=round_number,
        )
        return self.structured_prompt_utf8_upper_bound(
            payload,
            CandidateEvidenceRevisionEnvelope,
        )

    def _evidence_revision_payload(
        self,
        candidates: ProcessCandidateList,
        evidence_bundle: CompactEvidenceBundle,
        *,
        input_artifact_signature: str,
        round_number: int,
    ) -> dict[str, object]:
        context = {}
        if self.discovery_context is not None:
            schema, catalog = self.discovery_context
            gaps = scope_gaps(schema, catalog, candidates)
            if gaps:
                context = {
                    "schema_context": schema,
                    "schema_evidence_catalog": catalog,
                    "scope_coverage_gaps": gaps,
                    "scope_addition_rule": "Append up to three candidates, "
                    "each covering exactly one listed connected populated component. "
                    "Preserve existing candidates. Account for all timestamps; "
                    "do not equate FK connectivity with semantic necessity. "
                    "Otherwise explain in unresolved_decisions.",
                }
            context.update(extraction_input_payload(schema))
        return {
            **context,
            "task": "targeted_candidate_evidence_revision",
            "round_number": round_number,
            "input_artifact_signature": input_artifact_signature,
            "current_candidates": candidates,
            "new_evidence_bundle": evidence_bundle,
            "allowed_patch_operations": [
                "add_event_hint",
                "add_assumption",
                "add_risk",
                "set_timestamp_disposition",
                "accept_no_change",
            ],
            "constraints": {
                "return_patch_not_candidate_list": True,
                "no_raw_sql": True,
                "preserve_unaffected_candidates": True,
                "maximum_new_evidence_needs": 3,
            },
        }


def _deterministic_candidates(schema_context: SchemaContext) -> ProcessCandidateList:
    dataset_id = schema_context.metadata.get("dataset_id")
    if dataset_id == "mock_order_to_cash":
        return ProcessCandidateList(
            candidates=[
                ProcessCandidate(
                    name="Order-to-Cash",
                    description=(
                        "End-to-end sales order process from customer order creation "
                        "through line items, fulfillment, invoicing, and payment."
                    ),
                    relevant_tables=[
                        "customers",
                        "orders",
                        "order_items",
                        "products",
                        "shipments",
                        "invoices",
                        "payments",
                    ],
                    main_object_types=[
                        "Customer",
                        "Order",
                        "OrderItem",
                        "Product",
                        "Shipment",
                        "Invoice",
                        "Payment",
                    ],
                    possible_event_types=[
                        "Order Created",
                        "Item Added",
                        "Shipment Created",
                        "Shipment Sent",
                        "Shipment Delivered",
                        "Invoice Issued",
                        "Payment Received",
                    ],
                    event_hints=[
                        _event_hint(
                            "Order Created",
                            "orders",
                            "order_created_at",
                        ),
                        _event_hint(
                            "Item Added",
                            "order_items",
                            "item_created_at",
                        ),
                        _event_hint(
                            "Shipment Sent",
                            "shipments",
                            "shipped_at",
                        ),
                        _event_hint(
                            "Shipment Delivered",
                            "shipments",
                            "delivered_at",
                        ),
                        _event_hint(
                            "Invoice Issued",
                            "invoices",
                            "issued_at",
                        ),
                        _event_hint(
                            "Payment Received",
                            "payments",
                            "paid_at",
                        ),
                    ],
                    confidence=0.95,
                    assumptions=[
                        "orders.order_created_at represents order creation.",
                        "invoices and payments complete the cash collection path.",
                    ],
                    risks=[
                        "Partial payments may require more detailed reconciliation."
                    ],
                ),
                ProcessCandidate(
                    name="Shipment Handling",
                    description=(
                        "Focuses on fulfillment and delivery events for orders with "
                        "shipment records."
                    ),
                    relevant_tables=["orders", "shipments", "customers"],
                    main_object_types=["Order", "Shipment"],
                    possible_event_types=["Shipment Created", "Shipment Delivered"],
                    confidence=0.78,
                    assumptions=[
                        "shipments.shipped_at is the shipment creation timestamp."
                    ],
                    risks=["Not every order in the mock dataset has a shipment."],
                ),
                ProcessCandidate(
                    name="Payment Collection",
                    description=(
                        "Focuses on invoice issue and payment receipt for outstanding "
                        "receivables."
                    ),
                    relevant_tables=["orders", "invoices", "payments"],
                    main_object_types=["Invoice", "Payment", "Order"],
                    possible_event_types=["Invoice Issued", "Payment Received"],
                    confidence=0.72,
                    assumptions=["payments.paid_at represents cash receipt."],
                    risks=["Draft invoices may not have a corresponding payment."],
                ),
            ]
        )
    if dataset_id == "venue_operations_relational":
        return ProcessCandidateList(
            candidates=[
                ProcessCandidate(
                    name="Venue Operations End-to-End",
                    description=(
                        "End-to-end venue operations process connecting athlete "
                        "registration and logistics readiness with transport "
                        "assignment, session transport, and competition participation."
                    ),
                    relevant_tables=[
                        "athletes",
                        "competition_sessions",
                        "transport_assignments",
                    ],
                    main_object_types=[
                        "Athlete",
                        "CompetitionSession",
                        "TransportAssignment",
                    ],
                    possible_event_types=[
                        "Athlete Registered",
                        "Session Assigned",
                        "Transport Assigned",
                        "Fast Logistics Approved",
                        "Logistics Briefing Completed",
                        "Transport Scheduled",
                        "Shuttle Departed",
                        "Competition Participated",
                    ],
                    event_hints=[
                        _event_hint(
                            "Athlete Registered",
                            "athletes",
                            "registered_at",
                        ),
                        _event_hint(
                            "Session Assigned",
                            "competition_sessions",
                            "session_assigned_at",
                        ),
                        _event_hint(
                            "Transport Assigned",
                            "transport_assignments",
                            "transport_assigned_at",
                        ),
                        _event_hint(
                            "Fast Logistics Approved",
                            "athletes",
                            "fast_logistics_approved_at",
                        ),
                        _event_hint(
                            "Logistics Briefing Completed",
                            "athletes",
                            "logistics_briefing_at",
                        ),
                        _event_hint(
                            "Transport Scheduled",
                            "competition_sessions",
                            "transport_scheduled_at",
                        ),
                        _event_hint(
                            "Shuttle Departed",
                            "competition_sessions",
                            "shuttle_departure_at",
                        ),
                        _event_hint(
                            "Competition Participated",
                            "competition_sessions",
                            "competition_participated_at",
                        ),
                    ],
                    confidence=0.9,
                    assumptions=[
                        "athletes.registered_at represents athlete registration.",
                        "athletes.session_id links athletes to competition sessions.",
                        "transport_assignments links athletes and sessions for "
                        "transport.",
                        "Timestamp columns across all three tables form one connected "
                        "venue operations process chain.",
                    ],
                    risks=[
                        "Athlete logistics timestamps and session transport timestamps "
                        "may describe overlapping operational milestones.",
                        "Transport assignment rows may not exist for every athlete or "
                        "competition session.",
                    ],
                ),
                ProcessCandidate(
                    name="Athlete Registration and Logistics Readiness",
                    description=(
                        "Focused athlete onboarding and logistics-readiness process "
                        "based on athlete registration, fast logistics approval, and "
                        "briefing timestamps."
                    ),
                    relevant_tables=["athletes", "competition_sessions"],
                    main_object_types=["Athlete", "CompetitionSession"],
                    possible_event_types=[
                        "Athlete Registered",
                        "Fast Logistics Approved",
                        "Logistics Briefing Completed",
                        "Session Assigned",
                    ],
                    confidence=0.82,
                    assumptions=[
                        "athletes.registered_at marks the start of athlete readiness.",
                        "athletes.fast_logistics_approved_at and "
                        "athletes.logistics_briefing_at are readiness milestones.",
                    ],
                    risks=[
                        "Readiness milestones may be optional or missing for some "
                        "athletes."
                    ],
                ),
                ProcessCandidate(
                    name="Competition Session Lifecycle",
                    description=(
                        "Focused session lifecycle from assignment through transport "
                        "scheduling, shuttle departure, and competition participation."
                    ),
                    relevant_tables=["competition_sessions"],
                    main_object_types=["CompetitionSession"],
                    possible_event_types=[
                        "Session Assigned",
                        "Transport Scheduled",
                        "Shuttle Departed",
                        "Competition Participated",
                    ],
                    confidence=0.8,
                    assumptions=[
                        "competition_sessions timestamp columns describe session-level "
                        "milestones."
                    ],
                    risks=[
                        "Session-only scope excludes athlete and transport-assignment "
                        "object relationships."
                    ],
                ),
                ProcessCandidate(
                    name="Athlete Transport Assignment",
                    description=(
                        "Focused transport assignment process linking athletes to "
                        "competition sessions."
                    ),
                    relevant_tables=[
                        "athletes",
                        "competition_sessions",
                        "transport_assignments",
                    ],
                    main_object_types=[
                        "TransportAssignment",
                        "Athlete",
                        "CompetitionSession",
                    ],
                    possible_event_types=[
                        "Transport Assigned",
                        "Transport Scheduled",
                        "Shuttle Departed",
                    ],
                    confidence=0.78,
                    assumptions=[
                        "transport_assignments.transport_assigned_at records "
                        "assignment creation.",
                        "transport_assignments.athlete_id and session_id connect the "
                        "transport assignment to athlete and session objects.",
                    ],
                    risks=[
                        "Detailed vehicle or route data is not represented in the "
                        "schema."
                    ],
                ),
            ]
        )

    table_names = schema_context.table_names
    return ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Relational Process Exploration",
                description=(
                    "Generic mock process over the inspected relational schema."
                ),
                relevant_tables=table_names,
                main_object_types=[
                    table.title().replace("_", "") for table in table_names
                ],
                possible_event_types=["Record Observed"],
                confidence=0.5,
                assumptions=["No dataset-specific mock candidates are configured."],
                risks=["Generic candidate may not match the real process semantics."],
            )
        ]
    )


def _event_hint(
    event_type: str,
    source_table: str,
    timestamp_column: str,
) -> ProcessEventHint:
    return ProcessEventHint(
        event_type=event_type,
        source_table=source_table,
        timestamp_column=timestamp_column,
        confidence=0.9,
        rationale=(
            f"Deterministic mock evidence maps {source_table}.{timestamp_column} "
            f"to '{event_type}'."
        ),
    )


def _complete_timestamp_dispositions(
    candidates: ProcessCandidateList,
    evidence_catalog: SchemaEvidenceCatalog,
) -> ProcessCandidateList:
    """Fill safe deterministic defaults without making uncertain event claims."""

    completed = []
    for candidate in candidates.candidates:
        dispositions = {
            disposition.evidence_id: disposition
            for disposition in candidate.timestamp_dispositions
        }
        hints = {
            (hint.source_table, hint.timestamp_column): hint
            for hint in candidate.event_hints
        }
        for evidence in evidence_catalog.timestamp_evidence:
            if evidence.evidence_id in dispositions:
                continue
            hint = hints.get((evidence.source_table, evidence.timestamp_column))
            if hint is not None:
                disposition = TimestampDisposition(
                    evidence_id=evidence.evidence_id,
                    disposition="mapped_to_event",
                    event_type=hint.event_type,
                    rationale=(
                        "The structured event hint binds this timestamp to the "
                        f"candidate event '{hint.event_type}'."
                    ),
                    evidence_level=evidence.evidence_level,
                )
            elif evidence.source_table not in candidate.relevant_tables:
                disposition = TimestampDisposition(
                    evidence_id=evidence.evidence_id,
                    disposition="excluded_out_of_scope",
                    rationale=(
                        "The timestamp source table is outside the candidate's "
                        "structured table scope."
                    ),
                    evidence_level=evidence.evidence_level,
                )
            elif evidence.kind == "planned":
                disposition = TimestampDisposition(
                    evidence_id=evidence.evidence_id,
                    disposition="excluded_planned",
                    rationale=(
                        "Deterministic evidence classifies the timestamp as planned."
                    ),
                    evidence_level=evidence.evidence_level,
                )
            elif evidence.kind == "technical":
                disposition = TimestampDisposition(
                    evidence_id=evidence.evidence_id,
                    disposition="excluded_technical",
                    rationale=(
                        "Deterministic evidence classifies the timestamp as technical."
                    ),
                    evidence_level=evidence.evidence_level,
                )
            else:
                disposition = TimestampDisposition(
                    evidence_id=evidence.evidence_id,
                    disposition="unresolved",
                    rationale=(
                        "No structured event hint or safe deterministic exclusion "
                        "resolves this in-scope timestamp."
                    ),
                    evidence_level=evidence.evidence_level,
                )
            dispositions[evidence.evidence_id] = disposition
        payload = candidate.model_dump(mode="json")
        payload["timestamp_dispositions"] = [
            dispositions[evidence_id].model_dump(mode="json")
            for evidence_id in sorted(dispositions)
        ]
        completed.append(ProcessCandidate.model_validate(payload))
    return ProcessCandidateList(candidates=completed)
