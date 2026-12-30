from typing import Literal

from app.agents.base import AgentExecutionError, BaseAgent, PromptLoader
from app.domain.extraction_input import extraction_input_payload
from app.domain.models import (
    BlueprintRepairResult,
    ExtractionBlueprint,
    ProcessSelection,
    RepairAttempt,
    RepairPlan,
    RepairStrategy,
    RepairTarget,
    SchemaContext,
    TerminationReason,
    ValidationIssue,
    ValidationReport,
    WorkflowRunState,
)
from app.llm.types import LLMProvider
from app.validation.blueprint_repair import (
    CONTEXT_OBJECT_LOW_E2O_CODE,
    DUPLICATE_EVENT_ID_EXPRESSION_CODE,
    EXPECTED_LIFECYCLE_EVENT_MISSING_CODE,
    DeterministicBlueprintRepairer,
)
from app.validation.repair_router import RepairRouter
from app.validation.schema_evidence import build_schema_evidence_catalog


class HybridBlueprintRepairPlan(RepairPlan):
    """The contextual response schema cannot confuse a route with an artifact."""

    target_artifact: Literal["extraction_blueprint"]


class ValidationRepairAgent(BaseAgent):
    """Agent 5: route validation issues toward the artifact that should be repaired."""

    agent_name = "agent_5_validation_repair"
    prompt_file = "agent_5_validation_repair.md"

    def __init__(
        self,
        llm_provider: LLMProvider,
        prompt_loader: PromptLoader | None = None,
        repair_router: RepairRouter | None = None,
        blueprint_repairer: DeterministicBlueprintRepairer | None = None,
    ) -> None:
        super().__init__(llm_provider, prompt_loader=prompt_loader)
        self.repair_router = repair_router or RepairRouter()
        self.blueprint_repairer = blueprint_repairer or DeterministicBlueprintRepairer()

    def run(
        self,
        workflow_state: WorkflowRunState,
        validation_report: ValidationReport,
        repair_iteration: int = 1,
    ) -> RepairAttempt:
        """Create a mock repair attempt that preserves the routing decision."""
        if not validation_report.all_issues:
            raise AgentExecutionError("No validation issues were provided for repair.")

        input_payload = {
            "workflow_state": workflow_state,
            "validation_report": validation_report,
            "repair_iteration": repair_iteration,
            "repair_routes": [
                route.model_dump(mode="json")
                for route in self.repair_router.route_report(validation_report)
            ],
        }
        output = _deterministic_repair_attempt(
            validation_report,
            repair_iteration,
            self.repair_router,
        )
        self._record_generated_output(
            input_payload=input_payload,
            output=output,
            execution_mode="mock",
            output_source="mock_generator",
        )
        return output

    def run_blueprint_repair(
        self,
        schema_context: SchemaContext,
        extraction_blueprint: ExtractionBlueprint,
        validation_issues: list[ValidationIssue],
        repair_iteration: int = 1,
        process_selection: ProcessSelection | None = None,
    ) -> BlueprintRepairResult:
        """Apply the first supported deterministic Agent 3 blueprint repair."""
        repairable_issues = _repairable_blueprint_issues(validation_issues)
        from app.validation.endpoint_extension import exact_endpoint_extension
        repairable_issues += [
            issue
            for issue in validation_issues
            if issue not in repairable_issues
            and exact_endpoint_extension(schema_context, extraction_blueprint, issue)
            is not None
        ]
        if not repairable_issues:
            raise AgentExecutionError(
                "No deterministic Agent 3 blueprint repair is available."
            )

        if any(
            issue.code == DUPLICATE_EVENT_ID_EXPRESSION_CODE
            for issue in repairable_issues
        ):
            result = self.blueprint_repairer.repair_duplicate_event_id_expressions(
                schema_context,
                extraction_blueprint,
                repairable_issues,
            )
        elif any(
            issue.code == CONTEXT_OBJECT_LOW_E2O_CODE for issue in repairable_issues
        ):
            result = self.blueprint_repairer.repair_context_object_e2o_mappings(
                schema_context,
                extraction_blueprint,
                repairable_issues,
            )
        elif any(
            issue.code == EXPECTED_LIFECYCLE_EVENT_MISSING_CODE
            and _is_deterministic_safe_lifecycle_issue(issue)
            for issue in repairable_issues
        ):
            result = self.blueprint_repairer.repair_deterministic_safe_lifecycle_e2o(
                schema_context,
                extraction_blueprint,
                repairable_issues,
            )
        else:
            result = self.blueprint_repairer.repair_evidence_guided_semantics(
                schema_context,
                extraction_blueprint,
                repairable_issues,
                process_selection=process_selection,
            )

        self._record_generated_output(
            input_payload={
                "schema_context": schema_context,
                "extraction_blueprint": extraction_blueprint,
                "validation_issues": repairable_issues,
                "repair_iteration": repair_iteration,
            },
            output=result,
            execution_mode="deterministic",
            output_source="deterministic_generator",
        )
        return result

    def run_hybrid_blueprint_repair(
        self,
        schema_context: SchemaContext,
        process_selection: ProcessSelection,
        extraction_blueprint: ExtractionBlueprint,
        validation_issues: list[ValidationIssue],
        previous_rejection: dict | None = None,
        diagnostic_context: dict | None = None,
    ) -> RepairPlan:
        """Return only an evidence-bounded semantic Blueprint patch."""
        from app.domain.source_identity import composite_key_recipes

        if not validation_issues:
            raise AgentExecutionError(
                "No supported semantic Blueprint issue was provided."
            )
        from app.domain.relation_semantics import E2O_OBJECT_ROLE_KEYS
        from app.evidence.agent3_loop import _component_payloads
        from app.evidence.models import PartialBlueprintProposal
        from app.evidence.signatures import stable_signature

        relevant_tables = _relevant_table_names(
            process_selection,
            validation_issues,
        )
        relevant_tables.update(
            mapping.source_table for mapping in extraction_blueprint.object_mappings
        )
        relevant_tables.update(
            mapping.source_table for mapping in extraction_blueprint.event_mappings
        )
        evidence_catalog = build_schema_evidence_catalog(schema_context)
        # Keep every admissible path ID, but let the shared prompt serializer
        # encode repeated path walks by their cardinality references.
        repair_catalog = evidence_catalog.model_copy(
            update={
                "path_candidates": [
                    p
                    for p in evidence_catalog.path_candidates
                    if p.source_table in relevant_tables
                    and p.target_table in relevant_tables
                ],
                "inferred_relations": [
                    r
                    for r in evidence_catalog.inferred_relations
                    if r.source_table in relevant_tables
                    and r.target_table in relevant_tables
                ],
            }
        )
        plan = self._request_structured_output(
            input_payload={
                **extraction_input_payload(schema_context),
                "repair_task": {
                    "target_artifact": "extraction_blueprint",
                    "repair_route": "agent3_blueprint",
                    "purpose": "Propose a source-supported modifying patch; "
                    "warning acceptance is abstention, not repair.",
                },
                "blueprint_signature": stable_signature(
                    extraction_blueprint.model_dump(mode="json")
                ),
                "current_components": _component_payloads(
                    PartialBlueprintProposal.from_blueprint(extraction_blueprint)
                ),
                "allowed_object_role_keys": sorted(E2O_OBJECT_ROLE_KEYS),
                "previous_rejection": previous_rejection,
                "process_selection": process_selection,
                "extraction_blueprint": extraction_blueprint,
                "validation_issues": validation_issues,
                "composite_key_recipes": composite_key_recipes(
                    schema_context, relevant_tables
                ),
                "relevant_schema_tables": [
                    table.model_copy(
                        update={"sample_rows": (table.sample_rows or [])[:3]}
                    )
                    for table in _relevant_schema_tables(
                        schema_context, process_selection, validation_issues
                    )
                ],
                "relevant_foreign_keys": _relevant_foreign_keys(
                    schema_context,
                    process_selection,
                ),
                "relevant_evidence_catalog": repair_catalog,
                "allowed_patch_operations": [
                    "revise_blueprint_components",
                    "add_event_mapping",
                    "add_join_path",
                    "attach_join_path_candidate",
                    "normalize_o2o_endpoints",
                    "update_e2o_object_role",
                    "invert_o2o_relation",
                    "update_o2o_relation_semantics",
                    "move_attribute_scope",
                    "add_attribute_mapping",
                    "add_o2o_mapping",
                    "add_e2o_mapping",
                    "remove_e2o_mapping",
                    "add_assumption",
                    "accept_warning",
                ],
                "diagnostic_context": diagnostic_context,
                "constraints": {
                    "target_artifact": "extraction_blueprint",
                    "patch_only": True,
                    "do_not_regenerate_blueprint": True,
                    "triggering_issue_ids": [
                        issue.issue_id for issue in validation_issues
                    ],
                },
            },
            response_model=HybridBlueprintRepairPlan,
            retry_on_parse_failure=True,
        )
        if plan is None:
            raise AgentExecutionError(
                "Hybrid Blueprint repair returned invalid structured JSON twice."
            )
        return RepairPlan.model_validate(plan.model_dump(mode="json"))


def _deterministic_repair_attempt(
    validation_report: ValidationReport,
    repair_iteration: int,
    repair_router: RepairRouter,
) -> RepairAttempt:
    routes = repair_router.route_report(validation_report)
    issue_ids = [route.issue_id for route in routes]
    issue_codes_by_id = {
        issue.issue_id: issue.code for issue in validation_report.all_issues
    }
    primary_route = routes[0] if routes else None
    primary_target = (
        primary_route.repair_target
        if primary_route is not None
        else RepairTarget.HUMAN_REVIEW
    )
    repair_strategy = (
        primary_route.repair_strategy
        if primary_route is not None
        else RepairStrategy.HUMAN_REVIEW
    )
    route_summary = [
        (
            f"{route.issue_id} -> {route.repair_target.value} via "
            f"{route.repair_strategy.value} ({route.reason})"
        )
        for route in routes
    ]
    human_review_required = primary_target == RepairTarget.HUMAN_REVIEW
    return RepairAttempt(
        repair_iteration=repair_iteration,
        issue_ids=issue_ids,
        issue_codes=[issue_codes_by_id[issue_id] for issue_id in issue_ids],
        repair_target=primary_target,
        repair_strategy=repair_strategy,
        input_artifact_type="validation_report",
        output_artifact_type=None,
        operation_signature=(
            "route:"
            + "|".join(
                f"{route.issue_id}:{route.repair_target.value}:"
                f"{route.repair_strategy.value}"
                for route in routes
            )
        ),
        prompt_used=None,
        trace_reference=None,
        validation_passed_after_repair=None,
        termination_reason=(
            TerminationReason.HUMAN_REVIEW_REQUIRED
            if human_review_required
            else TerminationReason.AUTOMATIC_REPAIR_UNSUPPORTED
        ),
        invalidates_downstream_artifacts=False,
        no_op=True,
        changes_made=[
            "Mock repair routing recorded for validation issues.",
            *route_summary,
            "Future implementation should regenerate the affected artifact.",
        ],
        success=False,
    )


def _repairable_blueprint_issues(
    validation_issues: list[ValidationIssue],
) -> list[ValidationIssue]:
    repairable_codes = {
        "invalid_materialized_timestamp",
        "json_reference_contract_invalid",
        DUPLICATE_EVENT_ID_EXPRESSION_CODE,
        CONTEXT_OBJECT_LOW_E2O_CODE,
        EXPECTED_LIFECYCLE_EVENT_MISSING_CODE,
        "event_source_identity_missing",
        "event_source_identity_not_separate",
        "event_source_identity_not_primary_key",
        "e2o_qualifier_legacy_untyped",
        "e2o_role_key_missing",
        "e2o_role_key_unknown",
        "e2o_role_namespace_version_invalid",
        "o2o_inverse_predicate_mismatch",
        "o2o_direction_predicate_mismatch",
        "o2o_predicate_namespace_version_invalid",
        "o2o_source_object_id_incompatible",
        "o2o_target_object_id_incompatible",
        "relation_join_path_required",
        "relation_path_candidate_missing",
        "relation_path_candidate_unknown",
        "declared_time_contract_mismatch",
    }
    return [issue for issue in validation_issues if issue.code in repairable_codes]


def _is_deterministic_safe_lifecycle_issue(issue: ValidationIssue) -> bool:
    return any(
        isinstance(evidence.value, dict)
        and evidence.value.get("deterministic_repair_safe") is True
        for evidence in issue.evidence
    )


def _relevant_schema_tables(
    schema_context: SchemaContext,
    process_selection: ProcessSelection,
    issues: list[ValidationIssue],
):
    table_names = _relevant_table_names(process_selection, issues)
    return [table for table in schema_context.tables if table.name in table_names]


def _relevant_table_names(
    process_selection: ProcessSelection,
    issues: list[ValidationIssue],
) -> set[str]:
    table_names = set(process_selection.selected_candidate.relevant_tables)
    for hint in process_selection.selected_candidate.event_hints:
        table_names.add(hint.source_table)
    for issue in issues:
        observed = issue.observed if isinstance(issue.observed, dict) else {}
        for key in ("table", "event_source_table", "object_source_table"):
            value = observed.get(key)
            if isinstance(value, str):
                table_names.add(value)
        for evidence in issue.evidence:
            if isinstance(evidence.value, dict):
                for key in ("event_source_table", "object_source_table"):
                    value = evidence.value.get(key)
                    if isinstance(value, str):
                        table_names.add(value)
    return table_names


def _relevant_foreign_keys(
    schema_context: SchemaContext,
    process_selection: ProcessSelection,
):
    table_names = set(process_selection.selected_candidate.relevant_tables)
    foreign_keys = list(schema_context.foreign_keys)
    for table in schema_context.tables:
        foreign_keys.extend(table.foreign_keys)
    return [
        foreign_key
        for foreign_key in foreign_keys
        if foreign_key.source_table in table_names
        or foreign_key.target_table in table_names
    ]
