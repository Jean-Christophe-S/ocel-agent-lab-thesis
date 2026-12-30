from app.agents.base import AgentExecutionError, BaseAgent, PromptLoader
from app.domain.extraction_input import extraction_input_payload
from app.domain.models import (
    CandidateRepairPlan,
    ProcessCandidate,
    SchemaContext,
    ValidationIssue,
)
from app.llm.types import LLMProvider


class CandidateRepairAgent(BaseAgent):
    """Produce a structured additive patch for the selected Agent-1 candidate."""

    agent_name = "agent_1_candidate_repair"
    prompt_file = "agent_1_candidate_repair.md"

    def __init__(
        self,
        llm_provider: LLMProvider,
        prompt_loader: PromptLoader | None = None,
    ) -> None:
        super().__init__(llm_provider, prompt_loader=prompt_loader)

    def run(
        self,
        schema_context: SchemaContext,
        selected_candidate: ProcessCandidate,
        issues: list[ValidationIssue],
    ) -> CandidateRepairPlan:
        if not issues:
            raise AgentExecutionError(
                "No selected-candidate coverage issue was provided for repair."
            )
        relevant_table_names = set(selected_candidate.relevant_tables)
        for issue in issues:
            table_name = issue.observed.get("table")
            if isinstance(table_name, str):
                relevant_table_names.add(table_name)
        relevant_tables = [
            table
            for table in schema_context.tables
            if table.name in relevant_table_names
        ]
        relevant_foreign_keys = [
            foreign_key
            for foreign_key in schema_context.foreign_keys
            if foreign_key.source_table in relevant_table_names
            or foreign_key.target_table in relevant_table_names
        ]
        for table in relevant_tables:
            relevant_foreign_keys.extend(table.foreign_keys)

        plan = self._request_structured_output(
            input_payload={
                **extraction_input_payload(schema_context),
                "selected_candidate": selected_candidate,
                "coverage_issues": issues,
                "relevant_schema_tables": relevant_tables,
                "relevant_foreign_keys": relevant_foreign_keys,
                "allowed_patch_operations": [
                    "add_candidate_event",
                    "add_relevant_table",
                    "add_candidate_assumption",
                    "add_timestamp_disposition",
                    "accept_candidate_warning",
                ],
                "constraints": {
                    "additive_only": True,
                    "do_not_regenerate_candidate": True,
                    "must_address_triggering_issue_ids": [
                        issue.issue_id for issue in issues
                    ],
                },
            },
            response_model=CandidateRepairPlan,
            retry_on_parse_failure=True,
        )
        if plan is None:
            raise AgentExecutionError(
                "Candidate repair agent returned invalid structured JSON twice."
            )
        return plan
