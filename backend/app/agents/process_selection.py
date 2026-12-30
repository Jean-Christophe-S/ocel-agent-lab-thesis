from app.agents.base import AgentExecutionError, BaseAgent
from app.domain.models import ProcessCandidate, ProcessCandidateList, ProcessSelection


class ProcessSelectionAgent(BaseAgent):
    """Agent 2: select or justify the target process for extraction."""

    agent_name = "agent_2_process_selection"
    prompt_file = "agent_2_process_selection.md"

    def run(
        self,
        candidates: ProcessCandidateList,
        selected_process_name: str | None = None,
        selected_candidate_id: str | None = None,
        human_in_the_loop: bool = False,
    ) -> ProcessSelection:
        """Record automatic or human-selected process choice deterministically."""
        input_payload = {
            "process_candidates": candidates,
            "selected_process_name": selected_process_name,
            "selected_candidate_id": selected_candidate_id,
            "selection_mode": "human" if human_in_the_loop else "automatic",
        }
        output = _deterministic_selection(
            candidates,
            selected_process_name=selected_process_name,
            selected_candidate_id=selected_candidate_id,
            human_in_the_loop=human_in_the_loop,
        )
        self._record_generated_output(
            input_payload=input_payload,
            output=output,
            execution_mode="mock",
            output_source="mock_generator",
        )
        return output


def _deterministic_selection(
    candidates: ProcessCandidateList,
    selected_process_name: str | None,
    selected_candidate_id: str | None,
    human_in_the_loop: bool,
) -> ProcessSelection:
    if human_in_the_loop:
        if not selected_candidate_id and not selected_process_name:
            raise AgentExecutionError(
                "selected_process_name is required for legacy callers when "
                "human_in_the_loop is true unless selected_candidate_id is provided."
            )
        selected_candidate = _find_candidate(
            candidates,
            selected_candidate_id=selected_candidate_id,
            selected_process_name=selected_process_name,
        )
        selection_mode = "human"
        justification = (
            f"Human selection requested process '{selected_candidate.name}'."
        )
    else:
        selected_candidate = max(
            candidates.candidates,
            key=lambda candidate: candidate.confidence,
        )
        selection_mode = "automatic"
        justification = (
            f"Selected highest-confidence candidate '{selected_candidate.name}' "
            f"with confidence {selected_candidate.confidence:.2f}."
        )

    rejected = [
        f"{candidate.name}: confidence {candidate.confidence:.2f}"
        for candidate in candidates.candidates
        if candidate.name != selected_candidate.name
    ]
    return ProcessSelection(
        selected_process_name=selected_candidate.name,
        selected_candidate_id=selected_candidate.candidate_id,
        selection_mode=selection_mode,
        justification=justification,
        selected_candidate=selected_candidate,
        rejected_candidates_summary=rejected,
    )


def _find_candidate(
    candidates: ProcessCandidateList,
    *,
    selected_candidate_id: str | None,
    selected_process_name: str | None,
) -> ProcessCandidate:
    if selected_candidate_id is not None:
        for candidate in candidates.candidates:
            if candidate.candidate_id == selected_candidate_id:
                return candidate
        available_ids = ", ".join(
            candidate.candidate_id or "legacy-unidentified"
            for candidate in candidates.candidates
        )
        raise AgentExecutionError(
            f"Unknown selected_candidate_id '{selected_candidate_id}'. "
            f"Available candidate IDs: {available_ids}."
        )
    assert selected_process_name is not None
    for candidate in candidates.candidates:
        if candidate.name == selected_process_name:
            return candidate
    available = ", ".join(candidate.name for candidate in candidates.candidates)
    raise AgentExecutionError(
        f"Unknown selected_process_name '{selected_process_name}'. "
        f"Available candidates: {available}."
    )
