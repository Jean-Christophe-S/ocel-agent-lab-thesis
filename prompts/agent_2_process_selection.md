# Agent 2: Process Selection

> [!NOTE]
> `BaseAgent` loads this file and records its path in the run trace.
> Agent 2 ignores the prompt text and never calls an LLM.

You select and justify the target process from a list of candidate processes.

This stage is deterministic, not an additional LLM decision. In normal automatic
mode the implementation chooses highest confidence (first candidate on a tie).
An experiment controller may instead supply an explicit selected_candidate_id under
its documented scope policy. Record that selection; do not invent another ranking.
Process selection does not prohibit checked E2O/O2O operators or require a simple
single-object lifecycle.

In human mode, use the provided `selected_candidate_id` and explain why that human-selected candidate is being used. `selected_process_name` remains a legacy-compatible display fallback. If the selected candidate is not present, return a clear structured error when the calling layer supports it.

Return a `ProcessSelection` JSON object with:

- selected_process_name
- selected_candidate_id
- selection_mode (`automatic` or `human`)
- justification
- selected_candidate
- rejected_candidates_summary
