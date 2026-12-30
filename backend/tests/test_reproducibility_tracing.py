from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.agents import CandidateProcessAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    AgentStepTrace,
    ProcessCandidate,
    ProcessCandidateList,
    WorkflowRunMetadata,
    WorkflowRunState,
)
from app.llm.providers import MockProvider
from app.reproducibility import get_git_commit_hash
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_agent_step_trace_model_serializes() -> None:
    started_at = datetime.now(UTC)
    trace = AgentStepTrace(
        step_name="candidate_processes",
        agent_name="agent_1_candidate_processes",
        provider="mock",
        model="mock",
        temperature=0.0,
        max_tokens=0,
        prompt_template_path="prompts/agent_1_candidate_processes.md",
        rendered_prompt="System prompt\n\nUser prompt",
        input_snapshot={"dataset_id": "mock_order_to_cash"},
        raw_response={"candidates": []},
        parsed_output={"candidates": []},
        execution_mode="mock",
        output_source="mock_generator",
        parsing_skipped=True,
        llm_call_attempted=False,
        parsing_success=None,
        validation_errors=[],
        started_at=started_at,
        finished_at=started_at,
        duration_ms=0.0,
    )

    loaded = AgentStepTrace.from_json(trace.to_json())

    assert loaded == trace
    assert loaded.provider == "mock"
    assert loaded.parsing_skipped is True
    assert loaded.llm_call_attempted is False
    assert loaded.parsing_success is None


def test_mock_provider_agent_call_produces_trace() -> None:
    provider = MockProvider()
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider)

    candidates = agent.run(schema_context)

    assert candidates.candidates[0].name == "Order-to-Cash"
    assert agent.last_trace is not None
    assert agent.last_trace.provider == "mock"
    assert agent.last_trace.model == "mock"
    assert isinstance(agent.last_trace.raw_response, dict)
    assert agent.last_trace.execution_mode == "fallback"
    assert agent.last_trace.output_source == "fallback_generator"
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.parsing_skipped is False
    assert agent.last_trace.parsing_success is False
    assert agent.last_trace.fallback_used is True
    assert agent.last_trace.validation_errors
    assert agent.last_trace.parsed_output == candidates.model_dump(mode="json")
    assert "Candidate Process Identification" in agent.last_trace.rendered_prompt
    assert agent.last_trace.duration_ms >= 0


def test_mock_execution_mode_produces_non_error_trace() -> None:
    provider = MockProvider()
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider, execution_mode="mock")

    candidates = agent.run(schema_context)

    assert candidates.candidates[0].name == "Order-to-Cash"
    assert provider.requests == []
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "mock"
    assert agent.last_trace.output_source == "mock_generator"
    assert agent.last_trace.llm_call_attempted is False
    assert agent.last_trace.parsing_skipped is True
    assert agent.last_trace.parsing_success is None
    assert agent.last_trace.fallback_used is False
    assert agent.last_trace.validation_errors == []
    assert agent.last_trace.raw_response == candidates.model_dump(mode="json")


def test_cost_ticks_are_converted_to_estimated_usd() -> None:
    expected = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Costed Process",
                description="Valid response with token usage metadata.",
                relevant_tables=["orders"],
                main_object_types=["Order"],
                possible_event_types=["Order Created"],
                confidence=0.9,
            )
        ]
    )
    provider = MockProvider(
        response=expected.to_json(),
        raw_response={
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "reasoning_tokens": 10,
                "total_tokens": 150,
                "cost_in_usd_ticks": 123456789,
            }
        },
    )
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider)

    agent.run(schema_context)

    assert agent.last_trace is not None
    assert agent.last_trace.estimated_cost_usd == pytest.approx(0.0123456789)
    assert agent.last_trace.estimated_cost_cents == pytest.approx(1.23456789)


def test_run_level_cost_and_token_summary_is_computed(tmp_path: Path) -> None:
    started_at = datetime.now(UTC)
    trace = AgentStepTrace(
        step_name="candidate_processes",
        agent_name="agent_1_candidate_processes",
        provider="xai",
        model="grok-4.3",
        temperature=0.0,
        max_tokens=4000,
        prompt_template_path="prompts/agent_1_candidate_processes.md",
        rendered_prompt="prompt",
        input_snapshot={"dataset_id": "mock_order_to_cash"},
        raw_response={"candidates": []},
        parsed_output={"candidates": []},
        execution_mode="llm",
        output_source="llm_response",
        parsing_skipped=False,
        llm_call_attempted=True,
        parsing_success=True,
        validation_errors=[],
        started_at=started_at,
        finished_at=started_at,
        duration_ms=0.0,
        token_usage={
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "reasoning_tokens": 10,
            "total_tokens": 150,
            "cost_in_usd_ticks": 200000000,
        },
        estimated_cost_usd=0.02,
    )
    state = WorkflowRunState(
        run_id="cost-run",
        dataset_id="mock_order_to_cash",
        config={},
        current_step="validation",
        status="completed",
        agent_traces=[trace],
    )
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    runner._apply_cost_summary(state)

    assert state.total_estimated_cost_usd == pytest.approx(0.02)
    assert state.total_prompt_tokens == 100
    assert state.total_completion_tokens == 40
    assert state.total_reasoning_tokens == 10
    assert state.total_tokens == 150


def test_missing_git_commit_does_not_crash(tmp_path: Path) -> None:
    assert get_git_commit_hash(tmp_path) is None


def test_workflow_run_saves_metadata_and_trace_files(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="trace-run",
        )
    )

    run_dir = tmp_path / "runs" / "trace-run"
    metadata_path = run_dir / "metadata.json"
    trace_dir = run_dir / "traces"
    prompt_dir = run_dir / "prompts"

    assert metadata_path.exists()
    assert trace_dir.exists()
    assert prompt_dir.exists()
    assert (trace_dir / "agent_1_candidate_processes.json").exists()
    assert (trace_dir / "agent_2_process_selection.json").exists()
    assert (trace_dir / "agent_3_blueprint.json").exists()
    assert (trace_dir / "agent_4_sql_generation.json").exists()
    assert (prompt_dir / "agent_1_candidate_processes.md").exists()
    assert not (prompt_dir / "agent_4_sql_generation.md").exists()

    metadata = WorkflowRunMetadata.from_json_file(metadata_path)

    assert metadata.run_id == "trace-run"
    assert metadata.dataset_id == "mock_order_to_cash"
    assert metadata.workflow_variant == "mock_agent_workflow"
    assert metadata.human_in_the_loop is False
    assert metadata.max_repair_iterations == state.max_repair_iterations
    assert metadata.config_snapshot == state.config_snapshot
    assert len(state.agent_traces) == 5
    assert state.agent_traces[0].agent_name == "agent_1_candidate_processes"
    assert state.agent_traces[0].execution_mode == "mock"
    assert state.agent_traces[0].llm_call_attempted is False
    assert state.agent_traces[0].parsing_skipped is True
    assert state.agent_traces[0].parsing_success is None
    assert state.agent_traces[0].validation_errors == []
    agent_4_trace = state.agent_traces[-1]
    assert agent_4_trace.agent_name == "agent_4_sql_generation"
    assert agent_4_trace.provider == "deterministic"
    assert agent_4_trace.execution_mode == "deterministic"
    assert agent_4_trace.llm_call_attempted is False
    assert agent_4_trace.token_usage is None
    assert state.output_paths["metadata"].endswith("metadata.json")
    assert state.output_paths["trace_agent_1_candidate_processes"].endswith(
        "traces/agent_1_candidate_processes.json"
    )
    assert state.output_paths["prompt_agent_1_candidate_processes"].endswith(
        "prompts/agent_1_candidate_processes.md"
    )
    assert "prompt_agent_4_sql_generation" not in state.output_paths


def test_workflow_state_contains_reproducibility_metadata(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    paused = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=True,
            run_id="metadata-run",
        )
    )
    state = runner.select_process(paused.run_id, "Shipment Handling")

    assert state.workflow_variant == "mock_agent_workflow"
    assert state.human_in_the_loop is True
    assert state.manual_process_selection is True
    assert state.max_repair_iterations >= 0
    assert state.config_snapshot["run"]["selected_process_name"] == "Shipment Handling"
    assert state.git_commit_hash is None or len(state.git_commit_hash) >= 7
    assert state.total_estimated_cost_usd is None
    assert state.total_prompt_tokens == 0
    assert state.total_completion_tokens == 0
    assert state.total_reasoning_tokens == 0
    assert state.total_tokens == 0
