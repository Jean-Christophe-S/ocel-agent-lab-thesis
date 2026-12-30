import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.agents import (
    AgentExecutionError,
    BlueprintAgent,
    CandidateProcessAgent,
    ProcessSelectionAgent,
    PromptLoader,
    SQLGenerationAgent,
    ValidationRepairAgent,
)
from app.config import load_config
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ExtractionBlueprint,
    ProcessCandidate,
    ProcessCandidateList,
    RepairAttempt,
    RepairStrategy,
    ValidationIssue,
    ValidationReport,
    WorkflowRunMetadata,
    WorkflowRunState,
)
from app.llm.providers import LLMProviderError, MockProvider
from app.workflow.runner import WorkflowConfigurationError, WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest

REFERENCE_BLUEPRINT_PATH = (
    Path(__file__).parents[2]
    / "datasets"
    / "mock_order_to_cash"
    / "ground_truth"
    / "extraction_blueprint.json"
)


def test_prompt_loader_loads_agent_prompt() -> None:
    prompt = PromptLoader().load("agent_1_candidate_processes.md")

    assert "Candidate Process Identification" in prompt


def test_candidate_process_agent_uses_mock_provider_and_fallback() -> None:
    provider = MockProvider()
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider)

    candidates = agent.run(schema_context)

    assert len(candidates.candidates) >= 3
    assert candidates.candidates[0].name == "Order-to-Cash"
    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "fallback"
    assert agent.last_trace.output_source == "fallback_generator"
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.parsing_skipped is False
    assert agent.last_trace.fallback_used is True
    assert agent.last_trace.parsing_success is False
    assert "schema_context" in provider.requests[0].prompt
    assert "Candidate Process Identification" in provider.requests[0].system_prompt


def test_candidate_process_agent_parses_structured_provider_response() -> None:
    expected = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Custom Process",
                description="Structured response supplied by the provider.",
                relevant_tables=["orders"],
                main_object_types=["Order"],
                possible_event_types=["Order Created"],
                confidence=0.91,
                assumptions=["Provider output is valid JSON."],
                risks=[],
            )
        ]
    )
    provider = MockProvider(response=expected.to_json())
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider)

    candidates = agent.run(schema_context)

    assert candidates == expected
    assert len(provider.requests) == 1
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "llm"
    assert agent.last_trace.output_source == "llm_response"
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.parsing_skipped is False
    assert agent.last_trace.parsing_success is True
    assert agent.last_trace.fallback_used is False


def test_candidate_process_agent_retries_invalid_json_and_recovers() -> None:
    expected = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Recovered Process",
                description="Valid JSON returned by the repair retry.",
                relevant_tables=["orders"],
                main_object_types=["Order"],
                possible_event_types=["Order Created"],
                confidence=0.83,
                assumptions=["Retry response validates."],
                risks=["Initial response was invalid."],
            )
        ]
    )
    provider = MockProvider(response=["not json", expected.to_json()])
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider)

    candidates = agent.run(schema_context)

    assert candidates == expected
    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "llm"
    assert agent.last_trace.output_source == "llm_response"
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.parsing_skipped is False
    assert agent.last_trace.parsing_success is True
    assert agent.last_trace.fallback_used is False
    assert agent.last_trace.validation_errors
    assert isinstance(agent.last_trace.raw_response, dict)


def test_candidate_process_agent_fallback_is_marked_after_retry_failure() -> None:
    provider = MockProvider(response=["not json", "also not json"])
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider)

    candidates = agent.run(schema_context)

    assert candidates.candidates[0].name == "Order-to-Cash"
    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "fallback"
    assert agent.last_trace.output_source == "fallback_generator"
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.parsing_skipped is False
    assert agent.last_trace.parsing_success is False
    assert agent.last_trace.fallback_used is True
    assert agent.last_trace.validation_errors


def test_candidate_process_agent_mock_includes_broad_order_to_cash_candidate() -> None:
    provider = MockProvider()
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    agent = CandidateProcessAgent(provider, execution_mode="mock")

    candidates = agent.run(schema_context)
    candidates_by_name = {
        candidate.name: candidate for candidate in candidates.candidates
    }
    broad_candidate = candidates_by_name["Order-to-Cash"]

    assert provider.requests == []
    assert {
        "customers",
        "orders",
        "order_items",
        "products",
        "shipments",
        "invoices",
        "payments",
    } <= set(broad_candidate.relevant_tables)
    assert {
        "Customer",
        "Order",
        "OrderItem",
        "Product",
        "Shipment",
        "Invoice",
        "Payment",
    } <= set(broad_candidate.main_object_types)
    assert {
        "Order Created",
        "Item Added",
        "Shipment Sent",
        "Shipment Delivered",
        "Invoice Issued",
        "Payment Received",
    } <= set(broad_candidate.possible_event_types)
    assert {"Shipment Handling", "Payment Collection"} <= set(candidates_by_name)


def test_candidate_process_agent_mock_includes_venue_end_to_end_candidate() -> None:
    provider = MockProvider()
    schema_context = DatasetManager().inspect_schema("venue_operations_relational")
    agent = CandidateProcessAgent(provider, execution_mode="mock")

    candidates = agent.run(schema_context)
    candidates_by_name = {
        candidate.name: candidate for candidate in candidates.candidates
    }
    broad_candidate = candidates_by_name["Venue Operations End-to-End"]

    assert provider.requests == []
    assert {
        "athletes",
        "competition_sessions",
        "transport_assignments",
    } <= set(broad_candidate.relevant_tables)
    assert {
        "Athlete",
        "CompetitionSession",
        "TransportAssignment",
    } <= set(broad_candidate.main_object_types)
    assert {
        "Athlete Registered",
        "Session Assigned",
        "Transport Assigned",
        "Fast Logistics Approved",
        "Logistics Briefing Completed",
        "Transport Scheduled",
        "Shuttle Departed",
        "Competition Participated",
    } <= set(broad_candidate.possible_event_types)
    assert {
        "Athlete Registration and Logistics Readiness",
        "Competition Session Lifecycle",
        "Athlete Transport Assignment",
    } <= set(candidates_by_name)


def test_workflow_runner_reports_missing_xai_key_for_agent_1_llm_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    config_path = tmp_path / "default.yaml"
    config_path.write_text(
        """
llm:
  default_provider: xai
  default_model: grok-4.3
  temperature: 0.0
  max_tokens: 4000
agents:
  agent_1:
    mode: llm
    provider: xai
    model: grok-4.3
    temperature: 0.0
    max_tokens: 4000
workflow:
  human_in_the_loop: false
  max_repair_iterations: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        runner.create_run(WorkflowRunRequest(human_in_the_loop=False))

    assert exc_info.value.category == "missing_api_key"
    assert "XAI_API_KEY" in exc_info.value.user_message
    assert not (tmp_path / "runs").exists()


def test_process_selection_agent_supports_automatic_and_human_modes() -> None:
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider).run(schema_context)
    agent = ProcessSelectionAgent(provider)

    automatic = agent.run(candidates, human_in_the_loop=False)
    human = agent.run(
        candidates,
        selected_process_name="Payment Collection",
        human_in_the_loop=True,
    )

    assert automatic.selection_mode == "automatic"
    assert automatic.selected_process_name == "Order-to-Cash"
    assert human.selection_mode == "human"
    assert human.selected_process_name == "Payment Collection"
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "mock"
    assert agent.last_trace.output_source == "mock_generator"
    assert agent.last_trace.llm_call_attempted is False
    assert agent.last_trace.parsing_skipped is True
    assert agent.last_trace.parsing_success is None
    assert agent.last_trace.validation_errors == []


def test_process_selection_agent_requires_human_selection_name() -> None:
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider).run(schema_context)
    agent = ProcessSelectionAgent(provider)

    with pytest.raises(AgentExecutionError, match="selected_process_name is required"):
        agent.run(candidates, human_in_the_loop=True)


def test_blueprint_agent_deterministic_mode_uses_no_provider_calls() -> None:
    schema_context, selection = _order_to_cash_agent_3_inputs()
    provider = MockProvider()
    agent = BlueprintAgent(provider, execution_mode="deterministic")

    blueprint = agent.run(schema_context, selection)
    expected = json.loads(REFERENCE_BLUEPRINT_PATH.read_text(encoding="utf-8"))
    event_types = {mapping.event_type for mapping in blueprint.event_mappings}
    linked_event_types = {
        mapping.event_type for mapping in blueprint.event_to_object_mappings
    }
    join_paths = {path.name: path for path in blueprint.join_paths}
    attribute_mappings = {
        (
            mapping.target_scope,
            mapping.target_type,
            mapping.attribute_name,
            mapping.source_expression,
        )
        for mapping in blueprint.attribute_mappings
    }

    assert provider.requests == []
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "deterministic"
    assert agent.last_trace.output_source == "deterministic_generator"
    assert agent.last_trace.llm_call_attempted is False
    assert agent.last_trace.parsing_skipped is True
    assert agent.last_trace.fallback_used is False
    assert blueprint.model_dump(mode="json") == expected
    assert {mapping.object_type for mapping in blueprint.object_mappings} == {
        "Customer",
        "Order",
        "Item",
        "Product",
        "Shipment",
        "Invoice",
        "Payment",
    }
    assert event_types == {
        "Order Created",
        "Item Added",
        "Shipment Sent",
        "Shipment Delivered",
        "Invoice Issued",
        "Payment Received",
    }
    assert event_types <= linked_event_types
    assert all(mapping.timestamp_expression for mapping in blueprint.event_mappings)
    assert all(
        mapping.object_id_expression for mapping in blueprint.object_mappings
    )
    assert {
        (mapping.source_object_type, mapping.target_object_type)
        for mapping in blueprint.object_to_object_mappings
    } == {
        ("Order", "Customer"),
        ("Item", "Order"),
        ("Item", "Product"),
        ("Shipment", "Order"),
        ("Invoice", "Order"),
        ("Payment", "Invoice"),
    }
    assert {
        "payment_to_order",
        "payment_to_customer",
        "invoice_to_customer",
        "shipment_to_customer",
        "item_to_customer",
    } <= set(join_paths)
    assert len(join_paths["payment_to_order"].joins) == 2
    assert len(join_paths["payment_to_customer"].joins) == 3
    assert len(join_paths["invoice_to_customer"].joins) == 2
    assert len(join_paths["shipment_to_customer"].joins) == 2
    assert len(join_paths["item_to_customer"].joins) == 2
    assert {
        (mapping.event_type, mapping.object_type, mapping.join_path)
        for mapping in blueprint.event_to_object_mappings
    } >= {
        ("Order Created", "Customer", None),
        ("Payment Received", "Order", "payment_to_order"),
        ("Payment Received", "Customer", "payment_to_customer"),
        ("Invoice Issued", "Customer", "invoice_to_customer"),
        ("Shipment Sent", "Customer", "shipment_to_customer"),
        ("Shipment Delivered", "Customer", "shipment_to_customer"),
        ("Item Added", "Customer", "item_to_customer"),
    }
    assert attribute_mappings >= {
        ("event", "Payment Received", "amount", "payments.amount"),
        (
            "event",
            "Payment Received",
            "payment_method",
            "payments.payment_method",
        ),
        ("event", "Shipment Sent", "carrier", "shipments.carrier"),
        (
            "event",
            "Shipment Sent",
            "tracking_number",
            "shipments.tracking_number",
        ),
        ("event", "Item Added", "quantity", "order_items.quantity"),
        ("event", "Item Added", "unit_price", "order_items.unit_price"),
        ("object", "Customer", "segment", "customers.segment"),
        ("object", "Product", "category", "products.category"),
        ("object", "Order", "order_status", "orders.order_status"),
        ("object", "Invoice", "invoice_status", "invoices.invoice_status"),
    }


def test_blueprint_agent_uses_relevant_tables_beyond_candidate_hints() -> None:
    schema_context, selection = _order_to_cash_agent_3_inputs()
    selected_candidate = selection.selected_candidate.model_copy(
        update={
            "main_object_types": ["Order"],
            "possible_event_types": ["Order Created"],
        }
    )
    selection = selection.model_copy(
        update={"selected_candidate": selected_candidate}
    )

    blueprint = BlueprintAgent(
        MockProvider(),
        execution_mode="deterministic",
    ).run(schema_context, selection)

    object_mappings = {
        (mapping.object_type, mapping.source_table)
        for mapping in blueprint.object_mappings
    }
    event_mappings = {
        (mapping.event_type, mapping.source_table, mapping.timestamp_expression)
        for mapping in blueprint.event_mappings
    }

    assert ("Product", "products") in object_mappings
    assert any(
        object_type in {"Item", "OrderItem"} and source_table == "order_items"
        for object_type, source_table in object_mappings
    )
    assert (
        "Item Added",
        "order_items",
        "order_items.item_created_at",
    ) in event_mappings


def test_blueprint_agent_llm_mode_parses_valid_provider_response() -> None:
    schema_context, selection = _order_to_cash_agent_3_inputs()
    expected = ExtractionBlueprint.model_validate_json(
        REFERENCE_BLUEPRINT_PATH.read_text(encoding="utf-8")
    )
    provider = MockProvider(response=expected.to_json())
    agent = BlueprintAgent(provider, execution_mode="llm")

    blueprint = agent.run(schema_context, selection)

    assert blueprint == expected
    assert len(provider.requests) == 1
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "llm"
    assert agent.last_trace.output_source == "llm_response"
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.parsing_skipped is False
    assert agent.last_trace.parsing_success is True
    assert agent.last_trace.fallback_used is False
    assert "schema_context" in provider.requests[0].prompt
    assert agent.last_trace.input_snapshot is not None
    assert "schema_evidence_catalog" in agent.last_trace.input_snapshot
    process_selection = agent.last_trace.input_snapshot["process_selection"]
    assert isinstance(process_selection, dict)
    selected_candidate = process_selection["selected_candidate"]
    assert isinstance(selected_candidate, dict)
    assert {
        "name",
        "description",
        "relevant_tables",
        "main_object_types",
        "possible_event_types",
        "assumptions",
        "risks",
    } <= set(selected_candidate)
    assert selected_candidate["name"] == "Order-to-Cash"
    assert selected_candidate["description"]
    assert "order_items" in selected_candidate["relevant_tables"]
    assert "products" in selected_candidate["relevant_tables"]
    assert selected_candidate["main_object_types"]
    assert selected_candidate["possible_event_types"]
    assert selected_candidate["assumptions"]
    assert selected_candidate["risks"]
    system_prompt = (provider.requests[0].system_prompt or "").lower()
    assert "return exactly one valid json object" in system_prompt
    assert "use only existing table names" in system_prompt
    assert "use only existing column names" in system_prompt
    assert "record assumptions and uncertainties explicitly" in system_prompt
    assert "timestamp_expression" in system_prompt
    assert (
        "every event mapping must be connected to at least one object mapping"
        in system_prompt
    )
    assert "event_source_key_expression" in system_prompt
    assert "qualifier_kind: object_role" in system_prompt
    assert "path_candidate_id" in system_prompt
    assert "paid for" not in system_prompt
    assert "payments -> invoices -> orders" not in system_prompt
    assert "object not directly present in the event source table" in system_prompt
    assert "attribute mapping needs a value from another table" in system_prompt
    assert "multi-hop business relation is useful for agent 4" in system_prompt
    assert "event attributes describe values of a specific occurrence" in system_prompt
    assert "object attributes describe stable or persistent properties" in system_prompt
    assert "same table as an event mapping does not by itself prove" in system_prompt
    assert "event scope" in system_prompt
    assert "persistent entity properties belong to object scope" in system_prompt
    assert "does not require a join path" in system_prompt
    assert "not as a complete or closed list" in system_prompt
    assert "inspect every listed table" in system_prompt
    assert "primary key and entity-like semantics" in system_prompt
    assert "process-relevant timestamp columns" in system_prompt
    assert "record the table name and exclusion reason" in system_prompt
    assert "perform a relevant-table coverage pass" in system_prompt
    assert "validate against the `extractionblueprint` schema" in system_prompt


def test_blueprint_agent_llm_mode_retries_invalid_json() -> None:
    schema_context, selection = _order_to_cash_agent_3_inputs()
    expected = ExtractionBlueprint.model_validate_json(
        REFERENCE_BLUEPRINT_PATH.read_text(encoding="utf-8")
    )
    provider = MockProvider(response=["not json", expected.to_json()])
    agent = BlueprintAgent(provider, execution_mode="llm")

    blueprint = agent.run(schema_context, selection)

    assert blueprint == expected
    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "llm"
    assert agent.last_trace.parsing_success is True
    assert agent.last_trace.fallback_used is False
    assert agent.last_trace.validation_errors
    assert "Return only corrected JSON" in provider.requests[1].prompt


def test_blueprint_agent_llm_mode_falls_back_after_repeated_parse_failure() -> None:
    schema_context, selection = _order_to_cash_agent_3_inputs()
    provider = MockProvider(response=["not json", "still not json"])
    agent = BlueprintAgent(provider, execution_mode="llm")

    blueprint = agent.run(schema_context, selection)
    expected = ExtractionBlueprint.model_validate_json(
        REFERENCE_BLUEPRINT_PATH.read_text(encoding="utf-8")
    )

    assert blueprint == expected
    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert agent.last_trace.execution_mode == "fallback"
    assert agent.last_trace.output_source == "fallback_generator"
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.parsing_skipped is False
    assert agent.last_trace.parsing_success is False
    assert agent.last_trace.fallback_used is True
    assert agent.last_trace.validation_errors


def test_blueprint_and_sql_agents_create_mock_artifacts() -> None:
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider).run(schema_context)
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        selected_process_name="Shipment Handling",
        human_in_the_loop=True,
    )

    blueprint_agent = BlueprintAgent(provider)
    blueprint = blueprint_agent.run(schema_context, selection)
    sql_agent = SQLGenerationAgent()
    sql_result = sql_agent.run(schema_context, blueprint)

    assert blueprint.target_process == "Shipment Handling"
    assert {event.event_type for event in blueprint.event_mappings} == {
        "Shipment Created",
        "Shipment Delivered",
    }
    assert blueprint_agent.last_trace is not None
    assert blueprint_agent.last_trace.execution_mode == "deterministic"
    assert blueprint_agent.last_trace.output_source == "deterministic_generator"
    assert blueprint_agent.last_trace.parsing_skipped is True
    assert blueprint_agent.last_trace.parsing_success is None
    assert blueprint_agent.last_trace.validation_errors == []
    assert sql_result.mode == "deterministic"
    assert sql_agent.last_trace is not None
    assert sql_agent.last_trace.execution_mode == "deterministic"
    assert sql_agent.last_trace.output_source == "deterministic_generator"
    assert sql_agent.last_trace.provider == "deterministic"
    assert sql_agent.last_trace.model == "blueprint-to-sql-compiler"
    assert sql_agent.last_trace.llm_call_attempted is False
    assert sql_agent.last_trace.token_usage is None
    assert sql_agent.last_trace.rendered_prompt == ""
    assert sql_agent.last_trace.parsing_skipped is True
    assert sql_agent.last_trace.parsing_success is None
    assert sql_agent.last_trace.validation_errors == []
    assert {table.name for table in sql_result.intermediate_tables} == {
        "events",
        "objects",
        "event_object_relations",
        "object_object_relations",
        "event_attributes",
        "object_attributes",
    }
    assert sql_result.extraction_plan is not None
    assert {
        table.name for table in sql_result.extraction_plan.intermediate_tables
    } == {
        "events",
        "objects",
        "event_object_relations",
        "object_object_relations",
        "event_attributes",
        "object_attributes",
    }
    assert all(
        f"-- intermediate_table: {statement.intermediate_table}"
        in statement.sql
        for statement in sql_result.extraction_plan.statements
    )


def test_validation_repair_agent_proposes_mock_repair() -> None:
    provider = MockProvider()
    state = WorkflowRunState(
        run_id="repair-test",
        dataset_id="mock_order_to_cash",
        config={},
        current_step="validation",
        status="failed",
    )
    report = ValidationReport(
        sql_validation=[
            ValidationIssue(
                issue_id="sql-001",
                category="sql_validation",
                severity="error",
                message="events table is missing timestamp.",
                location="events",
                blocking=True,
            )
        ]
    )

    repair = ValidationRepairAgent(provider).run(state, report)

    assert isinstance(repair, RepairAttempt)
    assert repair.issue_ids == ["sql-001"]
    assert repair.repair_target == "agent4_translation"
    assert repair.success is False


def test_workflow_runner_uses_mock_provider_by_default(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="agent-runner",
        )
    )

    assert isinstance(runner.llm_provider, MockProvider)
    assert len(runner.llm_provider.requests) == 0
    assert [trace.execution_mode for trace in state.agent_traces] == [
        "mock",
        "mock",
        "deterministic",
        "deterministic",
        "deterministic",
    ]
    assert state.config["agent_1"]["mode"] == "mock"
    assert state.config["agent_3"]["mode"] == "deterministic"
    assert state.config_snapshot["agents"]["agent_1"]["mode"] == "mock"
    assert state.config_snapshot["agents"]["agent_3"]["mode"] == "deterministic"
    assert all(trace.validation_errors == [] for trace in state.agent_traces)
    assert state.process_selection is not None
    assert state.process_selection.selected_process_name == "Order-to-Cash"
    assert state.validation_report is not None
    assert state.validation_report.has_blocking_issues is False


def test_workflow_runner_applies_agent_1_mode_override_per_run(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "agent-mode-defaults.yaml"
    _write_mock_agent_config(config_path)
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    state = runner.create_run(
        WorkflowRunRequest(
            agent_1_mode="llm",
            manual_process_selection=True,
            run_id="agent-1-llm-override",
        )
    )
    trace = state.agent_traces[0]

    assert state.status == "waiting_for_process_selection"
    assert state.workflow_variant == "agent_1_llm_mock_workflow"
    assert state.config["agent_1"]["mode"] == "llm"
    assert state.config_snapshot["agents"]["agent_1"]["mode"] == "llm"
    assert trace.agent_name == "agent_1_candidate_processes"
    assert trace.execution_mode == "fallback"
    assert trace.fallback_used is True
    assert load_config(config_path).agents.agent_1.mode == "mock"


def test_workflow_runner_records_agent_3_llm_override_and_fallback(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "agent-mode-defaults.yaml"
    _write_mock_agent_config(config_path)
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    paused = runner.create_run(
        WorkflowRunRequest(
            agent_3_mode="llm",
            manual_process_selection=True,
            run_id="agent-3-llm-fallback",
        )
    )
    state = runner.select_process(paused.run_id, "Order-to-Cash")
    trace = next(
        trace
        for trace in state.agent_traces
        if trace.agent_name == "agent_3_blueprint"
    )
    metadata = WorkflowRunMetadata.from_json_file(
        tmp_path / "runs" / state.run_id / "metadata.json"
    )

    assert state.workflow_variant == "agent_3_llm_mock_workflow"
    assert state.config["agent_3"]["mode"] == "llm"
    assert state.config_snapshot["agents"]["agent_3"]["mode"] == "llm"
    assert metadata.config_snapshot["agents"]["agent_3"]["mode"] == "llm"
    assert trace.execution_mode == "fallback"
    assert trace.output_source == "fallback_generator"
    assert trace.fallback_used is True
    assert trace.parsing_success is False
    assert isinstance(runner.blueprint_agent.llm_provider, MockProvider)
    assert len(runner.blueprint_agent.llm_provider.requests) == 0
    assert trace.provider_attempt_count == 2
    assert state.validation_report is not None
    assert state.validation_report.has_blocking_issues is False
    assert load_config(config_path).agents.agent_3.mode == "deterministic"


def test_workflow_runner_applies_agent_model_overrides_per_run(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "agent-model-defaults.yaml"
    _write_mock_agent_config(config_path)
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    paused = runner.create_run(
        WorkflowRunRequest(
            agent_1_mode="llm",
            agent_1_model="mock-alt",
            agent_3_mode="llm",
            agent_3_model="mock-alt",
            manual_process_selection=True,
            run_id="agent-model-overrides",
        )
    )
    state = runner.select_process(paused.run_id, "Order-to-Cash")
    agent_1_trace = state.agent_traces[0]
    agent_3_trace = next(
        trace
        for trace in state.agent_traces
        if trace.agent_name == "agent_3_blueprint"
    )

    assert state.config["agent_1_model_override"] == "mock-alt"
    assert state.config["agent_3_model_override"] == "mock-alt"
    assert state.config["agent_1"]["model"] == "mock-alt"
    assert state.config["agent_3"]["model"] == "mock-alt"
    assert state.config_snapshot["configured_agents"]["agent_1"]["model"] == "mock"
    assert state.config_snapshot["configured_agents"]["agent_3"]["model"] == "mock"
    assert agent_1_trace.model == "mock-alt"
    assert agent_3_trace.model == "mock-alt"
    assert load_config(config_path).agents.agent_1.model == "mock"


def test_workflow_runner_ignores_model_override_for_non_llm_agent(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "agent-model-defaults.yaml"
    _write_mock_agent_config(config_path)
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    state = runner.create_run(
        WorkflowRunRequest(
            agent_1_mode="mock",
            agent_1_model="mock-alt",
            manual_process_selection=False,
            run_id="ignored-agent-model-override",
        )
    )

    assert state.config["agent_1"]["model"] == "mock"
    assert state.config["agent_1_model_override"] is None
    assert len(runner.llm_provider.requests) == 0


def test_repair_model_overrides_apply_with_deterministic_base_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This test targets the LLM model override, not deterministic repair coverage.
    # The improved planner otherwise resolves the fixture before A5 is invoked.
    from app.validation.repair_taxonomy import blueprint_repair_decision

    def contextual_decision(*args, **kwargs):
        decision = blueprint_repair_decision(*args, **kwargs)
        if (
            decision.automatic
            and decision.strategy == RepairStrategy.DETERMINISTIC_PATCH
        ):
            return replace(decision, strategy=RepairStrategy.TARGETED_LLM_PATCH)
        return decision

    monkeypatch.setattr(
        "app.workflow.runner.blueprint_repair_decision", contextual_decision
    )
    provider_models = []
    original_generate = MockProvider.generate

    def record_generate(provider, request):
        provider_models.append(provider.model)
        return original_generate(provider, request)

    monkeypatch.setattr(MockProvider, "generate", record_generate)
    config_path = tmp_path / "repair-model-defaults.yaml"
    _write_mock_agent_config(config_path)
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    state = runner.create_run(
        WorkflowRunRequest(
            agent_1_mode="mock",
            agent_1_model="mock-alt",
            enable_candidate_repair=True,
            max_candidate_repair_attempts=1,
            agent_3_mode="deterministic",
            agent_3_model="mock-alt",
            enable_repair=True,
            max_repair_attempts=2,
            blueprint_repair_strategy="hybrid",
            manual_process_selection=False,
            run_id="repair-model-overrides",
        )
    )

    assert state.status == "completed"
    repair_trace = next(
        trace
        for trace in state.agent_traces
        if trace.agent_name == "agent_5_validation_repair"
        and trace.llm_call_attempted
    )
    assert repair_trace.model == "mock-alt"
    # Run-scoped providers are restored after completion; capture the real stub calls.
    assert provider_models
    assert set(provider_models) == {"mock-alt"}
    assert repair_trace.validation_errors
    assert state.config["agent_1"]["model"] == "mock-alt"
    assert state.config["agent_3"]["model"] == "mock-alt"
    assert state.config["agent_1_model_override"] == "mock-alt"
    assert state.config["agent_3_model_override"] == "mock-alt"


def test_workflow_runner_rejects_unknown_model_before_creating_run(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "agent-model-defaults.yaml"
    _write_mock_agent_config(config_path)
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    with pytest.raises(
        WorkflowConfigurationError,
        match="configured available models",
    ):
        runner.create_run(
            WorkflowRunRequest(
                agent_1_mode="llm",
                agent_1_model="unknown-model",
                run_id="unknown-agent-model",
            )
        )

    assert not (tmp_path / "runs").exists()


def test_workflow_request_rejects_unsafe_model_identifier() -> None:
    with pytest.raises(ValueError):
        WorkflowRunRequest(agent_1_model="../unsafe model")


def _order_to_cash_agent_3_inputs():
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        human_in_the_loop=False,
    )
    return schema_context, selection


def _write_mock_agent_config(path: Path) -> None:
    path.write_text(
        """
llm:
  default_provider: mock
  default_model: mock
  available_models:
    - mock
    - mock-alt
  temperature: 0.0
  max_tokens: 4000
agents:
  agent_1:
    mode: mock
    provider: mock
    model: mock
  agent_3:
    mode: deterministic
    provider: mock
    model: mock
workflow:
  human_in_the_loop: false
  max_repair_iterations: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )
