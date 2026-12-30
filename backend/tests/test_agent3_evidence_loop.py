import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.datasets.manager import DatasetManager
from app.domain.models import (
    AttributeMapping,
    CardinalityEvidence,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    SchemaContext,
    SchemaEvidenceCatalog,
)
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    Agent3EvidenceCoordinator,
    Agent3PlanValidationError,
    _component_payloads,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    CompactEvidenceBundle,
    EvidenceInvocationRecord,
    EvidenceInvocationStatus,
    EvidenceLoopCheckpoint,
    EvidenceLoopStatus,
    EvidenceNeed,
    EvidencePolicy,
    EvidencePriority,
    EvidenceQuestionType,
    EvidenceResultShape,
    EvidenceStage,
    PartialBlueprintProposal,
)
from app.evidence.profiling import EvidenceProfiler
from app.evidence.service import EvidenceProbeService
from app.evidence.signatures import stable_signature
from app.evidence.sql_sandbox import (
    EvidenceDatasetChangedError,
    EvidenceExecutionError,
    EvidenceSQLSandbox,
)
from app.evidence.store import EvidenceStore
from app.llm.providers import MockProvider
from app.llm.types import LLMProviderError
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


@pytest.fixture
def agent3_evidence_fixture(
    tmp_path: Path,
) -> tuple[
    DatasetManager,
    Path,
    SchemaContext,
    SchemaEvidenceCatalog,
    ProcessSelection,
]:
    registry = tmp_path / "registry"
    external = tmp_path / "external"
    dataset = registry / "blueprint_fixture"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text(
        "\n".join(
            [
                "id: blueprint_fixture",
                "name: Blueprint Evidence Fixture",
                "description: Generic provider-free Agent 3 fixture.",
                "database: source.sqlite",
                "source_type: sqlite",
                "relative_source_path: blueprint_fixture/source.sqlite",
                "development_only: false",
                "tags: [test]",
                "tables: {}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    source = external / "blueprint_fixture" / "source.sqlite"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as connection:
        connection.executescript(
            """
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                status TEXT,
                occurred_at TEXT
            );
            INSERT INTO orders VALUES
                (1, 'new', '2026-01-01T10:00:00Z'),
                (2, 'done', '2026-01-02T10:00:00Z');
            """
        )
    manager = DatasetManager(registry, external)
    schema = manager.inspect_schema_tier0("blueprint_fixture")
    catalog = build_schema_evidence_catalog(schema)
    candidate = ProcessCandidate(
        name="Order Handling",
        description="Handle orders using recorded occurrence timestamps.",
        relevant_tables=["orders"],
        main_object_types=["Order"],
        possible_event_types=["Order Occurred"],
        confidence=0.7,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate_id=candidate.candidate_id,
        selected_candidate=candidate,
        selection_mode="automatic",
        justification="Highest-confidence schema-grounded candidate.",
    )
    return manager, source, schema, catalog, selection


def _policy(**updates) -> EvidencePolicy:
    return EvidencePolicy(
        enabled=True,
        enhanced_profiling_enabled=True,
        adaptive_evidence_enabled=True,
        max_requests_per_round=3,
        max_rounds_per_stage=2,
        max_rounds_per_run=4,
    ).model_copy(update=updates)


def _partial() -> PartialBlueprintProposal:
    return PartialBlueprintProposal(
        target_process="Order Handling",
        extraction_scope="Order occurrence records.",
        object_mappings=[
            ObjectMapping(
                object_type="Order",
                source_table="orders",
                object_id_expression="orders.order_id",
                object_role="primary",
            )
        ],
    )


def _need(
    probe_type: EvidenceQuestionType = EvidenceQuestionType.TIMESTAMP_PROFILE,
    *,
    need_id: str = "order-occurrence-timestamp",
) -> EvidenceNeed:
    column = (
        "occurred_at"
        if probe_type is EvidenceQuestionType.TIMESTAMP_PROFILE
        else "status"
    )
    return EvidenceNeed(
        need_id=need_id,
        stage=EvidenceStage.AGENT_3,
        requesting_component="event:Order Occurred",
        question_type=probe_type,
        question="What bounded source evidence supports this event mapping?",
        rationale="The mapping must be based on observed source values.",
        decision_to_support="Whether the event mapping can be finalized.",
        tables=["orders"],
        columns={"orders": [column]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
        priority=EvidencePriority.BLOCKING,
        blocking=True,
    )


def _initial_plan(selection: ProcessSelection) -> BlueprintPlanningEnvelope:
    return BlueprintPlanningEnvelope(
        plan_id="initial-blueprint-plan",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=_partial(),
        evidence_needs=[_need()],
        unresolved_decisions=["The event timestamp still requires profiling."],
        rationale="Defer executable SQL mappings until evidence is available.",
    )


def _executable(partial: PartialBlueprintProposal) -> ExtractionBlueprint:
    payload = partial.model_dump(mode="python")
    payload.update(
        event_mappings=[
            EventMapping(
                event_type="Order Occurred",
                activity_label="Order Occurred",
                source_table="orders",
                event_id_expression=(
                    "'order-occurred-' || CAST(orders.order_id AS TEXT)"
                ),
                timestamp_expression="orders.occurred_at",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Order Occurred",
                object_type="Order",
                object_id_expression="orders.order_id",
                qualifier="updates",
            )
        ],
    )
    return ExtractionBlueprint.model_validate(payload)


class _ScriptedBlueprintAgent:
    execution_mode = "mock"
    last_trace = None

    def __init__(self, revision) -> None:
        self.revision = revision
        self.calls = 0
        self.bundles = []

    def revise_evidence_plan(
        self,
        current_plan,
        evidence_bundle,
        _schema,
        _catalog,
        _selection,
        *,
        input_artifact_signature,
        round_number,
    ):
        self.calls += 1
        self.bundles.append(evidence_bundle)
        return self.revision(
            current_plan,
            evidence_bundle,
            input_artifact_signature,
            round_number,
        )


class _FailOnceProbeService:
    def __init__(self, delegate: EvidenceProbeService) -> None:
        self.delegate = delegate
        self.failed = False

    def execute(self, *args, **kwargs):
        if not self.failed:
            self.failed = True
            raise EvidenceExecutionError(
                "query_timeout",
                "Simulated transient deterministic probe timeout.",
            )
        return self.delegate.execute(*args, **kwargs)


def _coordinator(
    manager: DatasetManager,
    source: Path,
    tmp_path: Path,
) -> Agent3EvidenceCoordinator:
    return Agent3EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=EvidenceProbeService(
            datasets=manager,
            sandbox=EvidenceSQLSandbox([source.parent]),
            store=EvidenceStore(tmp_path / "cache"),
        ),
    )


def _run(
    fixture,
    tmp_path: Path,
    agent,
    *,
    plan: BlueprintPlanningEnvelope | None = None,
    policy: EvidencePolicy | None = None,
    checkpoint: EvidenceLoopCheckpoint | None = None,
):
    manager, source, schema, catalog, selection = fixture
    return _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan or _initial_plan(selection),
        agent=agent,
        policy=policy or _policy(),
        run_id="agent3-test",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "run",
        checkpoint=checkpoint,
    )


def _final_revision(current, bundle, signature, round_number):
    evidence_ids = [item.evidence_id for item in bundle.items]
    summary_ids = [item.summary_id for item in bundle.items]
    partial = current.partial_blueprint_proposal.model_copy(
        update={
            "event_mappings": _executable(
                current.partial_blueprint_proposal
            ).event_mappings,
            "event_to_object_mappings": _executable(
                current.partial_blueprint_proposal
            ).event_to_object_mappings,
        }
    )
    return BlueprintPlanningEnvelope(
        plan_id=f"final-blueprint-plan-{round_number}",
        input_artifact_signature=signature,
        partial_blueprint_proposal=partial,
        executable_blueprint=_executable(current.partial_blueprint_proposal),
        revised_component_keys=[
            "event:Order Occurred",
            "e2o:Order Occurred:Order",
        ],
        preserved_component_keys=["scope", "object:Order"],
        evidence_ids=evidence_ids,
        summary_ids=summary_ids,
        rationale="The bounded timestamp profile supports finalization.",
    )


def test_blocking_need_can_defer_executable_blueprint() -> None:
    partial = _partial()
    blueprint = _executable(partial)

    with pytest.raises(ValidationError, match="Blocking evidence needs"):
        BlueprintPlanningEnvelope(
            plan_id="invalid-blocking-plan",
            input_artifact_signature=stable_signature({"selection": 1}),
            partial_blueprint_proposal=partial,
            evidence_needs=[_need()],
            executable_blueprint=blueprint,
            rationale="Invalid all-at-once plan.",
        )


def test_targeted_revision_finalizes_and_links_evidence(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    agent = _ScriptedBlueprintAgent(_final_revision)

    result = _run(agent3_evidence_fixture, tmp_path, agent)

    assert result.executable_blueprint is not None
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert agent.calls == 1
    assert result.checkpoint.blueprint_lineage[0].revised_component_keys == [
        "event:Order Occurred",
        "e2o:Order Occurred:Order",
    ]
    manifest = result.checkpoint.blueprint_evidence_manifest
    assert manifest is not None
    assert {entry.component_key for entry in manifest.entries} == {
        "event:Order Occurred",
        "e2o:Order Occurred:Order",
    }
    assert all(entry.evidence_ids for entry in manifest.entries)
    run_dir = tmp_path / "run" / "evidence" / "agent_3"
    assert (run_dir / "final_executable_blueprint.json").is_file()
    assert (run_dir / "evidence_manifest.json").is_file()


def test_initial_plan_accepts_schema_catalog_evidence_and_statistics(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    catalog = catalog.model_copy(
        update={
            "cardinalities": [
                CardinalityEvidence(
                    evidence_id="cardinality:orders:self",
                    source_table="orders",
                    source_columns=["order_id"],
                    target_table="orders",
                    target_columns=["order_id"],
                    relationship="one_to_one",
                    source_columns_unique=True,
                    reverse_expansion_possible=False,
                    rationale="Synthetic deterministic summary for namespace testing.",
                )
            ]
        }
    )
    blueprint = _executable(_partial())
    assert catalog.available_evidence_ids
    assert catalog.available_summary_ids
    plan = BlueprintPlanningEnvelope(
        plan_id="catalog-grounded-initial-plan",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        evidence_ids=sorted(catalog.available_evidence_ids),
        summary_ids=sorted(catalog.available_summary_ids),
        rationale="The initial plan cites deterministic schema catalog evidence.",
    )
    agent = _ScriptedBlueprintAgent(_final_revision)

    Agent3EvidenceCoordinator._validate_plan(
        plan,
        expected_input_signature=artifact_signature(selection),
        previous=None,
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        outcomes=[],
    )
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=agent,
        policy=_policy(),
        run_id="agent3-catalog-citations",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    assert result.executable_blueprint == blueprint
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
    assert agent.calls == 0


def test_optional_invalid_evidence_metadata_preserves_executable_blueprint(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    selection = agent3_evidence_fixture[-1]
    blueprint = _executable(_partial())
    plan = BlueprintPlanningEnvelope(
        plan_id="invalid-optional-evidence-plan",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        evidence_ids=["not-in-the-schema-catalog"],
        rationale="The executable mapping remains usable without optional metadata.",
    )
    agent = _ScriptedBlueprintAgent(_final_revision)

    result = _run(agent3_evidence_fixture, tmp_path, agent, plan=plan)

    assert result.executable_blueprint == blueprint
    assert result.checkpoint.stop_reason == (
        "optional_evidence_contract_rejected:unavailable_evidence_ids"
    )
    assert agent.calls == 0
    diagnostic = json.loads(
        (
            tmp_path / "run" / "evidence" / "agent_3" / "initial_plan_validation.json"
        ).read_text(encoding="utf-8")
    )
    assert diagnostic["error_code"] == "unavailable_evidence_ids"
    assert diagnostic["executable_blueprint_preserved"] is True


def test_core_initial_plan_mismatch_remains_blocking_and_is_diagnostic(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    blueprint = _executable(_partial())
    plan = BlueprintPlanningEnvelope(
        plan_id="wrong-input-plan",
        input_artifact_signature=stable_signature({"wrong": "selection"}),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        rationale="This plan deliberately targets the wrong input artifact.",
    )

    with pytest.raises(
        Agent3PlanValidationError,
        match="does not target the current artifact",
    ) as captured:
        _run(
            agent3_evidence_fixture,
            tmp_path,
            _ScriptedBlueprintAgent(_final_revision),
            plan=plan,
        )

    assert captured.value.code == "input_artifact_signature_mismatch"
    checkpoint = EvidenceLoopCheckpoint.model_validate_json(
        (tmp_path / "run" / "evidence" / "agent_3" / "checkpoint.json").read_text(
            encoding="utf-8"
        )
    )
    assert checkpoint.status is EvidenceLoopStatus.INTERRUPTED
    assert checkpoint.stop_reason == (
        "invalid_initial_plan:input_artifact_signature_mismatch"
    )


def test_revision_cannot_change_undeclared_or_preserved_component(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    def invalid_revision(current, bundle, signature, round_number):
        del bundle, round_number
        changed = current.partial_blueprint_proposal.model_copy(
            update={
                "object_mappings": [
                    current.partial_blueprint_proposal.object_mappings[0].model_copy(
                        update={"object_id_expression": "orders.status"}
                    )
                ]
            }
        )
        return BlueprintPlanningEnvelope(
            plan_id="invalid-preservation",
            input_artifact_signature=signature,
            partial_blueprint_proposal=changed,
            preserved_component_keys=["object:Order"],
            rationale="Attempted to overwrite an unaffected mapping.",
        )

    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        _ScriptedBlueprintAgent(invalid_revision),
    )

    assert result.executable_blueprint is None
    assert result.checkpoint.stop_reason == "invalid_blueprint_revision"
    assert result.planning_envelope == _initial_plan(agent3_evidence_fixture[-1])
    rejection = json.loads(
        (tmp_path / "run/evidence/agent_3/round_01/revision_validation.json").read_text(
            encoding="utf-8"
        )
    )
    assert rejection["accepted"] is False
    assert rejection["code"] == "undeclared_component_change"


def test_revision_payload_supplies_validator_keys_including_free_text_hashes(
    agent3_evidence_fixture,
) -> None:
    from app.agents.blueprint import BlueprintAgent

    _, _, schema, catalog, selection = agent3_evidence_fixture
    plan = _initial_plan(selection)
    plan.partial_blueprint_proposal.assumptions = ["Keep this existing assumption."]
    bundle = CompactEvidenceBundle(
        bundle_id="keys-only-test",
        stage="agent_3",
        round_number=1,
        items=[],
        omitted_summary_ids=[],
        selection_digest=stable_signature("keys-only-test"),
    )
    payload = BlueprintAgent._blueprint_revision_payload(
        plan,
        bundle,
        schema,
        catalog,
        selection,
        input_artifact_signature=artifact_signature(plan),
        round_number=1,
    )
    keys = payload["current_component_keys"]
    assert set(keys) == set(_component_payloads(plan.partial_blueprint_proposal))
    assert "object:Order" in keys
    assert any(key.startswith("assumption:") for key in keys)
    assert "assumptions" in payload["constraints"]["annotation_replacements_allowed"]


def test_identical_targeted_probe_is_not_repeated(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    def repeat_need(current, bundle, signature, round_number):
        return BlueprintPlanningEnvelope(
            plan_id=f"repeat-{round_number}",
            input_artifact_signature=signature,
            partial_blueprint_proposal=current.partial_blueprint_proposal,
            evidence_needs=[_need(need_id="same-database-work")],
            unresolved_decisions=current.unresolved_decisions,
            evidence_ids=[item.evidence_id for item in bundle.items],
            summary_ids=[item.summary_id for item in bundle.items],
            preserved_component_keys=["scope", "object:Order"],
            rationale="Requesting the same physical profile is a bounded no-op.",
        )

    agent = _ScriptedBlueprintAgent(repeat_need)
    result = _run(agent3_evidence_fixture, tmp_path, agent)

    assert agent.calls == 1
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert result.checkpoint.stop_reason in {
        "identical_request_signature",
        "no_op_revision",
    }


def test_semantically_unchanged_plan_stops_as_no_op(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    def no_op(current, bundle, signature, round_number):
        return BlueprintPlanningEnvelope(
            plan_id=f"renamed-no-op-{round_number}",
            input_artifact_signature=signature,
            partial_blueprint_proposal=current.partial_blueprint_proposal,
            evidence_needs=current.evidence_needs,
            unresolved_decisions=current.unresolved_decisions,
            preserved_component_keys=["scope", "object:Order"],
            evidence_ids=[item.evidence_id for item in bundle.items],
            summary_ids=[item.summary_id for item in bundle.items],
            rationale="A new plan identifier does not make this a changed state.",
        )

    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        _ScriptedBlueprintAgent(no_op),
    )

    assert result.checkpoint.stop_reason == "no_op_revision"
    assert len(result.checkpoint.rounds) == 1


def test_a_b_a_blueprint_state_oscillation_is_stopped(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    def oscillate(current, bundle, signature, round_number):
        scope = (
            "Temporarily broadened order occurrence records."
            if round_number == 1
            else "Order occurrence records."
        )
        next_need = (
            _need(EvidenceQuestionType.TOP_VALUES, need_id="status-values")
            if round_number == 1
            else _need()
        )
        unresolved = (
            ["Status semantics require one bounded distribution."]
            if round_number == 1
            else ["The event timestamp still requires profiling."]
        )
        return BlueprintPlanningEnvelope(
            plan_id=f"oscillation-{round_number}",
            input_artifact_signature=signature,
            partial_blueprint_proposal=current.partial_blueprint_proposal.model_copy(
                update={"extraction_scope": scope}
            ),
            evidence_needs=[next_need],
            unresolved_decisions=unresolved,
            revised_component_keys=["scope"],
            preserved_component_keys=["object:Order"],
            evidence_ids=[item.evidence_id for item in bundle.items],
            summary_ids=[item.summary_id for item in bundle.items],
            rationale="Exercise semantic A to B to A loop detection.",
        )

    agent = _ScriptedBlueprintAgent(oscillate)
    result = _run(agent3_evidence_fixture, tmp_path, agent)

    assert agent.calls == 2
    assert result.checkpoint.stop_reason == "artifact_oscillation"
    assert len(result.checkpoint.rounds) == 2


def test_two_round_limit_keeps_only_new_bundle_items(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    def continue_twice(current, bundle, signature, round_number):
        next_need = (
            _need(EvidenceQuestionType.TOP_VALUES, need_id="status-values")
            if round_number == 1
            else _need(EvidenceQuestionType.DISTINCT_COUNT, need_id="status-count")
        )
        return BlueprintPlanningEnvelope(
            plan_id=f"continue-{round_number}",
            input_artifact_signature=signature,
            partial_blueprint_proposal=current.partial_blueprint_proposal,
            evidence_needs=[next_need],
            unresolved_decisions=["More evidence was requested."],
            evidence_ids=[item.evidence_id for item in bundle.items],
            summary_ids=[item.summary_id for item in bundle.items],
            preserved_component_keys=["scope", "object:Order"],
            rationale="Continue within the explicit two-round bound.",
        )

    agent = _ScriptedBlueprintAgent(continue_twice)
    result = _run(agent3_evidence_fixture, tmp_path, agent)

    assert agent.calls == 2
    assert len(result.checkpoint.rounds) == 2
    assert all(len(bundle.items) == 1 for bundle in agent.bundles)
    assert not (
        {item.summary_id for item in agent.bundles[0].items}
        & {item.summary_id for item in agent.bundles[1].items}
    )
    assert result.checkpoint.stop_reason == "max_rounds_reached"


def test_unknown_provider_outcome_is_never_retried(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    selection = agent3_evidence_fixture[-1]
    plan = _initial_plan(selection)
    policy = _policy()
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="agent3-interrupted-provider",
        stage=EvidenceStage.AGENT_3,
        status=EvidenceLoopStatus.INTERRUPTED,
        policy_snapshot=policy,
        budget_ledger=EvidenceBudgetTracker(policy).snapshot(),
        artifact_signatures=[artifact_signature(plan)],
        blueprint_planning_envelope=plan,
        invocations=[
            EvidenceInvocationRecord(
                invocation_id="provider-in-flight",
                kind="provider",
                signature=stable_signature({"provider": "unknown"}),
                status=EvidenceInvocationStatus.IN_FLIGHT,
                round_number=1,
                provider="mocked-provider",
                model="mocked-model",
            )
        ],
    )
    agent = _ScriptedBlueprintAgent(_final_revision)

    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        agent,
        plan=plan,
        policy=policy,
        checkpoint=checkpoint,
    )

    assert agent.calls == 0
    assert result.checkpoint.stop_reason == "unknown_provider_outcome"


@pytest.mark.parametrize("invalid_request", [False, True])
def test_optional_probe_failure_preserves_existing_executable_blueprint(
    agent3_evidence_fixture,
    tmp_path: Path,
    monkeypatch,
    invalid_request,
) -> None:
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    delegate = _coordinator(manager, source, tmp_path).probe_service
    coordinator = Agent3EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=_FailOnceProbeService(delegate),
    )
    if invalid_request:
        from app.evidence.probes import EvidenceProbeCompilerError

        def rejected(*args, **kwargs):
            raise EvidenceProbeCompilerError("Probe requires exactly one table.")

        monkeypatch.setattr(coordinator.probe_service, "execute", rejected)
    blueprint = _executable(_partial())
    optional_need = _need().model_copy(
        update={"blocking": False, "priority": EvidencePriority.NORMAL}
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="optional-probe-plan",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        evidence_needs=[optional_need],
        rationale="The probe can enrich but is not required for execution.",
    )
    agent = _ScriptedBlueprintAgent(_final_revision)

    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=agent,
        policy=_policy(),
        run_id="agent3-optional-probe",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    assert result.executable_blueprint == blueprint
    expected = "invalid_probe_request" if invalid_request else "query_timeout"
    assert result.checkpoint.stop_reason == f"optional_probe_failed:{expected}"
    assert result.checkpoint.rounds[0].status == "stopped"
    assert result.checkpoint.invocations[0].status is EvidenceInvocationStatus.FAILED
    assert agent.calls == 0


def test_dataset_change_never_uses_optional_executable_fallback(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, _source, schema, catalog, selection = agent3_evidence_fixture
    blueprint = _executable(_partial())
    optional_need = _need().model_copy(
        update={"blocking": False, "priority": EvidencePriority.NORMAL}
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="dataset-change-plan",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        evidence_needs=[optional_need],
        rationale="A changed dataset invalidates all prior source assumptions.",
    )

    class DatasetChangedProbeService:
        @staticmethod
        def execute(*_args, **_kwargs):
            raise EvidenceDatasetChangedError(
                "dataset_changed_during_run",
                "The source changed after provenance capture.",
            )

    coordinator = Agent3EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=DatasetChangedProbeService(),
    )
    checkpoints = []

    with pytest.raises(EvidenceDatasetChangedError, match="source changed"):
        coordinator.run(
            schema=schema,
            catalog=catalog,
            process_selection=selection,
            initial_plan=plan,
            agent=_ScriptedBlueprintAgent(_final_revision),
            policy=_policy(),
            run_id="agent3-dataset-change",
            dataset_id="blueprint_fixture",
            dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
            run_directory=tmp_path / "run",
            on_checkpoint=lambda checkpoint: checkpoints.append(
                checkpoint.model_copy(deep=True)
            ),
        )

    assert checkpoints[-1].status is EvidenceLoopStatus.INTERRUPTED
    assert checkpoints[-1].stop_reason == "dataset_changed_during_run"


def test_optional_revision_provider_timeout_preserves_initial_blueprint(
    agent3_evidence_fixture,
    tmp_path: Path,
) -> None:
    selection = agent3_evidence_fixture[-1]
    blueprint = _executable(_partial())
    optional_need = _need().model_copy(
        update={"blocking": False, "priority": EvidencePriority.NORMAL}
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="optional-provider-revision-plan",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        evidence_needs=[optional_need],
        rationale="The existing Blueprint is executable before optional revision.",
    )

    def provider_timeout(*_args, **_kwargs):
        raise LLMProviderError(
            "The optional evidence revision timed out.",
            provider="mock",
            model="mock-model",
            category="timeout",
            retryable=True,
        )

    agent = _ScriptedBlueprintAgent(provider_timeout)
    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        agent,
        plan=plan,
    )

    assert result.executable_blueprint == blueprint
    assert result.checkpoint.stop_reason == (
        "optional_revision_provider_failed:timeout"
    )
    assert result.checkpoint.rounds[0].status == "stopped"
    assert agent.calls == 1


def test_legacy_interrupted_deterministic_probe_resumes_without_provider_call(
    agent3_evidence_fixture,
    tmp_path: Path,
    monkeypatch,
) -> None:
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    delegate = _coordinator(manager, source, tmp_path).probe_service
    coordinator = Agent3EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=_FailOnceProbeService(delegate),
    )
    agent = _ScriptedBlueprintAgent(_final_revision)
    plan = _initial_plan(selection)
    policy = _policy()
    checkpoints = []
    run_directory = tmp_path / "run"

    with monkeypatch.context() as legacy:
        legacy.setattr(
            "app.evidence.agent3_loop.is_recoverable_probe_failure", lambda _: False
        )
        with pytest.raises(EvidenceExecutionError, match="transient"):
            coordinator.run(
                schema=schema,
                catalog=catalog,
                process_selection=selection,
                initial_plan=plan,
                agent=agent,
                policy=policy,
                run_id="agent3-resume",
                dataset_id="blueprint_fixture",
                dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
                run_directory=run_directory,
                on_checkpoint=lambda checkpoint: checkpoints.append(
                    checkpoint.model_copy(deep=True)
                ),
            )

    interrupted = checkpoints[-1]
    assert interrupted.status is EvidenceLoopStatus.INTERRUPTED
    resumed = coordinator.run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=agent,
        policy=policy,
        run_id="agent3-resume",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=run_directory,
        checkpoint=interrupted,
    )

    assert resumed.executable_blueprint is not None
    assert len(resumed.checkpoint.rounds) == 2
    assert resumed.checkpoint.rounds[0].status == "interrupted"
    assert resumed.checkpoint.rounds[1].round_number == 2
    assert resumed.checkpoint.rounds[1].round_id.endswith("round-02")
    assert agent.calls == 1


def test_workflow_feature_off_preserves_legacy_agent3_path(tmp_path: Path) -> None:
    provider = MockProvider()
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="legacy-agent3",
            manual_process_selection=False,
            enable_evidence=False,
        )
    )

    assert state.status == "completed"
    assert state.agent_3_evidence_checkpoint is None
    assert state.evidence_resolution_report is None
    assert any(trace.step_name == "agent_3_blueprint" for trace in state.agent_traces)
    assert len(provider.requests) == 0


def test_provider_free_workflow_persists_direct_agent3_plan(tmp_path: Path) -> None:
    provider = MockProvider()
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="adaptive-agent3",
            manual_process_selection=False,
            enable_evidence=True,
            enable_enhanced_profiling=True,
            enable_adaptive_evidence=True,
        )
    )

    assert state.status == "completed"
    assert state.agent_3_evidence_checkpoint is not None
    assert (
        state.agent_3_evidence_checkpoint["stop_reason"]
        == "executable_blueprint_ready_partial"
    )
    assert state.extraction_blueprint is not None
    assert state.evidence_resolution_report is not None
    assert len(provider.requests) == 0
    assert (
        tmp_path / "runs" / state.run_id / "evidence_resolution_report.json"
    ).is_file()
    assert (
        tmp_path / "runs" / state.run_id / "evidence" / "agent_3" / "initial_plan.json"
    ).is_file()
    assert (
        tmp_path
        / "runs"
        / state.run_id
        / "evidence"
        / "agent_3"
        / "final_executable_blueprint.json"
    ).is_file()


def test_partial_plan_never_reaches_agent4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=MockProvider())

    def blocking_plan(schema, _catalog, selection, *, input_artifact_signature):
        table = selection.selected_candidate.relevant_tables[0]
        column = schema.get_table(table).columns[0].name
        return BlueprintPlanningEnvelope(
            plan_id="workflow-blocking-plan",
            input_artifact_signature=input_artifact_signature,
            partial_blueprint_proposal=PartialBlueprintProposal(
                target_process=selection.selected_process_name,
                extraction_scope="A deliberately incomplete planning artifact.",
            ),
            evidence_needs=[
                EvidenceNeed(
                    need_id="workflow-blocking-need",
                    stage=EvidenceStage.AGENT_3,
                    requesting_component="event:unknown",
                    question_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
                    question="Which bounded values can support the mapping?",
                    rationale="The executable mapping is not yet justified.",
                    decision_to_support="Whether a mapping can be finalized.",
                    tables=[table],
                    columns={table: [column]},
                    expected_result_shape=EvidenceResultShape.ROWS,
                    priority=EvidencePriority.BLOCKING,
                    blocking=True,
                )
            ],
            unresolved_decisions=["Executable mapping remains unresolved."],
            rationale="Explicitly abstain until the blocking need is resolved.",
        )

    monkeypatch.setattr(
        runner.blueprint_agent,
        "plan_with_evidence",
        blocking_plan,
    )
    monkeypatch.setattr(
        runner,
        "_configure_blueprint_agent",
        lambda _config: None,
    )

    def forbidden_agent4(*_args, **_kwargs):
        raise AssertionError("Agent 4 received a partial planning envelope")

    monkeypatch.setattr(runner.sql_generation_agent, "run", forbidden_agent4)
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="partial-never-agent4",
            manual_process_selection=False,
            enable_evidence=True,
            enable_enhanced_profiling=True,
            enable_adaptive_evidence=True,
        )
    )

    assert state.status == "waiting_for_review"
    assert state.progress.workflow_status == "waiting_for_review"
    assert state.current_step == "agent_3_evidence"
    assert state.extraction_blueprint is None
    assert "Planning paused before SQL execution" in (state.failure_reason or "")


def test_core_agent3_contract_failure_is_terminal_with_exact_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=MockProvider())
    original_plan = runner.blueprint_agent.plan_with_evidence

    def wrong_signature_plan(
        schema,
        catalog,
        selection,
        *,
        input_artifact_signature,
    ):
        plan = original_plan(
            schema,
            catalog,
            selection,
            input_artifact_signature=input_artifact_signature,
        )
        table = selection.selected_candidate.relevant_tables[0]
        column = schema.get_table(table).columns[0].name
        return plan.model_copy(
            update={
                "input_artifact_signature": stable_signature(
                    {"wrong": input_artifact_signature}
                ),
                "evidence_needs": [
                    EvidenceNeed(
                        need_id="nonblocking-contract-diagnostic",
                        stage=EvidenceStage.AGENT_3,
                        requesting_component="scope",
                        question_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
                        question="Can optional evidence enrich this scope?",
                        rationale="Exercise terminal core-contract diagnostics.",
                        decision_to_support="Whether optional enrichment is useful.",
                        tables=[table],
                        columns={table: [column]},
                        expected_result_shape=EvidenceResultShape.ROWS,
                        blocking=False,
                    )
                ],
            }
        )

    monkeypatch.setattr(
        runner.blueprint_agent,
        "plan_with_evidence",
        wrong_signature_plan,
    )
    monkeypatch.setattr(runner, "_configure_blueprint_agent", lambda _config: None)

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="agent3-core-contract-diagnostic",
            manual_process_selection=False,
            enable_evidence=True,
            enable_enhanced_profiling=True,
            enable_adaptive_evidence=True,
        )
    )

    assert state.status == "failed"
    assert state.current_step == "agent_3_evidence"
    assert state.failure_reason == (
        "Blueprint plan does not target the current artifact."
    )
    assert state.failure_details is not None
    assert state.failure_details["type"] == "input_artifact_signature_mismatch"
    assert state.failure_details["category"] == "evidence_contract_error"
    assert state.failure_details["retryable"] is False


def test_invalid_probe_is_corrected_within_existing_round_budget(
    agent3_evidence_fixture, tmp_path
):
    selection = agent3_evidence_fixture[-1]
    # A different invalid single-column probe: no dataset-specific timestamp fix.
    invalid = _need(EvidenceQuestionType.JSON_PROFILE).model_copy(
        update={"columns": {"orders": ["status", "occurred_at"]}}
    )
    plan = _initial_plan(selection).model_copy(update={"evidence_needs": [invalid]})

    def revision(current, bundle, signature, round_number):
        if round_number == 1:
            assert not bundle.items  # No invented evidence for a rejected query.
            assert bundle.probe_failures[0].code == "invalid_probe_request"
            assert "exactly one column" in bundle.probe_failures[0].message
            return current.model_copy(
                update={
                    "plan_id": "corrected-request",
                    "input_artifact_signature": signature,
                    "evidence_needs": [_need()],
                    "preserved_component_keys": list(
                        _component_payloads(current.partial_blueprint_proposal)
                    ),
                }
            )
        assert not bundle.probe_failures
        return _final_revision(current, bundle, signature, round_number)

    agent = _ScriptedBlueprintAgent(revision)
    result = _run(agent3_evidence_fixture, tmp_path, agent, plan=plan)
    assert agent.calls == 2
    assert result.executable_blueprint is not None
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert result.checkpoint.invocations[0].status is EvidenceInvocationStatus.FAILED


def test_repeated_invalid_probe_does_not_trigger_unbounded_revisions(
    agent3_evidence_fixture, tmp_path
):
    selection = agent3_evidence_fixture[-1]
    need = _need(EvidenceQuestionType.JSON_PROFILE).model_copy(
        update={"columns": {"orders": ["status", "occurred_at"]}}
    )
    plan = _initial_plan(selection).model_copy(update={"evidence_needs": [need]})

    def repeat(current, bundle, signature, round_number):
        assert bundle.probe_failures
        return current.model_copy(
            update={
                "input_artifact_signature": signature,
                "preserved_component_keys": list(
                    _component_payloads(current.partial_blueprint_proposal)
                ),
            }
        )

    agent = _ScriptedBlueprintAgent(repeat)
    result = _run(agent3_evidence_fixture, tmp_path, agent, plan=plan)
    assert agent.calls == 1
    assert result.executable_blueprint is None
    assert result.checkpoint.budget_ledger.consumed.queries == 0


def test_compiler_failure_has_actionable_workflow_diagnostic():
    from app.evidence.probes import EvidenceProbeCompilerError
    from app.workflow.runner import _workflow_failure_details, _workflow_failure_reason

    error = EvidenceProbeCompilerError("Probe requires exactly one column.")
    assert "exactly one column" in _workflow_failure_reason(error, "agent_3_evidence")
    details = _workflow_failure_details(error, "agent_3_evidence")
    assert details["category"] == "evidence_contract_error"
    assert details["type"] == "invalid_probe_request"


def _validate_revision(fixture, current, revised, *, outcomes=None, catalog=None):
    _, _, schema, original_catalog, selection = fixture
    Agent3EvidenceCoordinator._validate_plan(
        revised,
        expected_input_signature=artifact_signature(current),
        previous=current,
        schema=schema,
        catalog=catalog or original_catalog,
        process_selection=selection,
        outcomes=outcomes or [],
    )


def _schema_revision(fixture):
    current = _initial_plan(fixture[-1])
    revised = _final_revision(
        current, SimpleNamespace(items=[]), artifact_signature(current), 1
    ).model_copy(update={"evidence_ids": ["column:orders.occurred_at"]})
    return current, revised


def test_schema_only_revision_cites_real_facts_without_fabricated_statistics(
    agent3_evidence_fixture,
):
    current, revised = _schema_revision(agent3_evidence_fixture)
    before = revised.to_json()
    _validate_revision(agent3_evidence_fixture, current, revised)
    assert revised.summary_ids == []
    assert revised.to_json() == before


@pytest.mark.parametrize(
    "evidence_ids,summary_ids,code",
    [
        ([], [], "revision_evidence_links_missing"),
        (["column:orders.fake"], [], "unavailable_evidence_ids"),
        (["table:uninspected"], [], "unavailable_evidence_ids"),
        (["column:orders.status"], ["summary-fake"], "unavailable_summary_ids"),
    ],
)
def test_schema_revision_still_rejects_missing_or_unavailable_links(
    agent3_evidence_fixture, evidence_ids, summary_ids, code
):
    current, revised = _schema_revision(agent3_evidence_fixture)
    revised = revised.model_copy(
        update={"evidence_ids": evidence_ids, "summary_ids": summary_ids}
    )
    with pytest.raises(Agent3PlanValidationError) as raised:
        _validate_revision(agent3_evidence_fixture, current, revised)
    assert raised.value.code == code


@pytest.fixture
def acquired_revision_outcomes(agent3_evidence_fixture, tmp_path):
    manager, source, schema, catalog, _ = agent3_evidence_fixture
    policy = _policy()
    budget = EvidenceBudgetTracker(policy)
    service = _coordinator(manager, source, tmp_path).probe_service
    result = []
    for probe in (
        EvidenceQuestionType.TIMESTAMP_PROFILE,
        EvidenceQuestionType.TOP_VALUES,
    ):
        request = (
            EvidenceProfiler()
            .plan_tier2(
                need=_need(probe),
                run_id="acquired-revision",
                dataset_id="blueprint_fixture",
                dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
                policy=policy,
                catalog=catalog,
            )
            .requests[0]
        )
        result.append(
            service.execute(
                request,
                schema=schema,
                policy=policy,
                budget=budget,
                run_directory=tmp_path / "acquired-run",
            )
        )
    return result


def test_acquired_revision_accepts_exact_service_verified_pair(
    agent3_evidence_fixture, acquired_revision_outcomes
):
    current, revised = _schema_revision(agent3_evidence_fixture)
    outcome = acquired_revision_outcomes[0]
    revised = revised.model_copy(
        update={
            "evidence_ids": [outcome.summary.evidence_id],
            "summary_ids": [outcome.summary.summary_id],
        }
    )
    _validate_revision(
        agent3_evidence_fixture,
        current,
        revised,
        outcomes=acquired_revision_outcomes,
    )


@pytest.mark.parametrize("summary_case", ["missing", "unrelated_probe", "catalog"])
def test_acquired_revision_requires_its_pair_not_merely_any_available_summary(
    agent3_evidence_fixture, acquired_revision_outcomes, summary_case
):
    current, revised = _schema_revision(agent3_evidence_fixture)
    catalog = agent3_evidence_fixture[3].model_copy(
        update={
            "cardinalities": [
                CardinalityEvidence(
                    evidence_id="cardinality:orders:self",
                    source_table="orders",
                    source_columns=["order_id"],
                    target_table="orders",
                    target_columns=["order_id"],
                    relationship="one_to_one",
                    source_columns_unique=True,
                    reverse_expansion_possible=False,
                    rationale="Static catalogue statistic.",
                )
            ]
        }
    )
    summaries = {
        "missing": [],
        "unrelated_probe": [acquired_revision_outcomes[1].summary.summary_id],
        "catalog": list(catalog.available_summary_ids),
    }[summary_case]
    revised = revised.model_copy(
        update={
            "evidence_ids": [acquired_revision_outcomes[0].summary.evidence_id],
            "summary_ids": summaries,
        }
    )
    with pytest.raises(Agent3PlanValidationError) as raised:
        _validate_revision(
            agent3_evidence_fixture,
            current,
            revised,
            outcomes=acquired_revision_outcomes,
            catalog=catalog,
        )
    assert raised.value.code == "revision_evidence_summary_pair_missing"


def test_intrinsic_changed_component_cannot_hide_acquired_citation_behind_static_ids(
    agent3_evidence_fixture,
    acquired_revision_outcomes,
):
    current, revised = _schema_revision(agent3_evidence_fixture)
    mapping = AttributeMapping(
        attribute_name="status",
        target_scope="event",
        target_type="Order Occurred",
        source_expression="orders.status",
        semantic_role="state",
        temporal_behavior="event_specific",
        scope_rationale="Observed source field.",
        evidence_references=[acquired_revision_outcomes[1].summary.evidence_id],
    )
    revised.partial_blueprint_proposal.attribute_mappings = [mapping]
    revised.executable_blueprint.attribute_mappings = [mapping]
    revised.revised_component_keys.append("attribute:event:Order Occurred:status")
    with pytest.raises(Agent3PlanValidationError) as raised:
        _validate_revision(
            agent3_evidence_fixture,
            current,
            revised,
            outcomes=acquired_revision_outcomes,
        )
    assert raised.value.code == "revision_evidence_summary_pair_missing"


@pytest.mark.parametrize("include_earlier_summary", [False, True])
def test_replacement_retained_nested_citation_needs_its_earlier_summary(
    agent3_evidence_fixture,
    acquired_revision_outcomes,
    include_earlier_summary,
):
    current, _ = _schema_revision(agent3_evidence_fixture)
    earlier, fresh = acquired_revision_outcomes
    mapping = AttributeMapping(
        attribute_name="status",
        target_scope="event",
        target_type="Order Occurred",
        source_expression="orders.status",
        semantic_role="state",
        temporal_behavior="event_specific",
        scope_rationale="Observed source field.",
        evidence_references=[earlier.summary.evidence_id],
    )
    current.partial_blueprint_proposal.attribute_mappings = [mapping]
    revised = _final_revision(
        current, SimpleNamespace(items=[]), artifact_signature(current), 1
    )
    replacement = mapping.model_copy(
        update={
            "scope_rationale": "Updated interpretation; retain the earlier proof.",
            "evidence_references": [
                earlier.summary.evidence_id,
                fresh.summary.evidence_id,
            ],
        }
    )
    key = "attribute:event:Order Occurred:status"
    revised.partial_blueprint_proposal.attribute_mappings = [replacement]
    revised.executable_blueprint.attribute_mappings = [replacement]
    revised.revised_component_keys.append(key)
    revised.preserved_component_keys = sorted(
        _component_payloads(current.partial_blueprint_proposal).keys()
        - set(revised.revised_component_keys)
    )
    revised.evidence_ids = [fresh.summary.evidence_id]
    revised.summary_ids = [fresh.summary.summary_id]
    if include_earlier_summary:
        revised.summary_ids.append(earlier.summary.summary_id)
        _validate_revision(
            agent3_evidence_fixture,
            current,
            revised,
            outcomes=acquired_revision_outcomes,
        )
    else:
        with pytest.raises(Agent3PlanValidationError) as raised:
            _validate_revision(
                agent3_evidence_fixture,
                current,
                revised,
                outcomes=acquired_revision_outcomes,
            )
        assert raised.value.code == "revision_evidence_summary_pair_missing"
