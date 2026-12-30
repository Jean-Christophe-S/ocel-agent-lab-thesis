"""Source-backed association unions without repeated event representations."""

import hashlib
import sqlite3

import pytest

from app.agents.occurrence_associations import occurrence_association_recipes
from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    CoverageDecision,
    ExtractionBlueprint,
    JoinPath,
    JoinStep,
    ProcessCandidate,
    ProcessSelection,
)
from app.domain.source_identity import source_key_expression
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import EvidencePolicy
from app.evidence.profiling import EvidenceProfiler
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.validation.coverage_evidence import coverage_evidence_needs
from app.validation.semantic_coverage import coverage_issues, source_coverage


@pytest.fixture(params=[False, True], ids=["readable", "opaque"])
def observations(tmp_path, request):
    names = ["observations", "attachments", "sessions", "resources"]
    columns = ["session_ref", "channel", "collected", "sequence", "reading", "flag"]
    related = ["owner_ref", "signal_name", "raw_clock", "counter", "numeric_value"]
    if request.param:
        names = [f"t{i}" for i in range(4)]
        columns = [f"c{i}" for i in range(6)]
        related = [f"d{i}" for i in range(5)]
    a, b, c, d = names
    root = tmp_path / "datasets"
    dataset = root / "unfamiliar"
    dataset.mkdir(parents=True)
    source = dataset / "source.sqlite"
    (dataset / "dataset.yaml").write_text(
        "id: unfamiliar\nname: Observations\ndescription: test\n"
        "database: source.sqlite\nsource_type: sqlite\n"
    )
    # Column order is aligned here only for fixture generation. The advisor
    # receives renamed columns and independently inspects FKs/sample tuples.
    types = ["TEXT", "TEXT", "INTEGER", "INTEGER", "REAL", "INTEGER"]
    declarations = ", ".join(
        f"{n} {t} NOT NULL" for n, t in zip(columns, types, strict=True)
    )
    related_decl = ", ".join(
        f"{n} {t} NOT NULL" for n, t in zip(related, types[:5], strict=True)
    )
    rows = [
        ("S1", "temperature", 1790107000000, 0, 21.3, 0),
        ("S1", "pressure", 1790107001000, 1, 0.98, 0),
        ("S2", "humidity", 1790107002000, 2, 0.61, 0),
    ]
    with sqlite3.connect(source) as db:
        db.execute(f"CREATE TABLE {c}(id TEXT PRIMARY KEY)")
        db.execute(f"CREATE TABLE {d}(id TEXT PRIMARY KEY)")
        db.execute(
            f"CREATE TABLE {a}({declarations}, PRIMARY KEY({','.join(columns)}), "
            f"FOREIGN KEY({columns[0]}) REFERENCES {c}(id))"
        )
        db.execute(
            f"CREATE TABLE {b}({related_decl}, resource_ref TEXT NOT NULL, "
            f"PRIMARY KEY(resource_ref,{','.join(related)}), "
            f"FOREIGN KEY({related[0]}) REFERENCES {c}(id), "
            f"FOREIGN KEY(resource_ref) REFERENCES {d}(id))"
        )
        db.executemany(f"INSERT INTO {c} VALUES (?)", [("S1",), ("S2",)])
        db.executemany(f"INSERT INTO {d} VALUES (?)", [("R1",), ("R2",), ("R3",)])
        db.executemany(f"INSERT INTO {a} VALUES (?,?,?,?,?,?)", rows)
        secondary = [rows[0][:5] + ("R1",), rows[0][:5] + ("R2",)]
        secondary += [rows[1][:5] + ("R2",), rows[2][:5] + ("R3",)]
        db.executemany(f"INSERT INTO {b} VALUES (?,?,?,?,?,?)", secondary)
    manager = DatasetManager(root)
    schema = manager.inspect_schema_discovery("unfamiliar")
    candidate = ProcessCandidate(
        name="Measurements",
        description="Inspect observations and attachments.",
        relevant_tables=names,
        main_object_types=["Session", "Resource"],
        possible_event_types=["Reading", "Different secondary activity name"],
        confidence=0.5,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate=candidate,
        selection_mode="human",
        justification="Bounded selected sources.",
    )
    key = source_key_expression(a, columns)
    blueprint = ExtractionBlueprint(
        target_process=candidate.name,
        extraction_scope="observations",
        object_mappings=[
            {
                "object_type": "Session",
                "source_table": c,
                "object_id_expression": f"{c}.id",
            },
            {
                "object_type": "Resource",
                "source_table": d,
                "object_id_expression": f"{d}.id",
            },
        ],
        event_mappings=[
            {
                "event_type": "Reading",
                "activity_label": "Reading",
                "source_table": a,
                "event_id_expression": "'reading:' || (" + key + ")",
                "event_source_key_expression": key,
                "timestamp_expression": f"{a}.{columns[2]}",
                "time_contract": {
                    "encoding": "epoch_milliseconds",
                    "timezone": "UTC",
                    "justification": "The fixture producer declares milliseconds.",
                },
            }
        ],
        event_to_object_mappings=[
            {
                "event_type": "Reading",
                "object_type": "Session",
                "object_id_expression": f"{a}.{columns[0]}",
                "qualifier": "context",
            }
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    return manager, schema, source, selection, blueprint, names, columns, related


def _recipe(fixture):
    _, schema, _, selection, blueprint, names, _, _ = fixture
    return next(
        r
        for r in occurrence_association_recipes(schema, selection, blueprint)
        if r["association_source_table"] == names[1]
    )


def test_recipe_uses_full_observed_tuple_and_retains_missing_key_uncertainty(
    observations,
):
    recipe = _recipe(observations)
    assert len(recipe["column_pairs"]) == 5
    assert recipe["unmatched_primary_key_columns"] == [observations[-2][-1]]
    assert recipe["sample_alignment_only"]
    assert not recipe["occurrence_identity_established"]
    assert not recipe["complete_source_coverage"]
    assert {p["question_type"] for p in recipe["verification_probes"]} == {
        "candidate_key",
        "source_overlap",
        "join_cardinality",
    }
    assert (
        recipe["additional_association_edges"][0]["target_table"] == observations[5][3]
    )


def test_verified_raw_tuple_join_keeps_association_union_without_extra_events(
    observations,
):
    manager, schema, source, selection, bp, names, _, _ = observations
    recipe = _recipe(observations)
    before = source.read_bytes()
    # The supported manual recipe is accepted only after real deterministic
    # probes; this test never pretends sample equality proves the join globally.
    policy = EvidencePolicy(enabled=True)
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent.parent]),
        store=EvidenceStore(source.parent / "cache"),
    )
    budget = EvidenceBudgetTracker(policy)
    results = []
    from app.evidence.models import EvidenceNeed

    for i, recipe_probe in enumerate(recipe["verification_probes"]):
        need = EvidenceNeed(
            **recipe_probe,
            need_id=f"verify-{i}",
            stage="agent_3",
            requesting_component="occurrence_identity",
            question="Verify exact tuple.",
            rationale="Observed comparison only.",
            decision_to_support="Attach exact keys.",
        )
        req = (
            EvidenceProfiler()
            .plan_tier2(
                need=need,
                run_id="native",
                dataset_id="unfamiliar",
                dataset_hash="sha256:" + hashlib.sha256(before).hexdigest(),
                policy=policy,
            )
            .requests[0]
        )
        results.append(
            service.execute(
                req,
                schema=schema,
                policy=policy,
                budget=budget,
                run_directory=source.parent / "native",
            )
        )
    key_metrics = results[0].summary.metrics
    assert key_metrics["total_rows"] == 3
    assert key_metrics["duplicate_groups_total"] == 0
    assert key_metrics["non_empty_unique_non_null_key"] is True
    assert results[1].summary.metrics["matched_source_rows"] == 4
    assert results[2].summary.metrics["maximum_target_rows_per_key"] == 1
    bp.join_paths.append(
        JoinPath(
            name="canonical_associations",
            base_table=names[0],
            joins=[
                JoinStep(
                    table=names[1],
                    condition=recipe["candidate_join_condition"],
                    join_type="inner",
                )
            ],
        )
    )
    from app.domain.models import EventObjectMapping

    bp.event_to_object_mappings.append(
        EventObjectMapping(
            event_type="Reading",
            object_type="Resource",
            object_id_expression=f"{names[1]}.resource_ref",
            qualifier="reference",
            join_path="canonical_associations",
        )
    )
    from app.validation.sql_execution import SQLExecutionTool

    outputs = SQLExecutionTool(manager).execute_generated_sql(
        "unfamiliar", SQLGenerationAgent().run(schema, bp)
    )
    assert all(o.success for o in outputs)
    events = next(
        o.materialized_rows for o in outputs if o.intermediate_table_name == "events"
    )
    links = next(
        o.materialized_rows
        for o in outputs
        if o.intermediate_table_name == "event_object_relations"
    )
    assert len(events) == 3
    assert len([r for r in links if r["object_type"] == "Resource"]) == 4
    report = source_coverage(schema, bp, selection)
    target = next(
        i
        for i in report["items"]
        if i["item_id"].endswith("resource_ref->" + names[3] + ".id")
    )
    # Linking through the exact association source explicitly uses the FK value.
    assert target["status"] == "mapped"
    assert source.read_bytes() == before


def test_relation_obligations_are_queued_even_without_a_secondary_clock(observations):
    manager, schema, _, selection, bp, names, _, _ = observations
    report = source_coverage(schema, bp, selection)
    issue = next(
        i for i in coverage_issues(report) if i.code == "semantic_relation_unaccounted"
    )
    needs = coverage_evidence_needs(issue, schema, stage="agent_3")
    known_fk_needs = [n for n in needs if n.tables == [names[1], names[3]]]
    assert known_fk_needs
    assert all(n.question_type == "relation_coverage" for n in known_fk_needs)
    assert all(
        n.columns == {names[1]: ["resource_ref"], names[3]: ["id"]}
        for n in known_fk_needs
    )
    # Independent bridge hypotheses also receive value-diverse inspection;
    # they must not change the exact known FK's typed coverage proof.
    for need in needs:
        req = (
            EvidenceProfiler()
            .plan_tier2(
                need=need,
                run_id="scope",
                dataset_id="unfamiliar",
                dataset_hash=manager.source_provenance("unfamiliar").sha256,
                policy=EvidencePolicy(enabled=True),
            )
            .requests[0]
        )
        from app.evidence.probes import DeterministicProbeCompiler

        DeterministicProbeCompiler().compile(req, schema, EvidencePolicy(enabled=True))
    original = issue.observed["items"][0]
    bp.coverage_decisions.append(
        CoverageDecision(
            item_id=original["item_id"],
            disposition="excluded",
            basis="no_event_clock",
            rationale="The secondary time unit is unknown.",
            evidence_references=[f"column:{names[1]}.{observations[-1][2]}"],
        )
    )
    after = source_coverage(schema, bp, selection)
    item = next(i for i in after["items"] if i["item_id"] == original["item_id"])
    assert item["status"] == "unresolved" and item["needs_association_decision"]
    forged = issue.model_copy(deep=True)
    forged.observed["items"][0]["target_columns"] = ["nonexistent"]
    assert len(coverage_evidence_needs(forged, schema)) == len(needs) - 1


def test_labels_and_clocks_without_matching_measurement_values_do_not_suggest_identity(
    observations,
):
    _, schema, _, selection, bp, names, _, related = observations
    table = schema.get_table(names[1])
    for row in table.sample_rows:
        row[related[4]] = 999.0
    assert occurrence_association_recipes(schema, selection, bp) == []


def test_out_of_scope_and_unknown_relations_cannot_create_association_recipes(
    observations,
):
    _, schema, _, selection, bp, names, _, _ = observations
    selection.selected_candidate.relevant_tables.remove(names[3])
    assert occurrence_association_recipes(schema, selection, bp) == []


def test_unmatched_varying_key_dimension_prevents_an_incomplete_identity_recipe(
    observations,
):
    _, schema, _, selection, bp, names, columns, _ = observations
    anchor = schema.get_table(names[0])
    conflicting = dict(anchor.sample_rows[0])
    conflicting[columns[-1]] = 1
    anchor.sample_rows.append(conflicting)
    # The same reduced tuple now refers to two distinct primary identities.
    assert occurrence_association_recipes(schema, selection, bp) == []


def test_deferred_clock_reason_stays_in_cached_controller_work(observations):
    from types import SimpleNamespace

    from app.agents.blueprint import _coverage_decision_work
    from app.agents.blueprint_delta import BlueprintDraft
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.agent3_loop import Agent3EvidenceCoordinator, _new_checkpoint
    from app.validation.schema_evidence import build_schema_evidence_catalog

    manager, schema, source, selection, bp, _, _, _ = observations
    issue = next(
        i
        for i in coverage_issues(source_coverage(schema, bp, selection))
        if i.code == "semantic_relation_unaccounted"
    )
    item = issue.observed["items"][0]
    bp.coverage_decisions.append(
        CoverageDecision(
            item_id=item["item_id"],
            disposition="excluded",
            basis="no_event_clock",
            rationale="Unknown secondary clock units.",
            evidence_references=[
                f"column:{item['source_table']}.{item['source_columns'][0]}"
            ],
        )
    )
    plan = BlueprintDraft(
        partial_blueprint_proposal=bp.model_dump(mode="python"),
        finalize=True,
        rationale="Supported canonical event; omitted secondary clock.",
    ).to_envelope(artifact_signature(selection))
    policy = EvidencePolicy(enabled=True, adaptive_evidence_enabled=True)
    checkpoint = _new_checkpoint(
        policy, plan, run_id="cached", initial_budget_ledger=None
    )
    catalog = build_schema_evidence_catalog(schema)
    profiler = EvidenceProfiler()
    from app.evidence.signatures import evidence_request_signature

    # Mark typed work as attempted. A clock rationale does not remove the
    # remaining relationship interpretation from the controller's cached work.
    for gap in coverage_issues(source_coverage(schema, bp, selection)):
        for need in coverage_evidence_needs(gap, schema, stage="agent_3"):
            req = profiler.plan_tier2(
                need=need,
                run_id="cached",
                dataset_id="unfamiliar",
                dataset_hash=manager.source_provenance("unfamiliar").sha256,
                policy=policy,
                catalog=catalog,
            ).requests[0]
            checkpoint.seen_request_signatures.append(evidence_request_signature(req))
    coordinator = Agent3EvidenceCoordinator(
        profiler=profiler,
        probe_service=EvidenceProbeService(
            datasets=manager,
            sandbox=EvidenceSQLSandbox([source.parent]),
            store=EvidenceStore(source.parent / "controller-cache"),
        ),
    )

    def next_batch():
        return coordinator._coverage_plan(
            plan,
            schema,
            catalog,
            selection,
            checkpoint,
            policy,
            SimpleNamespace(execution_mode="llm"),
            "cached",
            "unfamiliar",
            manager.source_provenance("unfamiliar").sha256,
        )

    followup = next_batch()
    # Another independently observed source can precede this FK in a bounded
    # batch. Even a no-change interpretation must rotate to its exact item.
    for _ in range(len(schema.tables)):
        if any(item["item_id"] in n.decision_item_ids for n in followup.evidence_needs):
            break
        assert all(
            n.requesting_component == "source_o2o_decision"
            for n in followup.evidence_needs
        )
        checkpoint.rounds.append(
            SimpleNamespace(
                need_ids=[n.need_id for n in followup.evidence_needs],
                decision_item_ids=[
                    value
                    for n in followup.evidence_needs
                    for value in n.decision_item_ids
                ],
                request_ids=[],
            )
        )
        followup = next_batch()
    assert any(
        n.requesting_component in {"source_coverage_decision", "source_o2o_decision"}
        and item["item_id"] in n.decision_item_ids
        for n in followup.evidence_needs
    )
    assert checkpoint.budget_ledger.consumed.queries == 0
    assert checkpoint.budget_ledger.consumed.provider_calls == 0
    work = _coverage_decision_work(schema, plan.partial_blueprint_proposal, selection)
    assert item["item_id"] in work["active_item_ids"]
