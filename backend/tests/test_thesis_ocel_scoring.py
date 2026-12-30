"""Offline controls for semantic facts, duplicates, ties and frozen inputs."""

import json
import sqlite3
from collections import Counter

import pytest
from experiments.evaluation.ocel_scoring import (
    ScoringInputError,
    assess_export,
    counter_score,
    load_profile,
    score_exports,
    score_repair_pair,
    sha256,
)

TIME = "2024-01-01T00:00:00Z"
RULES = {
    "global_object_namespace": "T-",
    "o2o_inverse_labels": {"billed by": "bills"},
}


def export(path, *, objects=None, events=None, e2o=None, o2o=None):
    objects = objects if objects is not None else [("T-1", "Order", None, 2)]
    events = events if events is not None else [("e1", "Created", "rows", "1", TIME)]
    with sqlite3.connect(path) as c:
        c.executescript("""
            CREATE TABLE object(ocel_id TEXT PRIMARY KEY, ocel_type TEXT);
            CREATE TABLE event(ocel_id TEXT PRIMARY KEY, ocel_type TEXT);
            CREATE TABLE object_map_type(ocel_type TEXT, ocel_type_map TEXT);
            CREATE TABLE event_map_type(ocel_type TEXT, ocel_type_map TEXT);
            CREATE TABLE event_object(ocel_event_id TEXT,
              ocel_object_id TEXT, ocel_qualifier TEXT);
            CREATE TABLE object_object(ocel_source_id TEXT,
              ocel_target_id TEXT, ocel_qualifier TEXT);
        """)
        for index, name in enumerate(sorted({x[1] for x in objects})):
            table = f"obj{index}"
            c.execute("INSERT INTO object_map_type VALUES (?, ?)", (name, table))
            c.execute(
                f"CREATE TABLE object_{table}(ocel_id TEXT, source_pk TEXT, "
                "quantity, ocel_time TEXT, ocel_changed_field TEXT)"
            )
            for rid, typ, source, value in objects:
                if typ != name:
                    continue
                c.execute("INSERT INTO object VALUES (?, ?)", (rid, typ))
                c.execute(
                    f"INSERT INTO object_{table} VALUES (?, ?, ?, ?, NULL)",
                    (rid, source, value, "1970-01-01 00:00:00"),
                )
        for index, name in enumerate(sorted({x[1] for x in events})):
            table = f"evt{index}"
            c.execute("INSERT INTO event_map_type VALUES (?, ?)", (name, table))
            c.execute(
                f"CREATE TABLE event_{table}(ocel_id TEXT, source_table TEXT, "
                "source_record_id TEXT, ocel_time TEXT)"
            )
            for rid, typ, source, key, time in events:
                if typ != name:
                    continue
                c.execute("INSERT INTO event VALUES (?, ?)", (rid, typ))
                c.execute(
                    f"INSERT INTO event_{table} VALUES (?, ?, ?, ?)",
                    (rid, source, key, time),
                )
        c.executemany("INSERT INTO event_object VALUES (?, ?, ?)", e2o or [])
        c.executemany("INSERT INTO object_object VALUES (?, ?, ?)", o2o or [])
    return path


def compare(tmp_path, predicted=None, expected=None):
    return score_exports(
        export(tmp_path / "p.sqlite", **(predicted or {})),
        export(tmp_path / "r.sqlite", **(expected or {})),
        RULES,
    )


def test_self_comparison_and_empty_categories_are_not_perfect_fake_scores(tmp_path):
    result = compare(tmp_path)
    assert result["primary"]["objects"]["f1"] == 1
    assert result["primary"]["events"]["f1"] == 1
    assert result["qualified"]["qualified_o2o"]["f1"] is None
    assert result["qualified"]["qualified_o2o"]["applicable"] is False
    assert result["supplementary"]["object_attributes"]["f1"] == 1


def test_source_identity_aligns_arbitrary_names_and_export_ids_but_audits_them(
    tmp_path,
):
    result = compare(
        tmp_path,
        {
            "objects": [("renamed-id", "BusinessEntity", "T-1", 2)],
            "events": [("different-id", "Observed", "rows", "1", TIME)],
            "e2o": [("different-id", "renamed-id", "primary")],
        },
        {"e2o": [("e1", "T-1", "primary")]},
    )
    assert all(result["primary"][x]["f1"] == 1 for x in ("objects", "events"))
    assert result["qualified"]["qualified_e2o"]["f1"] == 1
    assert result["alignment"]["objects"]["mapping"] == {"business entity": "order"}
    assert "not name readability" in result["interpretation"]


def test_qualifiers_are_not_guessed_from_matching_endpoints(tmp_path):
    result = compare(
        tmp_path,
        {"e2o": [("e1", "T-1", "reference")]},
        {"e2o": [("e1", "T-1", "primary")]},
    )
    assert result["qualified"]["qualified_e2o"]["f1"] == 0
    assert result["supplementary"]["unqualified_e2o"]["f1"] == 1


def test_unordered_o2o_pair_recovery_does_not_claim_business_semantics(tmp_path):
    objects = [("T-1", "Invoice", None, 1), ("T-2", "Order", None, 1)]
    result = compare(
        tmp_path,
        {"objects": objects, "o2o": [("T-2", "T-1", "observed_co_reference")]},
        {"objects": objects, "o2o": [("T-1", "T-2", "bills")]},
    )
    assert result["primary"]["o2o_endpoint_pairs"]["f1"] == 1
    assert result["qualified"]["qualified_o2o"]["f1"] == 0
    assert result["supplementary"]["unqualified_o2o"]["f1"] == 0


def _equivalences(**categories):
    return {
        "registry_id": "test",
        "registry_version": "1",
        "protocol_version": "2",
        "frozen_before_formal_evaluation": True,
        "development_status": "test fixture only",
        **categories,
    }


def test_explicit_reviewed_synonym_matches_but_strict_result_is_preserved(tmp_path):
    p = export(tmp_path / "p.sqlite", e2o=[("e1", "T-1", "focal object")])
    r = export(tmp_path / "r.sqlite", e2o=[("e1", "T-1", "subject")])
    rules = {
        **RULES,
        "relation_equivalence_registry": _equivalences(
            e2o_roles=[
                {
                    "rule_id": "focal",
                    "concept_id": "subject",
                    "canonical_label": "subject",
                    "accepted_labels": ["focal object"],
                    "basis": "business_documentation",
                    "provenance": ["Source field definition: the focal specimen"],
                }
            ]
        ),
    }
    result = score_exports(p, r, rules)
    assert result["qualified"]["qualified_e2o"]["f1"] == 1
    assert result["strict_qualified"]["qualified_e2o"]["f1"] == 0
    assert result["equivalence_registry"]["digest"].startswith("sha256:")


def test_reviewed_business_inverse_is_endpoint_scoped(tmp_path):
    objects = [("T-1", "Container", None, 1), ("T-2", "Specimen", None, 1)]
    p = export(
        tmp_path / "p.sqlite", objects=objects, o2o=[("T-2", "T-1", "enclosed by")]
    )
    r = export(tmp_path / "r.sqlite", objects=objects, o2o=[("T-1", "T-2", "encloses")])
    rules = {
        **RULES,
        "relation_equivalence_registry": _equivalences(
            o2o_relations=[
                {
                    "rule_id": "enclosure",
                    "concept_id": "encloses",
                    "canonical_forward_label": "encloses",
                    "inverse_labels": ["enclosed by"],
                    "source_object_concepts": ["container"],
                    "target_object_concepts": ["specimen"],
                    "basis": "business_documentation",
                    "provenance": ["Source container-member specification"],
                }
            ]
        ),
    }
    result = score_exports(p, r, rules)
    assert result["qualified"]["qualified_o2o"]["f1"] == 1
    assert result["strict_qualified"]["qualified_o2o"]["f1"] == 0


def test_neutral_aliases_cannot_manufacture_qualified_credit():
    from experiments.evaluation.relation_review import checked_registry

    with pytest.raises(ValueError, match="generic reference"):
        checked_registry(
            _equivalences(
                e2o_roles=[
                    {
                        "rule_id": "bad",
                        "concept_id": "subject",
                        "canonical_label": "subject",
                        "accepted_labels": ["reference"],
                        "basis": "protocol_decision",
                        "provenance": ["Unsupported example"],
                    }
                ]
            )
        )
    with pytest.raises(ValueError, match="Neutral co-reference"):
        checked_registry(
            _equivalences(
                o2o_relations=[
                    {
                        "rule_id": "bad",
                        "concept_id": "bills",
                        "canonical_forward_label": "bills",
                        "forward_labels": ["observed_co_reference"],
                        "basis": "protocol_decision",
                        "provenance": ["Unsupported example"],
                    }
                ]
            )
        )


def test_review_groups_are_method_blind_and_adjudication_does_not_change_scores(
    tmp_path,
):
    from experiments.evaluation.relation_review import merge_pools, summarize_decisions

    result = compare(
        tmp_path,
        {"e2o": [("e1", "T-1", "reference")]},
        {"e2o": [("e1", "T-1", "subject")]},
    )
    rows = merge_pools([result, result])
    assert len(rows) == 1 and rows[0]["unmatched_count"] == 2
    assert rows[0]["decision"] == "pending"
    assert not ({"model", "run_id", "method"} & rows[0].keys())
    rows[0]["decision"] = "valid_alternative"
    with pytest.raises(ValueError, match="review requires"):
        summarize_decisions(rows)
    rows[0].update(
        reviewer="Author",
        source_evidence=["schema:rows.id"],
        rationale="Literal reference is source-supported but less specific",
    )
    assert summarize_decisions(rows)["changes_original_scores"] is False
    assert result["qualified"]["qualified_e2o"]["f1"] == 0


def test_registered_inverse_is_accepted_but_unknown_inverse_is_not(tmp_path):
    objects = [("T-1", "Invoice", None, 1), ("T-2", "Order", None, 1)]
    result = compare(
        tmp_path,
        {"objects": objects, "o2o": [("T-2", "T-1", "billed-by")]},
        {"objects": objects, "o2o": [("T-1", "T-2", "bills")]},
    )
    assert result["qualified"]["qualified_o2o"]["f1"] == 1
    assert result["supplementary"]["unqualified_o2o"]["f1"] == 0
    with sqlite3.connect(tmp_path / "p.sqlite") as c:
        c.execute("UPDATE object_object SET ocel_qualifier='related'")
    result = score_exports(tmp_path / "p.sqlite", tmp_path / "r.sqlite", RULES)
    assert result["qualified"]["qualified_o2o"]["f1"] == 0
    assert result["structural_identity_only"]["o2o"]["f1"] == 0


def test_duplicate_events_and_relations_are_penalized_without_overwriting(tmp_path):
    result = compare(
        tmp_path,
        {
            "events": [
                ("e1", "Created", "rows", "1", TIME),
                ("e2", "Created", "rows", "1", TIME),
            ],
            "e2o": [("e1", "T-1", "primary"), ("e2", "T-1", "primary")],
        },
        {"e2o": [("e1", "T-1", "primary")]},
    )
    assert result["primary"]["events"]["precision"] == 0.5
    assert result["qualified"]["qualified_e2o"]["precision"] == 0.5
    assert result["audit"]["prediction"]["events_duplicate_identity_excess"] == 1


def test_collapsed_or_split_types_cannot_get_perfect_scores(tmp_path):
    expected = {
        "events": [
            ("r1", "Started", "rows", "1", TIME),
            ("r2", "Ended", "rows", "2", "2024-01-02T00:00:00Z"),
        ]
    }
    predicted = {
        "events": [
            ("p1", "Generic", "rows", "1", TIME),
            ("p2", "Generic", "rows", "2", "2024-01-02T00:00:00Z"),
        ]
    }
    result = compare(tmp_path, predicted, expected)
    assert result["primary"]["events"]["f1"] < 1
    assert result["structural_identity_only"]["events"]["f1"] == 1
    assert result["alignment"]["events"]["globally_ambiguous"]


def test_changed_time_fails_event_match_even_if_id_is_identical(tmp_path):
    result = compare(
        tmp_path, {"events": [("e1", "Created", "rows", "1", "2024-01-02T00:00:00Z")]}
    )
    assert result["primary"]["events"]["f1"] == 0


def test_timezone_offsets_are_equivalent_without_rounding(tmp_path):
    result = compare(
        tmp_path,
        {"events": [("p1", "Created", "rows", "1", "2024-01-01 01:00:00+01:00")]},
    )
    assert result["primary"]["events"]["f1"] == 1


def test_no_source_provenance_is_not_replaced_by_coincidental_event_id(tmp_path):
    result = compare(tmp_path, {"events": [("e1", "Created", None, None, TIME)]})
    assert result["primary"]["events"]["tp"] == 0
    assert result["audit"]["prediction"]["events_unresolved_identity"] == 1


def test_numerical_and_string_values_differ_and_1970_is_not_a_change(tmp_path):
    result = compare(tmp_path, {"objects": [("T-1", "Order", None, "2")]})
    assert result["supplementary"]["object_attributes"]["f1"] == 0
    result2 = counter_score(Counter(), Counter({("attribute",): 1}))
    assert result2["f1"] == 0 and result2["precision"] == 0


def test_ocdfg_uses_time_groups_no_tie_edges_and_keeps_orphans(tmp_path):
    events = [
        ("a", "A", "rows", "1", TIME),
        ("b", "B", "rows", "2", TIME),
        ("c", "C", "rows", "3", "2024-01-02T00:00:00Z"),
        ("d", "D", "rows", "4", "2024-01-03T00:00:00Z"),
    ]
    data = {
        "objects": [("T-1", "Order", None, 1), ("T-2", "Orphan", None, 1)],
        "events": events,
        "e2o": [(x[0], "T-1", "primary") for x in events],
    }
    result = compare(tmp_path, data, data)
    assert result["ocdfg"]["edges"]["reference"] == 1  # C->D only
    assert result["ocdfg"]["edges"]["f1"] == 1
    assert result["audit"]["prediction"]["object_timestamp_tie_groups"] == 1
    assert result["audit"]["prediction"]["excluded_ambiguous_adjacent_group_pairs"] == 1
    assert result["audit"]["prediction"]["objects_without_events"] == 1
    assert result["primary"]["objects"]["reference"] == 2


def test_static_object_history_rows_are_not_additional_objects(tmp_path):
    predicted, reference = export(tmp_path / "p.sqlite"), export(tmp_path / "r.sqlite")
    with sqlite3.connect(predicted) as c:
        c.execute("INSERT INTO object_obj0 SELECT * FROM object_obj0")
    result = score_exports(predicted, reference, RULES)
    assert result["primary"]["objects"]["predicted"] == 1
    assert result["supplementary"]["object_attributes"]["f1"] == 1


def test_static_serialization_times_do_not_change_attribute_facts(tmp_path):
    p, r = export(tmp_path / "p.sqlite"), export(tmp_path / "r.sqlite")
    with sqlite3.connect(p) as c:
        c.execute("UPDATE object_obj0 SET ocel_time='2024-01-01T00:00:00Z'")
    assert score_exports(p, r, RULES)["supplementary"]["object_attributes"]["f1"] == 1


def test_dynamic_attributes_require_the_change_time(tmp_path):
    p, r = export(tmp_path / "p.sqlite"), export(tmp_path / "r.sqlite")
    for path, time in ((p, TIME), (r, "2024-01-02T00:00:00Z")):
        with sqlite3.connect(path) as c:
            c.execute(
                "UPDATE object_obj0 SET ocel_changed_field='quantity', ocel_time=?",
                (time,),
            )
    assert score_exports(p, r, RULES)["supplementary"]["object_attributes"]["f1"] == 0


def test_tied_middle_group_is_not_removed_to_create_a_new_edge(tmp_path):
    events = [
        ("a", "A", "rows", "1", TIME),
        ("b", "B", "rows", "2", "2024-01-02T00:00:00Z"),
        ("c", "C", "rows", "3", "2024-01-02T00:00:00Z"),
        ("d", "D", "rows", "4", "2024-01-03T00:00:00Z"),
    ]
    data = {"events": events, "e2o": [(e[0], "T-1", "primary") for e in events]}
    result = compare(tmp_path, data, data)
    assert result["ocdfg"]["edges"]["reference"] == 0
    assert result["ocdfg"]["edges"]["f1"] is None
    assert result["audit"]["prediction"]["excluded_ambiguous_adjacent_group_pairs"] == 2


def test_known_empty_reference_conventions_are_exact():
    positive = Counter({("fact",): 1})
    empty = Counter()
    score = counter_score(empty, positive)
    assert (score["precision"], score["recall"], score["f1"]) == (0, 0, 0)
    score = counter_score(positive, empty)
    assert (score["precision"], score["recall"], score["f1"]) == (0, None, 0)


def test_import_failure_has_no_primary_scores_and_filtering_is_disclosed(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "experiments.evaluation.quality_metrics.inspect_export",
        lambda _: {"stored_valid": True, "import_error": "blocked"},
    )
    assert assess_export(tmp_path / "p", tmp_path / "r", RULES)["primary"] is None
    p, r = export(tmp_path / "p.sqlite"), export(tmp_path / "r.sqlite")
    monkeypatch.setattr(
        "experiments.evaluation.quality_metrics.inspect_export",
        lambda _: {
            "stored_valid": True,
            "import_counts": {"object": 0},
            "lossless_import": False,
        },
    )
    result = assess_export(p, r, RULES)
    assert result["export_success"] and result["primary"]["objects"]["reference"] == 1
    assert result["conformance"]["lossless_import"] is False


@pytest.mark.parametrize(
    "accepted,context", [(False, "immutable_pre_patch"), (True, "final_run_context")]
)
def test_replay_rejects_unaccepted_or_later_context(tmp_path, accepted, context):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "accepted_patch": accepted,
                "context_kind": context,
                "source": {"sha256": "x"},
            }
        )
    )
    result = score_repair_pair(path, tmp_path / "unused.sqlite", {"source_sha256": "x"})
    assert result["eligible"] is False and result["delta_f1"] is None


def test_blocked_replay_control_does_not_receive_an_invented_zero_score(
    tmp_path, monkeypatch
):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "accepted_patch": True,
                "context_kind": "immutable_pre_patch",
                "source": {"sha256": "x"},
                "branches": {
                    "no_repair": {
                        "stage": "blueprint",
                        "blocking_codes": ["duplicate"],
                    },
                    "saved_patch": {"stage": "export", "blocking_codes": []},
                },
            }
        )
    )
    monkeypatch.setattr(
        "experiments.evaluation.ocel_scoring.assess_export",
        lambda *_: {"export_success": True, "primary": {"objects": {"f1": 0.5}}},
    )
    result = score_repair_pair(path, tmp_path / "unused", {"source_sha256": "x"})
    assert result["eligible"] is True and result["delta_f1"] is None
    assert result["resolved_blocking_codes"] == ["duplicate"]


def test_reads_do_not_modify_files_and_missing_inputs_are_not_created(tmp_path):
    p, r = export(tmp_path / "p.sqlite"), export(tmp_path / "r.sqlite")
    before = [sha256(p), sha256(r)]
    score_exports(p, r, RULES)
    assert before == [sha256(p), sha256(r)]
    with pytest.raises(ScoringInputError):
        score_exports(tmp_path / "missing.sqlite", r, RULES)
    assert not (tmp_path / "missing.sqlite").exists()


@pytest.mark.parametrize("dataset", ["forgeflow", "trialversion", "procurechange"])
def test_all_three_profiles_are_pinned_and_json_serializable(dataset):
    rules = load_profile(dataset)
    assert rules["reference_sha256"].startswith("sha256:")
    assert rules["source_sha256"].startswith("sha256:")
    json.dumps(rules)


def test_freeze_documentation_excludes_solution_artifacts():
    from experiments.freeze_thesis_evaluation import permitted_documentation

    text = (
        "# Demo\n## Purpose\nground_truth.sqlite\n"
        "## Persistence pattern\nObserved rows.\n"
        "## Case views\nreference SQL\n## Reproduction\ngenerate_data.py\n"
    )
    result = permitted_documentation(text)
    assert "Observed rows." in result
    assert "ground_truth" not in result and "reference SQL" not in result
    assert "generate_data" not in result


def test_freeze_refuses_to_overwrite_a_previous_freeze(tmp_path):
    from experiments.freeze_thesis_evaluation import freeze

    with pytest.raises(FileExistsError):
        freeze(tmp_path, tmp_path / "does-not-exist")


def test_final_protocol_matches_pipeline_configuration_and_scoring():
    from pathlib import Path

    import yaml

    from app.config import load_config

    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs/thesis-evaluation.yaml")
    plan = yaml.safe_load(
        (
            root / "experiments/protocols/thesis_evaluation_plan_20261015.yaml"
        ).read_text()
    )
    assert config.agents.agent_3.model == "anthropic/claude-opus-5.5"
    assert config.llm.reasoning_effort == "medium"
    assert config.agents.agent_3.max_tokens == 128000
    assert plan["pipeline_settings"]["model"] == config.agents.agent_3.model
    assert plan["status"] == "completed"
    assert plan["executable"] is False
    assert plan["allow_real_llm"] is False
    assert set(plan["evaluation"]["primary_metrics"]["fact_families"]) == {
        "objects",
        "events",
        "unqualified_e2o",
        "o2o_endpoint_pairs",
    }
    assert plan["run_matrix"]["totals"]["evaluation_end_to_end_runs"] == 20
    for setting in (
        "max_candidate_repair_attempts",
        "max_repair_attempts",
        "max_post_sql_repair_attempts",
    ):
        assert plan["pipeline_settings"][setting] == getattr(config.workflow, setting)
    assert (
        plan["evaluation"]["empty_category_conventions"][
            "reference_nonempty_prediction_empty"
        ]["precision"]
        == 0
    )
    assert (
        "only adjacent time groups containing exactly one"
        in plan["evaluation"]["process_structure"]["tied_timestamp_rule"]
    )


def test_final_protocol_covers_subscription_runs_and_time_goal():
    from pathlib import Path

    import yaml
    from experiments.evaluation.frozen_input import PROTOCOL_FILE

    root = Path(__file__).resolve().parents[2]
    plan = yaml.safe_load((root / PROTOCOL_FILE).read_bytes())
    amendments = plan["amendments"]
    campaign = yaml.safe_load((root / amendments["subscription"]).read_bytes())
    time_goal = yaml.safe_load((root / amendments["time_goal"]).read_bytes())
    assert campaign["parent_protocol"] == PROTOCOL_FILE
    assert time_goal["parent_protocol"] == amendments["subscription"]
    assert campaign["model"] == plan["codex_settings"]["model"] == "gpt-6.1-sol"
    assert campaign["reasoning_effort"] == "medium"
    assert campaign["baseline"]["initial_profiles"] is False
    assert campaign["pipeline"]["source_documentation_policy"] == "none"
    prompt = (root / campaign["baseline"]["prompt"]).read_text(encoding="utf-8")
    assignment = plan["common_conditions"]["extraction_assignment_text"]
    assert " ".join(prompt.split("\n\n")[0].split()) == assignment

    matrix = plan["run_matrix"]
    assert len(matrix["ground_truth"]) == 3
    assert len(matrix["exploratory_case_studies"]) == 2
    assert campaign["baseline"]["total"] == 9
    assert campaign["pipeline"]["total"] == 8
    assert matrix["totals"]["count_continuations_as_new_attempts"] is False
    budget = plan["budget_matching"]
    assert budget["token_matching"] is False
    assert budget["codex_time_limit_seconds"] == 1800
    assert budget["sol_pipeline_benchmark_limit_seconds"] == 1800
    assert time_goal["scope"]["original_benchmark_pipeline_slots"] == ["pc2"]
    assert budget["sol_pipeline_exceptions"] == {
        "pc2": {"target_seconds": 1800, "abort_at_target": False}
    }


def test_cli_rejects_changed_source_before_assessing_an_export(tmp_path, monkeypatch):
    import sys

    import experiments.evaluation.ocel_scoring as scorer

    root = tmp_path / "forgeflow"
    root.mkdir()
    (root / "ground_truth.ocel2.sqlite").write_text("reference")
    (root / "source.sqlite").write_text("changed source")
    monkeypatch.setattr(
        scorer,
        "load_profile",
        lambda _, path: {
            "reference_sha256": sha256(root / "ground_truth.ocel2.sqlite"),
            "source_sha256": "not-the-source-hash",
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scorer",
            "--dataset",
            "forgeflow",
            "--prediction",
            "unused",
            "--external-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "result.json"),
        ],
    )
    with pytest.raises(ScoringInputError, match="source hash mismatch"):
        scorer.main()
    assert not (tmp_path / "result.json").exists()


def test_repair_delta_is_only_the_saved_patch_difference(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "accepted_patch": True,
                "context_kind": "immutable_pre_patch",
                "source": {"sha256": "x"},
                "branches": {
                    "no_repair": {"stage": "export"},
                    "saved_patch": {"stage": "export"},
                },
            }
        )
    )

    def assessed(path, *_):
        return {
            "export_success": True,
            "primary": {
                "events": {"f1": 0.8 if path.parent.name == "saved_patch" else 0.3}
            },
        }

    monkeypatch.setattr("experiments.evaluation.ocel_scoring.assess_export", assessed)
    result = score_repair_pair(path, tmp_path / "unused", {"source_sha256": "x"})
    assert result["delta_f1"]["events"] == pytest.approx(0.5)
    assert result["independent_runs"] == result["new_llm_calls"] == 0
