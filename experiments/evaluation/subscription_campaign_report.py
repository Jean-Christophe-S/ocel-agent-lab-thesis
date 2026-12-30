"""Offline, append-only reporting for separately declared subscription attempts.

Usage: python -m experiments.evaluation.subscription_campaign_report MANIFEST OUTPUT
(set PYTHONPATH=backend). No execution/provider imports or subprocesses are used.
Manifest: {"attempts": [{"run_id": ..., "group": ..., "dataset": ...,
"status": ..., "export": ..., "source": ..., "reference": ...}]}.
Paths are relative to the manifest. Future groups require model
gpt-6.1-sol, reasoning_effort medium, source_documentation_policy none and
timeout_seconds 1800. Legacy groups instead supply original_score; those scores
are read verbatim, never recalculated. Unsuccessful attempts always retain null
semantic scores, even when an intermediate export exists. Exploratory rows omit
reference and get conformance only. Declare planned rows with status planned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "experiments/evaluation/ocel_scoring.py": "d1e668745abdd9310e2d940e0a0eb8a24de886ebefbc7dfd21647b4e9ca9f088",
    "experiments/protocols/thesis_scoring_v2.yaml": "0cfeb50f85b15ad95dafac1a027c88a852b8de7d24eed0074b0ab2bd1c6f5b0c",
    "experiments/protocols/thesis_relation_equivalences_v1.yaml": "84e3e009ad43036b1c73a1a12d4b3d36c82e8926c9813829bcccb978f33e78a6",
}
GROUPS = ("native_opus", "posthoc_pc_continuation", "sol_pipeline",
          "sol_pipeline_posthoc", "direct_sol_baseline")
GT = ("forgeflow", "trialversion", "procurechange")
EXPLORATORY = ("openf1_abu_dhabi_2025", "chicago_council_200")
UNEXECUTED = {"planned", "not_started", "preflight_blocked"}
ATTEMPTED = {"completed", "failed", "exception", "harness_exception", "timeout", "cancelled"}
LIMITATIONS = [
    "Direct Sol baselines receive the source SQLite only; prior shared-profile baselines are a different condition.",
    "Native Opus, post-hoc ProcureChange continuation, Sol pipeline and direct Sol baseline remain separate groups.",
    "Post-hoc continuation is dependent engineering evidence, not an independent native repetition.",
    "Exploratory datasets have no ground-truth F1; averages exclude failures and unavailable semantic scores.",
    "Model, method, context and revision differences prevent a model-controlled causal comparison.",
]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_pins() -> None:
    for name, expected in PINS.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen scoring artifact changed: {name}")


def compact(result: dict) -> dict:
    """Retain distinct primary, qualified and OCDFG metrics without large matches."""
    conformance = result.get("conformance") or {}
    return {
        "export_success": result.get("export_success", False),
        "primary": result.get("primary"),
        "qualified": result.get("qualified"),
        "ocdfg": result.get("ocdfg"),
        "conformance": {key: conformance[key] for key in (
            "stored_valid", "counts", "invalid_timestamps", "constraints_satisfied",
            "import_counts", "lossless_import", "reason", "error",
        ) if key in conformance},
        "semantic_unavailable_reason": result.get("semantic_unavailable_reason"),
        "raw_scoring_diagnostics": {key: result[key] for key in (
            "inputs", "alignment", "audit", "structural_identity_only",
            "supplementary", "strict_qualified", "equivalence_registry",
            "relation_review_pool", "linkage_profile", "interpretation",
        ) if key in result},
    }


def score_attempt(attempt: dict, base: Path) -> dict:
    from experiments.evaluation.ocel_scoring import assess_export, load_profile
    from experiments.evaluation.quality_metrics import inspect_export

    row = {key: attempt.get(key) for key in (
        "run_id", "group", "dataset", "status", "model", "reasoning_effort",
        "source_documentation_policy", "timeout_seconds", "runtime_seconds",
        "parent_run_id", "error", "time_goal_seconds", "time_accounting",
    )}
    group, dataset = row["group"], row["dataset"]
    if group not in GROUPS or dataset not in GT + EXPLORATORY:
        raise ValueError("Unknown group or dataset")
    if row["status"] not in UNEXECUTED | ATTEMPTED:
        raise ValueError("Unknown status; distinguish preflight-blocked from attempted failures")
    row["execution_started"] = row["status"] in ATTEMPTED
    if group == "posthoc_pc_continuation" and dataset != "procurechange":
        raise ValueError("Continuation group is restricted to ProcureChange")
    if group == "sol_pipeline_posthoc" and not row.get("parent_run_id"):
        raise ValueError("A post-hoc Sol continuation requires its parent_run_id")
    row.update(export_success=False, primary=None, qualified=None, ocdfg=None)

    def path(key: str) -> Path:
        return (base / attempt[key]).resolve()

    if group in ("native_opus", "posthoc_pc_continuation"):
        original = path("original_score")
        saved = json.loads(original.read_text(encoding="utf-8"))
        if saved.get("dataset", dataset) != dataset:
            raise ValueError("Original score dataset mismatch")
        row.update(compact(saved))
        if row["status"] != "completed":
            row.update(export_success=False, primary=None, qualified=None, ocdfg=None)
        row.update(original_score=str(original), original_score_sha256=digest(original))
        return row

    for key, expected in (
        ("model", "gpt-6.1-sol"), ("reasoning_effort", "medium"),
        ("source_documentation_policy", "none"),
    ):
        if row[key] != expected:
            raise ValueError(f"Future attempt requires {key}={expected!r}")
    if row["timeout_seconds"] != 1800:
        accounting = row.get("time_accounting") or {}
        if not (
            group in {"sol_pipeline", "sol_pipeline_posthoc"}
            and row["timeout_seconds"] is None
            and row.get("time_goal_seconds") == 1800
            and accounting.get("abort_at_target") is False
            and accounting.get("target_seconds") == 1800
        ):
            raise ValueError(
                "Future attempt requires timeout_seconds=1800 "
                "or explicit authorized soft time goal"
            )
    if row["status"] != "completed":
        row["semantic_unavailable_reason"] = "Attempt not completed; no semantic score."
        return row
    source = path("source")
    row["source_sha256"] = "sha256:" + digest(source)
    if dataset in GT:
        rules = load_profile(dataset)
        reference = path("reference")
        if row["source_sha256"] != rules["source_sha256"]:
            raise ValueError("Frozen source hash mismatch")
        if "sha256:" + digest(reference) != rules["reference_sha256"]:
            raise ValueError("Frozen reference hash mismatch")
    prediction = path("export")
    if not prediction.is_file():
        row["semantic_unavailable_reason"] = "Completed attempt has no export."
        return row
    row["export_sha256"] = "sha256:" + digest(prediction)
    # Importers receive a disposable copy, so old exports cannot be modified.
    scratch = ROOT / ".codex_tmp" / "offline_subscription_scoring"
    scratch.mkdir(parents=True, exist_ok=True)
    # PM4Py may retain a SQLite handle until process shutdown on Windows. Cleanup
    # of the disposable copy must not discard an already computed score.
    with tempfile.TemporaryDirectory(
        prefix="score-", dir=scratch, ignore_cleanup_errors=True
    ) as directory:
        copied = Path(directory) / "ocel2.sqlite"
        shutil.copyfile(prediction, copied)
        if dataset in GT:
            result = assess_export(copied, reference, rules)
        else:
            try:
                conformance = inspect_export(copied)
                result = {"conformance": conformance, "export_success": bool(
                    conformance.get("stored_valid") and conformance.get("import_counts") is not None
                ), "primary": None}
            except Exception as exc:
                result = {"export_success": False, "primary": None,
                          "conformance": {"error": f"{type(exc).__name__}: {exc}"}}
            result["semantic_unavailable_reason"] = "Exploratory source: no ground truth."
    row.update(compact(result))
    return row


def summarize(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["group"], row["dataset"])].append(row)
    summaries = []
    for (group, dataset), values in sorted(buckets.items()):
        scores = defaultdict(list)
        for row in values:
            for category, score in (row.get("primary") or {}).items():
                if isinstance(score, dict) and score.get("f1") is not None:
                    scores[category].append(score["f1"])
        summaries.append({
            "group": group, "dataset": dataset, "declared_rows": len(values),
            "status_counts": dict(Counter(row["status"] for row in values)),
            "attempted_runs": sum(row.get("execution_started", row["status"] in ATTEMPTED) for row in values),
            "unexecuted_rows": sum(row["status"] in UNEXECUTED for row in values),
            "export_successes": sum(bool(row["export_success"]) for row in values),
            "primary_f1": {key: {"mean": sum(items) / len(items), "n_scored": len(items)}
                           for key, items in sorted(scores.items())},
        })
    return summaries


def build_report(manifest: Path) -> dict:
    verify_pins()
    attempts = json.loads(manifest.read_text(encoding="utf-8"))["attempts"]
    identifiers = [item["run_id"] for item in attempts]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate run_id; every attempt must be retained separately")
    rows = [score_attempt(item, manifest.parent) for item in attempts]
    expected = {"direct_sol_baseline": {dataset: 3 for dataset in GT},
                "sol_pipeline": {**{dataset: 2 for dataset in GT},
                                 **{dataset: 1 for dataset in EXPLORATORY}}}
    counts = Counter((row["group"], row["dataset"]) for row in rows)
    return {"kind": "offline_subscription_campaign_report", "new_llm_calls": 0,
            "frozen_artifact_sha256": PINS, "limitations": LIMITATIONS,
            "planned_matrix": expected,
            "matrix_declared_complete": all(counts[group, dataset] == n for group, datasets in expected.items()
                                   for dataset, n in datasets.items()),
            "attempts": rows, "comparison": summarize(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Report output already exists; old scores are never overwritten")
    report = build_report(args.manifest.resolve())
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "attempts": len(report["attempts"]),
                      "matrix_declared_complete": report["matrix_declared_complete"], "new_llm_calls": 0}))


if __name__ == "__main__":
    main()
