"""Offline admission and soft-time supervisor for one native recovery child.

The native backend owns recovery permission, evidence and resource gates.
Admission is offline; execution uses only the audited subscription mailbox.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from experiments import subscription_pipeline_recovery as native  # noqa: E402
from experiments.subscription_pipeline import (  # noqa: E402
    EFFORT,
    MODEL,
    digest,
    implementation_hashes,
    load_manifest,
    lock_host_network,
    write_new,
)
from experiments.subscription_time_goal import time_accounting, time_goal  # noqa: E402

STOPPED = {
    "failed",
    "cancelled",
    "waiting_for_review",
    "attempt_deadline_exhausted",
    "harness_exception",
    "worker_failed_without_result",
    "recovery_harness_exception",
    "recovery_worker_failed",
    "recovery_deadline_exhausted",
}
EXTRA_IMPLEMENTATION = (
    "experiments/subscription_pipeline_recovery.py",
    "experiments/subscription_time_goal.py",
    "experiments/subscription_result_first_recovery.py",
    "backend/tests/test_subscription_result_first_recovery.py",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def reviewed_hashes(manifest: dict, receipt_path: Path | None) -> tuple[dict, dict]:
    """Bind every changed implementation byte to a separately supplied review."""
    current = implementation_hashes()
    current.update(
        {name: digest((ROOT / name).read_bytes()) for name in EXTRA_IMPLEMENTATION}
    )
    original = manifest["implementation_sha256"]
    delta = {
        name: {"primary": original.get(name), "posthoc": current.get(name)}
        for name in sorted(original.keys() | current.keys())
        if original.get(name) != current.get(name)
    }
    if delta:
        receipt = read_json(receipt_path) if receipt_path else {}
        if (
            receipt.get("approved") is not True
            or receipt.get("tests_passed") is not True
            or receipt.get("implementation_delta") != delta
        ):
            raise ValueError(
                "Exact approved, tests-passed reviewed revision is required"
            )
    return current, delta


def run_chain(parent: Path) -> list[Path]:
    """Follow native ancestors; copy no siblings and never follow symlinks."""
    chain = []
    seen = set()
    while True:
        if parent.name in seen or parent.is_symlink():
            raise ValueError("Invalid native run chain")
        seen.add(parent.name)
        state = read_json(parent / "workflow_state.json")
        if state.get("run_id") != parent.name:
            raise ValueError("Native run directory and state identity differ")
        for path in parent.rglob("*"):
            if (
                path.is_symlink()
                or parent.resolve() not in path.resolve().parents
                or path.name.lower() in {".env", "credentials", "credentials.json"}
                or path.suffix.lower() in {".pem", ".key"}
            ):
                raise ValueError(
                    "Run chain contains a symlink, escaped path or secrets"
                )
        chain.append(parent)
        ancestor = state.get("recovery_parent_run_id")
        if not ancestor:
            return chain
        if Path(ancestor).name != ancestor or ancestor in {".", ".."}:
            raise ValueError("Invalid native ancestor ID")
        parent = parent.parent / ancestor


def declare(
    primary: Path,
    destination: Path,
    runtime_root: Path,
    *,
    previous_attempt: Path | None = None,
    reviewed_revision: Path | None = None,
    diagnose_saved_draft: bool = False,
    _runtime_base: Path | None = None,
) -> dict:
    primary, destination, runtime_root = (
        path.resolve() for path in (primary, destination, runtime_root)
    )
    if destination.parent != primary.parent / "posthoc":
        raise ValueError("Destination must be a new direct child of pipeline/posthoc")
    # Injection exists solely for isolated offline fixtures; CLI has no override.
    runtime_base = (_runtime_base or ROOT / "outputs").resolve()
    if runtime_base not in runtime_root.parents:
        raise ValueError("Production runtime root must be under repository outputs")
    if (
        runtime_root == destination
        or destination in runtime_root.parents
        or runtime_root in destination.parents
    ):
        raise ValueError("Runtime root and attempt destination must be separate")
    manifest = load_manifest(primary)
    original_result = read_json(primary / "result.json")
    if original_result.get("status") not in STOPPED:
        raise ValueError("An actual stopped primary failure is required")
    if manifest.get("model") != MODEL or manifest.get("reasoning_effort") != EFFORT:
        raise ValueError("Original GPT-6.1 Sol medium model is required")
    config_bytes = (primary / "config.yaml").read_bytes()
    if digest(config_bytes) != manifest["config_sha256"]:
        raise ValueError("Original config bytes changed")
    current, delta = reviewed_hashes(manifest, reviewed_revision)
    dependency = None
    parent_id = manifest["request"]["run_id"]
    parent = Path(original_result["last_segment"]) / "runs" / parent_id
    if previous_attempt:
        previous_attempt = previous_attempt.resolve()
        prior = read_json(previous_attempt / "declaration.json")
        outcome = read_json(previous_attempt / "result.json")
        if (
            prior.get("primary_directory") != str(primary)
            or prior.get("parent_id") != parent_id
            or prior.get("native_depth") != 1
            or outcome.get("status") not in STOPPED
        ):
            raise ValueError(
                "Previous attempt must be a terminal depth-one native child"
            )
        parent = Path(outcome["output_directory"])
        parent_id = prior["child_id"]
        dependency = {
            "directory": str(previous_attempt),
            "declaration_sha256": digest(
                (previous_attempt / "declaration.json").read_bytes()
            ),
            "result_sha256": digest((previous_attempt / "result.json").read_bytes()),
        }
    parent = parent.resolve()
    state = read_json(parent / "workflow_state.json")
    depth = state.get("recovery_depth", 0)
    if type(depth) is not int or depth < 0 or depth >= 2:
        raise ValueError("Native recovery depth must be below two")
    if previous_attempt and (
        depth != 1
        or state.get("recovery_parent_run_id") != manifest["request"]["run_id"]
    ):
        raise ValueError(
            "Previous raw state must be the primary's depth-one native child"
        )
    if not previous_attempt and depth != 0:
        raise ValueError("Original primary must be depth zero")
    if diagnose_saved_draft:
        draft = (
            (state.get("agent_3_evidence_checkpoint") or {})
            .get("blueprint_planning_envelope", {})
            .get("partial_blueprint_proposal")
        )
        if state.get("status") not in {"failed", "waiting_for_review"} or not draft:
            raise ValueError("Native diagnosis requires a stopped saved planning draft")
    if state.get("run_id") != parent_id or not state.get("process_selection"):
        raise ValueError("Native recovery requires the saved accepted A1 checkpoint")
    if (state.get("dataset_provenance") or {}).get("sha256") != manifest["source"][
        "sha256"
    ]:
        raise ValueError("Original source provenance changed")
    config = state.get("config", {})
    if config.get("llm_reasoning_effort", EFFORT) != EFFORT:
        raise ValueError("Saved reasoning effort changed")
    child_id = parent_id + "-result01"
    chain = run_chain(parent)
    if chain[-1].name != manifest["request"]["run_id"] or len(chain) != depth + 1:
        raise ValueError("Incomplete original native lineage")
    if len(str(runtime_root)) > 120:
        raise ValueError("Choose a short native runtime root")
    for folder in chain:
        if runtime_root == folder or folder in runtime_root.parents:
            raise ValueError("Runtime root must be separate from original runs")
    for path in (primary.parent / "posthoc").glob("*/declaration.json"):
        old = read_json(path)
        if (
            old.get("primary_directory") == str(primary)
            and old.get("parent_id") == parent_id
        ):
            raise ValueError(
                "Parent already has an immutable recovery admission; no sibling reset"
            )
    if (runtime_root / child_id).exists():
        raise ValueError("Native child already exists")
    for run_root in {parent.parent, runtime_root}:
        for saved in run_root.glob("*/workflow_state.json"):
            if read_json(saved).get("recovery_parent_run_id") == parent_id:
                raise ValueError("Parent already has a native child; no sibling reset")
    snapshots = {folder.name: native.snapshot(folder) for folder in chain}
    for folder in chain:
        copied = runtime_root / folder.name
        if copied.exists() and native.snapshot(copied) != snapshots[folder.name]:
            raise ValueError("Runtime ancestor differs from original snapshot")
    destination.mkdir(parents=True, exist_ok=False)
    runtime_root.mkdir(parents=True, exist_ok=True)
    for folder in reversed(chain):
        copied = runtime_root / folder.name
        if not copied.exists():
            shutil.copytree(folder, copied)
        if native.snapshot(copied) != snapshots[folder.name]:
            raise ValueError("Native run chain copy is not byte identical")
    now = datetime.now(UTC).isoformat()
    declaration = {
        "phase": "result_first_native_recovery",
        "independent_repetition": False,
        "primary_success": False,
        "primary_directory": str(primary),
        "primary_manifest_sha256": digest((primary / "manifest.json").read_bytes()),
        "primary_result": original_result,
        "primary_result_sha256": digest((primary / "result.json").read_bytes()),
        "config_sha256": digest(config_bytes),
        "model": MODEL,
        "reasoning_effort": EFFORT,
        "parent_id": parent_id,
        "child_id": child_id,
        "native_depth": depth + 1,
        "parent_directory": str(runtime_root / parent_id),
        "original_parent_directory": str(parent),
        "parent_artifacts_sha256": snapshots[parent_id],
        "original_run_chain": {str(folder): snapshots[folder.name] for folder in chain},
        "depends_on_attempt": dependency,
        "source": manifest["source"],
        # Native worker compares its own unexpanded implementation map exactly.
        "implementation_sha256": implementation_hashes(),
        "reviewed_implementation_sha256": current,
        "implementation_revision": delta,
        "reviewed_revision_receipt": str(reviewed_revision.resolve())
        if reviewed_revision
        else None,
        "reviewed_revision_receipt_sha256": digest(reviewed_revision.read_bytes())
        if reviewed_revision
        else None,
        "recovery_driver_sha256": digest(Path(native.__file__).read_bytes()),
        "supervisor_sha256": digest(Path(__file__).read_bytes()),
        "started_at": now,
        "execution_started_at": now,
        "time_goal_started_at": manifest["started_at"],
        "target_at": time_goal(manifest["started_at"]),
        "deadline": None,
        "abort_at_target": False,
        "budget_seconds": 1800,
        "a1_resampling": False,
        "feedback": "",
        "proposal": None,
        "auto_diagnose": diagnose_saved_draft,
        "diagnose_saved_draft": diagnose_saved_draft,
        "parent_semantic_patches": False,
        "external_api_calls": 0,
        "actual_token_usage": "unknown",
        "actual_cost": "unknown",
    }
    write_new(destination / "declaration.json", declaration)
    return declaration


def diagnose_worker(destination: Path, declaration: dict) -> dict:
    """Use native proposal generation through the injected subscription provider.

    The native backend validates the saved typed draft and owns all proposal,
    lineage, permission, evidence and budget checks. No proposal is fabricated.
    """
    native.remaining(declaration["deadline"])
    if (
        digest(Path(native.__file__).read_bytes())
        != declaration["recovery_driver_sha256"]
    ):
        raise ValueError("Recovery driver changed after declaration")
    primary = Path(declaration["primary_directory"])
    manifest = load_manifest(primary)
    parent = Path(declaration["parent_directory"])
    if native.snapshot(parent) != declaration["parent_artifacts_sha256"]:
        raise ValueError("Parent changed since the recovery declaration")
    if implementation_hashes() != declaration["implementation_sha256"]:
        raise ValueError("Implementation changed after recovery declaration")
    saved = read_json(parent / "workflow_state.json")
    if saved.get("status") not in {"failed", "waiting_for_review"}:
        raise ValueError("Native diagnosis requires a stopped saved planning draft")
    manager = native.SourceOnlyEvaluationDatasetManager(
        datasets_root=manifest["datasets_root"],
        external_datasets_root=manifest["external_datasets_root"],
    )
    if (
        manager.source_provenance(manifest["dataset"]).sha256
        != declaration["source"]["sha256"]
    ):
        raise ValueError("Recovery source hash differs")
    provider = native.AuditedSubscriptionMailbox(
        destination / "calls", declaration["deadline"]
    )
    runner = native.SubscriptionRunner(
        dataset_manager=manager,
        config_path=primary / "config.yaml",
        output_root=parent.parent,
        llm_provider=provider,
    )

    def refuse_a1(*args, **kwargs):
        raise RuntimeError("Posthoc recovery forbids A1 resampling")

    runner.candidate_process_agent.run = refuse_a1
    state = runner.recover_run(
        declaration["parent_id"],
        native.RecoveryRequest(
            run_id=declaration["child_id"],
            acknowledge_new_attempt=True,
            auto_diagnose=True,
            proposal_id=None,
            feedback="",
        ),
    )
    result = {
        "phase": declaration["phase"],
        "status": state.status,
        "current_step": state.current_step,
        "failure_reason": state.failure_reason,
        "parent_id": declaration["parent_id"],
        "child_id": state.run_id,
        "codex_turns": provider.calls,
        "actual_token_usage": "unknown",
        "external_api_calls": 0,
        "source_unchanged": manager.source_provenance(manifest["dataset"]).sha256
        == declaration["source"]["sha256"],
        "parent_artifacts_unchanged": native.snapshot(parent)
        == declaration["parent_artifacts_sha256"],
        "output_directory": str(parent.parent / state.run_id),
        "auto_diagnose": True,
        "diagnose_saved_draft": True,
        "feedback": "",
        "requested_proposal_id": None,
        "proposal_generation": "native_review_agent",
        "a1_resampling": False,
    }
    if state.ocel_quality_report:
        result["counts"] = {
            key: value
            for key, value in state.ocel_quality_report.counts.model_dump(
                mode="json"
            ).items()
            if key.startswith("total_")
        }
    return result


def worker(destination: Path) -> dict:
    """No fallback: errors and native refusals remain failed outcomes."""
    lock_host_network()
    declaration = {}
    try:
        declaration = read_json(destination / "declaration.json")
        if digest(Path(__file__).read_bytes()) != declaration["supervisor_sha256"]:
            raise ValueError("Supervisor changed after declaration")
        primary = Path(declaration["primary_directory"])
        if (
            digest((primary / "manifest.json").read_bytes())
            != declaration["primary_manifest_sha256"]
            or digest((primary / "result.json").read_bytes())
            != declaration["primary_result_sha256"]
        ):
            raise ValueError(
                "Original primary admission/result changed after declaration"
            )
        if (
            digest((primary / "config.yaml").read_bytes())
            != declaration["config_sha256"]
        ):
            raise ValueError("Original config bytes changed after declaration")
        receipt = declaration["reviewed_revision_receipt"]
        if (
            receipt
            and digest(Path(receipt).read_bytes())
            != declaration["reviewed_revision_receipt_sha256"]
        ):
            raise ValueError("Reviewed revision receipt changed after declaration")
        if (
            reviewed_hashes(
                load_manifest(primary),
                Path(declaration["reviewed_revision_receipt"])
                if declaration["reviewed_revision_receipt"]
                else None,
            )[0]
            != declaration["reviewed_implementation_sha256"]
        ):
            raise ValueError("Reviewed implementation changed after declaration")
        dependency = declaration.get("depends_on_attempt")
        if dependency:
            previous = Path(dependency["directory"])
            for name in ("declaration", "result"):
                path = previous / f"{name}.json"
                if (
                    not path.is_file()
                    or digest(path.read_bytes()) != dependency[f"{name}_sha256"]
                ):
                    raise ValueError(
                        f"Predecessor {name} changed or disappeared after declaration"
                    )
        result = (
            diagnose_worker(destination, declaration)
            if declaration.get("diagnose_saved_draft", False)
            else native.recover_worker(destination)
        )
    except Exception as exc:
        result = {
            "status": "recovery_harness_exception",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        (destination / "traceback.txt").write_text(traceback.format_exc(), "utf-8")
    result["diagnose_saved_draft"] = declaration.get("diagnose_saved_draft", False)
    result["auto_diagnose"] = declaration.get("auto_diagnose", False)
    write_new(destination / "worker_result.json", result)
    return result


def supervise(destination: Path, declaration: dict) -> dict:
    lock_host_network()
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--destination",
        str(destination),
        "--worker",
    ]
    with (
        (destination / "stdout.jsonl").open("x", encoding="utf-8") as stdout,
        (destination / "stderr.txt").open("x", encoding="utf-8") as stderr,
    ):
        try:
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, start_new_session=os.name != "nt"
            )
            process.wait()  # No timeout: 30 minutes is a reporting goal.
            result = (
                read_json(destination / "worker_result.json")
                if (destination / "worker_result.json").exists()
                else {
                    "status": "recovery_worker_failed",
                    "exit_code": process.returncode,
                }
            )
        except Exception as exc:
            result = {
                "status": "recovery_harness_exception",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
    finished = datetime.now(UTC).isoformat()
    total = time_accounting(declaration["time_goal_started_at"], finished)
    result.update(
        finished_at=finished,
        phase=declaration["phase"],
        primary_status=declaration["primary_result"]["status"],
        time_accounting=total,
        total_lineage_wall_seconds=total["wall_seconds"],
        total_lineage_overtime_seconds=total["overtime_seconds"],
        execution_time_accounting=time_accounting(
            declaration["execution_started_at"], finished
        ),
        original_run_chain_unchanged=all(
            native.snapshot(Path(path)) == hashes
            for path, hashes in declaration["original_run_chain"].items()
        ),
        primary_result_unchanged=digest(
            (Path(declaration["primary_directory"]) / "result.json").read_bytes()
        )
        == declaration["primary_result_sha256"],
        actual_token_usage="unknown",
        actual_cost="unknown",
        external_api_calls=0,
        diagnose_saved_draft=declaration.get("diagnose_saved_draft", False),
        auto_diagnose=declaration.get("auto_diagnose", False),
    )
    write_new(destination / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--previous-attempt", type=Path)
    parser.add_argument("--reviewed-revision", type=Path)
    parser.add_argument("--diagnose-saved-draft", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if args.worker:
        worker(destination)
        return
    if not args.primary or not args.runtime_root:
        parser.error("--primary and --runtime-root are required for admission")
    declaration = declare(
        args.primary,
        destination,
        args.runtime_root,
        previous_attempt=args.previous_attempt,
        reviewed_revision=args.reviewed_revision,
        diagnose_saved_draft=args.diagnose_saved_draft,
    )
    print(json.dumps(supervise(destination, declaration)), flush=True)


if __name__ == "__main__":
    main()
