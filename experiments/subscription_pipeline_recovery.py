"""One explicitly labeled native posthoc recovery after a primary failure.

No independent A1 generation, semantic feedback, proposal or manual plan edit is
admitted. The immutable primary outcome stays separate from this child outcome.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from app.workflow.schemas import RecoveryRequest  # noqa: E402
from experiments.codex_subscription_smoke import SubscriptionRunner  # noqa: E402
from experiments.evaluation.source_context import (  # noqa: E402
    SourceOnlyEvaluationDatasetManager,
)
from experiments.subscription_pipeline import (  # noqa: E402
    BUDGET_SECONDS,
    AuditedSubscriptionMailbox,
    digest,
    implementation_hashes,
    load_manifest,
    lock_host_network,
    remaining,
    terminate_process_tree,
    write_new,
)

APPROVED_INTERRUPTION_FIX = {
    "backend/app/workflow/recovery.py",
    "backend/app/workflow/router.py",
    "backend/app/evidence/recovery.py",
}


def snapshot(folder: Path) -> dict:
    return {
        p.relative_to(folder).as_posix(): digest(p.read_bytes())
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def declare_recovery(
    primary: Path,
    destination: Path,
    *,
    revision_receipt: Path | None = None,
    depends_on: Path | None = None,
) -> dict:
    """Require an actual primary failure; never convert it to a success."""
    manifest = load_manifest(primary)
    result = json.loads((primary / "result.json").read_text("utf-8"))
    if result.get("status") not in {
        "failed",
        "cancelled",
        "waiting_for_review",
        "attempt_deadline_exhausted",
        "harness_exception",
        "worker_failed_without_result",
    }:
        raise ValueError(
            "Only an actual stopped primary failure admits posthoc recovery"
        )
    parent_segment = Path(result["last_segment"])
    parent_id = manifest["request"]["run_id"]
    parent_directory = parent_segment / "runs" / parent_id
    state = json.loads((parent_directory / "workflow_state.json").read_text("utf-8"))
    if not state.get("process_selection"):
        raise ValueError("Native recovery requires the saved accepted A1 checkpoint")
    current = implementation_hashes()
    original = manifest["implementation_sha256"]
    changed = {
        name
        for name in current.keys() | original.keys()
        if current.get(name) != original.get(name)
    }
    approved_retry_files = {
        "backend/app/workflow/runner.py",
        "backend/app/evidence/agent1_loop.py",
        "backend/app/evidence/agent3_loop.py",
        "backend/app/evidence/recovery.py",
    }
    attempt_number = 1
    dependency = None
    reviewed = APPROVED_INTERRUPTION_FIX
    if revision_receipt is not None:
        receipt = json.loads(revision_receipt.read_text("utf-8"))
        if receipt.get("approved") is not True:
            raise ValueError("An explicitly reviewed revision is required")
        reviewed = set(receipt["implementation_delta"])
        if reviewed != approved_retry_files:
            raise ValueError(
                "Reviewed retry delta must bind exactly the four approved backend files"
            )
        if set(changed) != reviewed:
            raise ValueError(
                "Actual implementation delta differs from reviewed revision"
            )
        for name in changed:
            if receipt["implementation_delta"][name] != {
                "primary": original[name],
                "posthoc": current[name],
            }:
                raise ValueError("Implementation hash differs from reviewed revision")
    if depends_on is not None:
        if revision_receipt is None:
            raise ValueError("Second sibling requires explicit reviewed revision")
        prior = json.loads((depends_on / "declaration.json").read_text("utf-8"))
        outcome = json.loads((depends_on / "result.json").read_text("utf-8"))
        if (
            prior["primary_directory"] != str(primary.resolve())
            or prior["child_id"] != parent_id + "-posthoc01"
        ):
            raise ValueError("Dependency is not the first sibling of this original")
        if outcome["status"] != "failed":
            raise ValueError(
                "Second sibling only follows a terminal failed first child"
            )
        prior_state = json.loads(
            (
                parent_directory.parent / prior["child_id"] / "workflow_state.json"
            ).read_text("utf-8")
        )
        a, b = (
            state["agent_3_evidence_checkpoint"],
            prior_state["agent_3_evidence_checkpoint"],
        )
        for field in (
            "budget_ledger",
            "rounds",
            "invocations",
            "seen_request_signatures",
            "seen_result_digests",
        ):
            if a[field] != b[field]:
                raise ValueError("Sibling would discard additional consumed resources")
        attempt_number = 2
        dependency = {
            "directory": str(depends_on.resolve()),
            "declaration_sha256": digest(
                (depends_on / "declaration.json").read_bytes()
            ),
            "result_sha256": digest((depends_on / "result.json").read_bytes()),
        }
    prior_declarations = []
    for recorded in (primary.parent / "posthoc").glob("*/declaration.json"):
        admission = json.loads(recorded.read_text("utf-8"))
        if admission.get("primary_directory") == str(primary.resolve()):
            prior_declarations.append(admission)
    if len(prior_declarations) >= 2 or any(
        item.get("child_id") == parent_id + f"-posthoc{attempt_number:02d}"
        for item in prior_declarations
    ):
        raise ValueError("At most two total immutable posthoc admissions are permitted")
    expected_id = parent_id + f"-posthoc{attempt_number:02d}"
    existing = [
        d for d in parent_directory.parent.glob(parent_id + "-posthoc*") if d.is_dir()
    ]
    if len(existing) >= 2 or any(d.name == expected_id for d in existing):
        raise ValueError("At most two total immutable posthoc children are permitted")
    if changed - reviewed:
        raise ValueError(
            "Implementation changed outside the three root-reviewed recovery files"
        )
    destination.mkdir(parents=True, exist_ok=False)
    now = datetime.now(UTC)
    declaration = {
        "phase": "linked_posthoc_native_recovery",
        "independent_repetition": False,
        "primary_success": False,
        "primary_directory": str(primary.resolve()),
        "primary_manifest_sha256": digest((primary / "manifest.json").read_bytes()),
        "primary_result": result,
        "parent_id": parent_id,
        "parent_directory": str(parent_directory.resolve()),
        "child_id": expected_id,
        "depends_on_attempt": dependency,
        "native_depth": 1,
        "attempt_number": attempt_number,
        "reviewed_revision_receipt": str(revision_receipt)
        if revision_receipt
        else None,
        "parent_artifacts_sha256": snapshot(parent_directory),
        "source": manifest["source"],
        "implementation_sha256": implementation_hashes(),
        "implementation_revision": {
            name: {"primary": original[name], "posthoc": current[name]}
            for name in sorted(changed)
        },
        "approved_implementation_delta": sorted(APPROVED_INTERRUPTION_FIX),
        "interruption_receipt": None,
        "recovery_driver_sha256": digest(Path(__file__).read_bytes()),
        "started_at": now.isoformat(),
        "deadline": (now + timedelta(seconds=BUDGET_SECONDS)).isoformat(),
        "budget_seconds": BUDGET_SECONDS,
        "authorization": "thesis-subscription-campaign: one linked continuation after a recorded failure",
        "a1_resampling": False,
        "feedback": "",
        "proposal": None,
        "parent_semantic_patches": False,
        "external_api_calls": 0,
        "actual_token_usage": "unknown; mailbox runtime does not report model usage",
    }
    write_new(destination / "declaration.json", declaration)
    return declaration


def declare_descendant(
    previous: Path, destination: Path, *, revision_receipt: Path
) -> dict:
    """One explicitly amended descendant, retaining its predecessor's deadline."""
    prior = json.loads((previous / "declaration.json").read_text("utf-8"))
    outcome = json.loads((previous / "result.json").read_text("utf-8"))
    receipt = json.loads(revision_receipt.read_text("utf-8"))
    amendment = receipt.get("deadline_amendment")
    if amendment is not None:
        if (
            amendment.get("maximum_seconds") != 1800
            or not amendment.get("reason")
            or not amendment.get("authorized_by")
        ):
            raise ValueError(
                "A fresh dependent allowance needs an explicit bounded root amendment"
            )
        allowance = 1800
    else:
        allowance = remaining(prior["deadline"])
    current = implementation_hashes()
    old = prior["implementation_sha256"]
    changed = {
        name
        for name in current.keys() | old.keys()
        if current.get(name) != old.get(name)
    }
    allowed = {
        "backend/app/workflow/recovery.py",
        "backend/app/workflow/router.py",
        "backend/app/workflow/runner.py",
        "backend/app/evidence/recovery.py",
        "backend/app/evidence/agent3_loop.py",
    }
    if (
        receipt.get("approved") is not True
        or receipt.get("predecessor_directory") != str(previous.resolve())
        or receipt.get("inherited_deadline") != prior["deadline"]
        or set(receipt.get("implementation_delta", {})) != allowed
        or changed != allowed
        or outcome["status"] not in {"failed", "waiting_for_review"}
    ):
        raise ValueError(
            "Descendant requires the exact reviewed five-file revision and inherited deadline"
        )
    for name in changed:
        if receipt["implementation_delta"][name] != {
            "primary": old[name],
            "posthoc": current[name],
        }:
            raise ValueError(
                "Descendant implementation hash differs from reviewed revision"
            )
    primary = Path(prior["primary_directory"])
    load_manifest(primary)
    admissions = [
        json.loads(path.read_text("utf-8"))
        for path in (primary.parent / "posthoc").glob("*/declaration.json")
    ]
    admissions = [
        item
        for item in admissions
        if item.get("primary_directory") == str(primary.resolve())
    ]
    cap = receipt.get("total_posthoc_cap")
    if cap not in {2, 3} or len(admissions) >= cap:
        raise ValueError("Amended total posthoc admission cap reached")
    parent = Path(outcome["output_directory"])
    state = json.loads((parent / "workflow_state.json").read_text("utf-8"))
    if state["run_id"] != prior["child_id"] or state["recovery_depth"] != 1:
        raise ValueError("Only one true depth-two descendant is authorized")
    if any(item.get("parent_id") == state["run_id"] for item in admissions):
        raise ValueError("This parent already has an immutable descendant admission")
    destination.mkdir(parents=True, exist_ok=False)
    now = datetime.now(UTC)
    declaration = {
        **prior,
        "phase": "linked_posthoc_native_descendant",
        "independent_repetition": False,
        "primary_success": False,
        "parent_id": state["run_id"],
        "parent_directory": str(parent.resolve()),
        "child_id": state["run_id"] + "-recovery01",
        "parent_artifacts_sha256": snapshot(parent),
        "native_depth": 2,
        "depends_on_attempt": {
            "directory": str(previous.resolve()),
            "declaration_sha256": digest((previous / "declaration.json").read_bytes()),
            "result_sha256": digest((previous / "result.json").read_bytes()),
        },
        "implementation_sha256": current,
        "implementation_revision": receipt["implementation_delta"],
        "approved_implementation_delta": sorted(allowed),
        "reviewed_revision_receipt": str(revision_receipt.resolve()),
        "reviewed_revision_receipt_sha256": digest(revision_receipt.read_bytes()),
        "recovery_driver_sha256": digest(Path(__file__).read_bytes()),
        "started_at": now.isoformat(),
        "deadline": (now + timedelta(seconds=allowance)).isoformat()
        if amendment
        else prior["deadline"],
        "superseded_predecessor_deadline": prior["deadline"] if amendment else None,
        "deadline_amendment": amendment,
        "budget_seconds": allowance,
        "effective_remaining_allowance_seconds": allowance,
        "deadline_inherited": amendment is None,
        "new_1800_second_allotment": amendment is not None,
        "total_posthoc_cap": cap,
        "authorization": "thesis-subscription-campaign: reviewed continuation with a revision receipt",
    }
    write_new(destination / "declaration.json", declaration)
    return declaration


def recover_worker(destination: Path) -> dict:
    lock_host_network()
    declaration = json.loads((destination / "declaration.json").read_text("utf-8"))
    remaining(declaration["deadline"])
    if digest(Path(__file__).read_bytes()) != declaration["recovery_driver_sha256"]:
        raise ValueError("Recovery driver changed after declaration")
    primary = Path(declaration["primary_directory"])
    manifest = load_manifest(primary)
    parent = Path(declaration["parent_directory"])
    if snapshot(parent) != declaration["parent_artifacts_sha256"]:
        raise ValueError("Parent changed since the recovery declaration")
    if implementation_hashes() != declaration["implementation_sha256"]:
        raise ValueError("Implementation changed after recovery declaration")
    manager = SourceOnlyEvaluationDatasetManager(
        datasets_root=manifest["datasets_root"],
        external_datasets_root=manifest["external_datasets_root"],
    )
    if (
        manager.source_provenance(manifest["dataset"]).sha256
        != declaration["source"]["sha256"]
    ):
        raise ValueError("Recovery source hash differs")
    provider = AuditedSubscriptionMailbox(
        destination / "calls", declaration["deadline"]
    )
    runner = SubscriptionRunner(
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
        RecoveryRequest(
            run_id=declaration["child_id"],
            acknowledge_new_attempt=True,
            auto_diagnose=False,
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
        "primary_result_unchanged": True,
        "codex_turns": provider.calls,
        "actual_token_usage": "unknown",
        "external_api_calls": 0,
        "source_unchanged": manager.source_provenance(manifest["dataset"]).sha256
        == declaration["source"]["sha256"],
        "parent_artifacts_unchanged": snapshot(parent)
        == declaration["parent_artifacts_sha256"],
        "output_directory": str(parent.parent / state.run_id),
    }
    if state.ocel_quality_report:
        result["counts"] = {
            k: v
            for k, v in state.ocel_quality_report.counts.model_dump(mode="json").items()
            if k.startswith("total_")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--revision-receipt", type=Path)
    parser.add_argument("--depends-on", type=Path)
    parser.add_argument("--previous-attempt", type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if args.worker:
        try:
            result = recover_worker(destination)
        except Exception as exc:
            result = {
                "status": "recovery_harness_exception",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            (destination / "traceback.txt").write_text(traceback.format_exc(), "utf-8")
        write_new(destination / "worker_result.json", result)
        return
    declaration = (
        declare_descendant(
            args.previous_attempt.resolve(),
            destination,
            revision_receipt=args.revision_receipt,
        )
        if args.previous_attempt
        else declare_recovery(
            args.primary.resolve(),
            destination,
            revision_receipt=args.revision_receipt,
            depends_on=args.depends_on,
        )
    )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--primary",
        str(args.primary.resolve()),
        "--destination",
        str(destination),
        "--worker",
    ]
    with (
        (destination / "stdout.jsonl").open("x", encoding="utf-8") as stdout,
        (destination / "stderr.txt").open("x", encoding="utf-8") as stderr,
    ):
        process = subprocess.Popen(
            command, stdout=stdout, stderr=stderr, start_new_session=os.name != "nt"
        )
        try:
            process.wait(timeout=remaining(declaration["deadline"]))
            result = (
                json.loads((destination / "worker_result.json").read_text("utf-8"))
                if (destination / "worker_result.json").exists()
                else {
                    "status": "recovery_worker_failed",
                    "exit_code": process.returncode,
                }
            )
        except subprocess.TimeoutExpired:
            terminate_process_tree(process)
            result = {"status": "recovery_deadline_exhausted"}
    manifest = load_manifest(args.primary.resolve())
    now = datetime.now(UTC)
    result.update(
        finished_at=now.isoformat(),
        phase=declaration["phase"],
        primary_status=declaration["primary_result"]["status"],
        total_lineage_wall_seconds=(
            now - datetime.fromisoformat(manifest["started_at"])
        ).total_seconds(),
        parent_artifacts_unchanged=snapshot(Path(declaration["parent_directory"]))
        == declaration["parent_artifacts_sha256"],
    )
    write_new(destination / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
