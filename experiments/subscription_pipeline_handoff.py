"""Fail-closed transport reconstruction of an already declared native child.

Never changes the original attempt, source, responses or deadline. The ordinary
native runner is replayed in a byte-copied run tree; every saved request must
match exactly before its sealed answer can be replayed. A mismatch stops.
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
from experiments import subscription_pipeline_recovery as recovery  # noqa: E402
from experiments.subscription_pipeline import (  # noqa: E402
    AuditedSubscriptionMailbox,
    digest,
    implementation_hashes,
    remaining,
    terminate_process_tree,
    write_new,
)


def prepare(attempt: Path, destination: Path):
    attempt = attempt.resolve()
    destination = destination.resolve()
    declaration = json.loads((attempt / "declaration.json").read_text("utf-8"))
    remaining(declaration["deadline"])
    if implementation_hashes() != declaration["implementation_sha256"]:
        raise ValueError("Frozen implementation changed")
    if (
        digest(Path(recovery.__file__).read_bytes())
        != declaration["recovery_driver_sha256"]
    ):
        raise ValueError("Frozen recovery driver changed")
    original_parent = Path(declaration["parent_directory"])
    if recovery.snapshot(original_parent) != declaration["parent_artifacts_sha256"]:
        raise ValueError("Immutable original parent changed")
    destination.relative_to(ROOT.resolve())
    if destination.is_relative_to(attempt) or destination.is_relative_to(
        original_parent.parent
    ):
        raise ValueError("Transport segment must be outside immutable original trees")
    original_snapshot = recovery.snapshot(attempt)
    original_run_snapshot = recovery.snapshot(
        original_parent.parent / declaration["child_id"]
    )
    destination.mkdir(parents=True, exist_ok=False)
    runs = destination / "runs"
    runs.mkdir()
    # Complete ancestor/linked artifact chain, but reconstruct the SAME child ID
    # into an absent directory. The previous physical child stays untouched.
    for folder in original_parent.parent.iterdir():
        if folder.is_dir() and folder.name != declaration["child_id"]:
            shutil.copytree(folder, runs / folder.name)
    if (attempt / "calls").exists():
        shutil.copytree(attempt / "calls", destination / "calls")
    copied_parent = runs / declaration["parent_id"]
    if recovery.snapshot(copied_parent) != declaration["parent_artifacts_sha256"]:
        raise ValueError("Parent copy differs")
    record = {
        "kind": "transport_reconstruction_same_logical_child",
        "new_independent_attempt": False,
        "new_native_child": False,
        "original_attempt": str(attempt),
        "original_attempt_snapshot": original_snapshot,
        "original_child_snapshot": original_run_snapshot,
        "original_run_directory": str(original_parent.parent / declaration["child_id"]),
        "original_declaration_sha256": digest(
            (attempt / "declaration.json").read_bytes()
        ),
        "parent_copy": str(copied_parent),
        "child_id": declaration["child_id"],
        "deadline": declaration["deadline"],
        "created_at": datetime.now(UTC).isoformat(),
        "request_replay": "strict byte equality; mismatch aborts; never substitute semantic answers",
        "actual_token_usage": "unknown",
        "external_api_calls": 0,
    }
    write_new(destination / "transport_reconstruction.json", record)
    replacement = {
        **declaration,
        "parent_directory": str(copied_parent),
        "phase": "transport_reconstruction_same_logical_child",
        "transport_reconstruction_receipt": str(
            destination / "transport_reconstruction.json"
        ),
    }
    write_new(destination / "declaration.json", replacement)
    assert recovery.snapshot(attempt) == original_snapshot
    assert (
        recovery.snapshot(original_parent.parent / declaration["child_id"])
        == original_run_snapshot
    )
    return record


def install_exception_trace(destination: Path):
    """Record the native exception before its normal terminal-state handler."""
    from app.workflow.runner import WorkflowRunner

    original = WorkflowRunner._continue_run_after_process_selection

    def traced(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except Exception as exc:
            state = kwargs.get("state")
            record = {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "filename": str(getattr(exc, "filename", "")),
                "filename_length": len(str(getattr(exc, "filename", ""))),
                "errno": getattr(exc, "errno", None),
                "winerror": getattr(exc, "winerror", None),
                "child_id": getattr(state, "run_id", None),
                "stage": getattr(state, "current_step", None),
                "traceback": traceback.format_exc(),
            }
            (destination / "native_runner_exception.json").write_text(
                json.dumps(record, indent=2), "utf-8"
            )
            raise

    WorkflowRunner._continue_run_after_process_selection = traced
    return original


def worker(destination: Path, replay_only: bool = False):
    # Optional diagnostic mode can consume ONLY existing sealed replies. It must
    # fail before a new subscription request; no model calls occur in this host.
    if replay_only:

        class ExistingOnly(AuditedSubscriptionMailbox):
            def generate(self, request):
                path = self.directory / f"call_{self.calls + 1:02d}"
                if not (path / "ready.json").exists():
                    raise RuntimeError(
                        "REPLAY_ONLY_BOUNDARY: no further sealed response"
                    )
                return super().generate(request)

        recovery.AuditedSubscriptionMailbox = ExistingOnly
    from app.workflow.runner import WorkflowRunner

    original_continue = install_exception_trace(destination)
    try:
        result = recovery.recover_worker(destination)
    finally:
        WorkflowRunner._continue_run_after_process_selection = original_continue
    record = json.loads(
        (destination / "transport_reconstruction.json").read_text("utf-8")
    )
    if (
        recovery.snapshot(Path(record["original_attempt"]))
        != record["original_attempt_snapshot"]
    ):
        raise ValueError("Original attempt changed during reconstruction")
    if (
        recovery.snapshot(Path(record["original_run_directory"]))
        != record["original_child_snapshot"]
    ):
        raise ValueError("Original child changed during reconstruction")
    result["same_logical_child_reconstruction"] = True
    result["original_artifacts_unchanged"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if args.prepare:
        record = prepare(args.attempt, destination)
        print(
            json.dumps(
                {
                    "prepared": str(destination),
                    "child_id": record["child_id"],
                    "deadline": record["deadline"],
                    "new_native_child": False,
                }
            ),
            flush=True,
        )
        return
    if args.worker:
        try:
            result = worker(destination, args.replay_only)
        except Exception as exc:
            result = {
                "status": "transport_reconstruction_failed_closed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            (destination / "traceback.txt").write_text(traceback.format_exc(), "utf-8")
        write_new(destination / "worker_result.json", result)
        return
    declaration = json.loads((destination / "declaration.json").read_text("utf-8"))
    remaining(declaration["deadline"])
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--destination",
        str(destination),
        "--worker",
    ]
    if args.replay_only:
        command.append("--replay-only")
    with (
        (destination / "stdout.jsonl").open("x", encoding="utf-8") as stdout,
        (destination / "stderr.txt").open("x", encoding="utf-8") as stderr,
    ):
        process = subprocess.Popen(
            command, stdout=stdout, stderr=stderr, start_new_session=os.name != "nt"
        )
        try:
            timeout = max(
                0,
                (
                    datetime.fromisoformat(declaration["deadline"]) - datetime.now(UTC)
                ).total_seconds(),
            )
            process.wait(timeout=timeout)
            result = (
                json.loads((destination / "worker_result.json").read_text("utf-8"))
                if (destination / "worker_result.json").exists()
                else {
                    "status": "transport_reconstruction_process_failed",
                    "exit_code": process.returncode,
                }
            )
        except subprocess.TimeoutExpired:
            terminate_process_tree(process)
            result = {"status": "transport_reconstruction_deadline_exhausted"}
    result.update(
        deadline=declaration["deadline"],
        child_id=declaration["child_id"],
        finished_at=datetime.now(UTC).isoformat(),
        new_independent_attempt=False,
    )
    write_new(destination / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
