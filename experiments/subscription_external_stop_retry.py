"""Record a proven external harness stop; retry one unchanged native admission."""

from __future__ import annotations

import argparse
import ast
import ctypes
import json
import os
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from experiments import subscription_pipeline_recovery as native  # noqa: E402
from experiments import subscription_result_first_recovery as result_first  # noqa: E402
from experiments.subscription_pipeline import (  # noqa: E402
    digest,
    implementation_hashes,
    load_manifest,
    lock_host_network,
    write_new,
)
from experiments.subscription_time_goal import time_accounting  # noqa: E402

TEST_FILE = ROOT / "backend/tests/test_subscription_external_stop_retry.py"
ACTION = "external_harness_deadline"


def read(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def pid_alive(pid: int) -> bool:
    """Read process liveness without signals or terminating any process."""
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        if not handle:
            if ctypes.get_last_error() == 87:  # nonexistent process
                return False
            raise ValueError("Cannot verify stopped host PID")
        try:
            status = kernel.WaitForSingleObject(handle, 0)
            if status not in {0, 258}:
                raise ValueError("Cannot verify stopped host PID")
            return status == 258
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError as exc:
        raise ValueError("Cannot verify stopped host PID") from exc


def filtered_inventory(filters: dict) -> dict:
    """Fresh read-only Win32 query; never return unrelated command lines."""
    if os.name != "nt":
        raise ValueError("PID-unavailable proof requires a fresh Win32_Process query")

    def quote(value):
        return "'" + value.replace("'", "''") + "'"

    script_name = quote(filters["script"].lower())
    slot = quote(filters["slot"])
    segment = quote(filters["worker_segment"].replace("\\", "/").lower())
    script = (
        "$ErrorActionPreference='Stop'; "
        f"$scriptName={script_name}; $slot={slot}; $segment={segment}; "
        "$found=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | "
        "Where-Object { $c=([string]$_.CommandLine).Replace('\\','/').ToLowerInvariant(); "
        "$c.Contains($scriptName) -and "
        "(($c -match ('--slot\\s+[\"'']?' + [regex]::Escape($slot) + '(?:[\"'']|\\s|$)')) "
        "-or $c.Contains($segment)) } | Select-Object ProcessId,Name); "
        "[Console]::Out.Write((ConvertTo-Json -InputObject $found -Compress))"
    )
    query = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        check=False,
    )
    if query.returncode:
        raise ValueError("Filtered Win32_Process inventory failed")
    matches = json.loads(query.stdout)
    if not isinstance(matches, list):
        raise ValueError("Invalid filtered Win32_Process inventory")
    return {
        "observed_at": datetime.now(UTC).isoformat(),
        "command_filters": filters,
        "matches": matches,
    }


def verify_unrecorded_pid(receipt: dict, manifest: dict, outcome: dict) -> dict:
    """Bind historical termination ordering and a bounded command inventory."""
    if (
        receipt.get("host_pid") is not None
        or receipt.get("pid_unavailable") is not True
    ):
        raise ValueError("Original unrecorded PID must be explicitly unavailable")
    harness = Path(receipt["original_harness_path"])
    original_hash = manifest["implementation_sha256"][
        "experiments/subscription_pipeline.py"
    ]
    if (
        receipt.get("original_harness_sha256") != original_hash
        or digest(harness.read_bytes()) != original_hash
    ):
        raise ValueError("Original timeout harness hash differs from primary admission")
    tree = ast.parse(harness.read_text("utf-8"))
    expected = (
        ast.parse(
            "try:\n pass\nexcept subprocess.TimeoutExpired:\n"
            " terminate_process_tree(process)\n result = {'status': 'attempt_deadline_exhausted'}\n"
        )
        .body[0]
        .handlers[0]
    )
    handlers = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler)
        and ast.dump(node, include_attributes=False)
        == ast.dump(expected, include_attributes=False)
    ]
    termination = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "terminate_process_tree"
        ),
        None,
    )
    expected_wait = ast.parse("process.wait(timeout=10)").body[0]
    main = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        ),
        None,
    )
    writes = [
        node
        for node in (main.body if main else [])
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "atomic_write_text"
        and "result.json" in ast.unparse(node.value.args[0])
    ]
    if (
        len(handlers) != 1
        or not termination
        or not termination.body
        or ast.dump(termination.body[-1], include_attributes=False)
        != ast.dump(expected_wait, include_attributes=False)
        or not any(node.lineno > handlers[0].end_lineno for node in writes)
    ):
        raise ValueError(
            "Original harness does not prove termination before timeout result"
        )
    filters = {
        "script": "subscription_pipeline.py",
        "slot": manifest["slot"],
        "worker_segment": str(Path(outcome["last_segment"]).resolve()),
    }
    if receipt.get("command_filters") != filters:
        raise ValueError("Root inventory command filters differ from original attempt")
    transcript = Path(receipt["query_transcript_path"])
    if digest(transcript.read_bytes()) != receipt.get("query_transcript_sha256"):
        raise ValueError("Root inventory transcript hash changed")
    recorded = read(transcript)
    if (
        recorded.get("command_filters") != filters
        or recorded.get("matches") != []
        or recorded.get("observed_at") != receipt["observed_at"]
    ):
        raise ValueError("Root inventory must record no matching live host")
    observed = datetime.fromisoformat(receipt["observed_at"])
    age = (datetime.now(UTC) - observed).total_seconds()
    if not observed.tzinfo or not 0 <= age <= 600:
        raise ValueError("Root process inventory must be fresh within ten minutes")
    fresh = filtered_inventory(filters)
    if fresh["matches"]:
        raise ValueError("Matching original pipeline host is still live")
    return fresh


def validate(
    admission: Path, receipt_path: Path, *, require_prechild_failure: bool = True
) -> tuple[dict, dict]:
    """Read immutable proof only; no database reads or state edits."""
    declaration = read(admission / "declaration.json")
    primary = Path(declaration["primary_directory"])
    manifest = load_manifest(primary)
    outcome_bytes = (primary / "result.json").read_bytes()
    outcome = json.loads(outcome_bytes)
    if (
        outcome.get("status") != "attempt_deadline_exhausted"
        or outcome != declaration["primary_result"]
        or digest(outcome_bytes) != declaration["primary_result_sha256"]
    ):
        raise ValueError("Immutable primary must prove external harness deadline stop")
    if (
        digest((primary / "manifest.json").read_bytes())
        != declaration["primary_manifest_sha256"]
        or digest((primary / "config.yaml").read_bytes())
        != declaration["config_sha256"]
        or declaration["config_sha256"] != manifest["config_sha256"]
    ):
        raise ValueError("Primary admission/config hash changed")
    if (
        declaration["implementation_sha256"] != implementation_hashes()
        or declaration["recovery_driver_sha256"]
        != digest(Path(native.__file__).read_bytes())
        or declaration["supervisor_sha256"]
        != digest(Path(result_first.__file__).read_bytes())
    ):
        raise ValueError("Current implementation hash changed")
    reviewed = Path(declaration["reviewed_revision_receipt"])
    if (
        digest(reviewed.read_bytes()) != declaration["reviewed_revision_receipt_sha256"]
        or result_first.reviewed_hashes(manifest, reviewed)[0]
        != declaration["reviewed_implementation_sha256"]
    ):
        raise ValueError("Reviewed implementation hash changed")
    parent = Path(declaration["parent_directory"])
    state = read(parent / "workflow_state.json")
    if (
        state.get("status") != "running"
        or state.get("recovery_depth", 0) != 0
        or declaration["native_depth"] != 1
        or declaration.get("depends_on_attempt")
        or state.get("run_id") != declaration["parent_id"]
        or declaration["parent_id"] != manifest["request"]["run_id"]
        or not state.get("process_selection")
    ):
        raise ValueError("Only the stopped original running checkpoint is eligible")
    if (
        declaration["source"] != manifest["source"]
        or (state.get("dataset_provenance") or {}).get("sha256")
        != manifest["source"]["sha256"]
    ):
        raise ValueError("Source provenance changed")
    if native.snapshot(parent) != declaration["parent_artifacts_sha256"] or any(
        native.snapshot(Path(path)) != hashes
        for path, hashes in declaration["original_run_chain"].items()
    ):
        raise ValueError("Parent/original snapshots changed")
    if (
        declaration["deadline"] is not None
        or declaration.get("auto_diagnose")
        or declaration.get("diagnose_saved_draft")
        or declaration.get("feedback")
        or declaration.get("proposal") is not None
        or declaration.get("a1_resampling")
    ):
        raise ValueError("Only the unchanged ordinary soft-time admission is eligible")
    if any((admission / "calls").rglob("*")):
        raise ValueError("Admission already contains model calls")
    if (parent.parent / declaration["child_id"]).exists():
        raise ValueError("Native child already exists")
    for saved in parent.parent.glob("*/workflow_state.json"):
        if read(saved).get("recovery_parent_run_id") == declaration["parent_id"]:
            raise ValueError("Native sibling already exists")
    receipt = read(receipt_path)
    expected = {
        "approved": True,
        "tests_passed": True,
        "host_terminated": True,
        "action": ACTION,
        "mode": "transport_retry" if require_prechild_failure else "first_admission",
        "primary_directory": str(primary.resolve()),
        "primary_result_sha256": digest(outcome_bytes),
        "admission_directory": str(admission.resolve()),
        "admission_declaration_sha256": digest(
            (admission / "declaration.json").read_bytes()
        ),
        "helper_sha256": digest(Path(__file__).read_bytes()),
        "tests_sha256": digest(TEST_FILE.read_bytes()),
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Exact root-reviewed external stop receipt is required")
    if (
        not receipt.get("observed_at")
        or not datetime.fromisoformat(receipt["observed_at"]).tzinfo
    ):
        raise ValueError("Observed stop timestamp with timezone is required")
    if receipt.get("host_pid") is None:
        receipt = {
            **receipt,
            "fresh_filtered_inventory": verify_unrecorded_pid(
                receipt, manifest, outcome
            ),
        }
    else:
        if type(receipt["host_pid"]) is not int or receipt["host_pid"] <= 0:
            raise ValueError("Observed terminated host PID is required")
        if pid_alive(receipt["host_pid"]):
            raise ValueError("Host PID is still live")
    if require_prechild_failure:
        for name in ("result.json", "worker_result.json"):
            failed = read(admission / name)
            if (
                failed.get("status") != "recovery_harness_exception"
                or failed.get("error_type") != "WorkflowConfigurationError"
                or failed.get("error") != "Recovery requires a stopped run."
            ):
                raise ValueError(
                    "Retry requires the exact pre-child stopped-run refusal"
                )
        if receipt.get("prechild_result_sha256") != digest(
            (admission / "result.json").read_bytes()
        ):
            raise ValueError("Pre-child failure result hash changed")
    elif (admission / "result.json").exists() or (
        admission / "worker_result.json"
    ).exists():
        raise ValueError("First admission helper requires no prior execution result")
    return declaration, receipt


def record_external_stop(
    admission: Path, receipt_path: Path, *, require_prechild_failure: bool = True
) -> Path:
    """Reusable first-admission helper; append a truthful native job receipt only."""
    declaration, receipt = validate(
        admission, receipt_path, require_prechild_failure=require_prechild_failure
    )
    runtime = Path(declaration["parent_directory"]).parent
    expected_root = (ROOT / "outputs").resolve()
    if expected_root not in runtime.resolve().parents:
        raise ValueError("Copied runtime must be under repository outputs")
    job_id = digest(
        (
            declaration["parent_id"] + declaration["primary_result_sha256"] + ACTION
        ).encode()
    )[:32]
    path = runtime / ".jobs" / f"{job_id}.json"
    if path.exists():
        raise ValueError("External stop receipt already exists; no duplicate retry")
    for existing in (runtime / ".jobs").glob("*.json"):
        if read(existing).get("run_id") == declaration["parent_id"]:
            raise ValueError("Parent already has a job receipt; inspect it first")
    record = {
        "job_id": job_id,
        "run_id": declaration["parent_id"],
        "action": ACTION,
        "status": "interrupted",
        "instance": "external-harness-stop:"
        + declaration["primary_result_sha256"][:24],
        "root": str(runtime.resolve()),
        "submitted_at": datetime.now(UTC).isoformat(),
        "observed_at": receipt["observed_at"],
        "host_pid": receipt["host_pid"],
        "pid_unavailable": receipt.get("pid_unavailable", False),
        "fresh_filtered_inventory": receipt.get("fresh_filtered_inventory"),
        "proof_scope": "immutable timeout result and reviewed stop proof; filtered command inventory is not global OS isolation",
        "primary_result_sha256": declaration["primary_result_sha256"],
        "root_receipt_sha256": digest(receipt_path.read_bytes()),
        "request": {
            "primary_directory": declaration["primary_directory"],
            "logical_admission": str(admission.resolve()),
            "child_id": declaration["child_id"],
        },
        "error": "External synchronous harness stopped this host at its wall deadline; provider outcome is not asserted.",
    }
    write_new(path, record)
    return path


def retry_worker(transport: Path) -> dict:
    lock_host_network()
    try:
        link = read(transport / "transport_link.json")
        admission, receipt = (
            Path(link["admission_directory"]),
            Path(link["root_receipt"]),
        )
        if digest(receipt.read_bytes()) != link["root_receipt_sha256"]:
            raise ValueError("Root stop receipt changed")
        declaration, _ = validate(admission, receipt)
        if (transport / "declaration.json").read_bytes() != (
            admission / "declaration.json"
        ).read_bytes():
            raise ValueError("Transport declaration differs from logical admission")
        job = Path(link["external_stop_job"])
        if digest(job.read_bytes()) != link["external_stop_job_sha256"]:
            raise ValueError("External stop job receipt changed")
        result = native.recover_worker(transport)
    except Exception as exc:
        result = {
            "status": "recovery_harness_exception",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        (transport / "traceback.txt").write_text(traceback.format_exc(), "utf-8")
    write_new(transport / "worker_result.json", result)
    return result


def retry(admission: Path, transport: Path, receipt: Path) -> dict:
    declaration, _ = validate(admission, receipt)
    protected = [
        admission,
        Path(declaration["primary_directory"]),
        Path(declaration["parent_directory"]).parent,
        *(Path(path) for path in declaration["original_run_chain"]),
    ]
    if any(
        transport.resolve() == path.resolve()
        or path.resolve() in transport.resolve().parents
        for path in protected
    ):
        raise ValueError(
            "Transport directory must be separate from admission/run trees"
        )
    transport.mkdir(parents=True, exist_ok=False)
    job = record_external_stop(admission, receipt)
    (transport / "declaration.json").write_bytes(
        (admission / "declaration.json").read_bytes()
    )
    started = datetime.now(UTC).isoformat()
    write_new(
        transport / "transport_link.json",
        {
            "admission_directory": str(admission.resolve()),
            "child_id": declaration["child_id"],
            "new_logical_attempt": False,
            "root_receipt": str(receipt.resolve()),
            "root_receipt_sha256": digest(receipt.read_bytes()),
            "external_stop_job": str(job.resolve()),
            "external_stop_job_sha256": digest(job.read_bytes()),
            "execution_started_at": started,
        },
    )
    lock_host_network()
    with (
        (transport / "stdout.jsonl").open("x", encoding="utf-8") as stdout,
        (transport / "stderr.txt").open("x", encoding="utf-8") as stderr,
    ):
        process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--transport-directory",
                str(transport.resolve()),
            ],
            stdout=stdout,
            stderr=stderr,
        )
        process.wait()  # No wall-time abort.
    result = (
        read(transport / "worker_result.json")
        if (transport / "worker_result.json").exists()
        else {"status": "recovery_worker_failed", "exit_code": process.returncode}
    )
    finished = datetime.now(UTC).isoformat()
    result.update(
        logical_admission=str(admission.resolve()),
        child_id=declaration["child_id"],
        new_logical_attempt=False,
        external_stop_job=str(job.resolve()),
        finished_at=finished,
        time_accounting=time_accounting(declaration["time_goal_started_at"], finished),
        execution_time_accounting=time_accounting(started, finished),
        actual_token_usage="unknown",
        actual_cost="unknown",
    )
    write_new(transport / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--transport-directory", type=Path, required=True)
    parser.add_argument("--root-stop-receipt", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        retry_worker(args.transport_directory.resolve())
    elif not args.admission or not args.root_stop_receipt:
        parser.error("--admission and --root-stop-receipt are required")
    else:
        print(
            json.dumps(
                retry(
                    args.admission.resolve(),
                    args.transport_directory.resolve(),
                    args.root_stop_receipt.resolve(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
