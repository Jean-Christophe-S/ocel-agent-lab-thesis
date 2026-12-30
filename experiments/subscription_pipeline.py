"""Source-only ordinary pipeline with audited subscription mailbox transport.

Preparation/import never invokes inference. Execution requires a separately saved
successful runtime preflight. Each mailbox request needs a fresh, request-only
Codex context; the host denies network access and never calls an API provider.
Continuation reconstructs exact requests in a new output segment, preserving all
previous artifacts. It is explicitly not native workflow recovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from app.domain.extraction_input import ExtractionInputContext  # noqa: E402
from app.llm.types import LLMResponse  # noqa: E402
from app.workflow.schemas import WorkflowRunRequest  # noqa: E402
from experiments.codex_subscription_smoke import SubscriptionRunner  # noqa: E402
from experiments.evaluation.run_budget import RunBudget  # noqa: E402
from experiments.evaluation.source_context import (  # noqa: E402
    SourceOnlyEvaluationDatasetManager,
)
from experiments.run_readiness_attempt import execute_attempt  # noqa: E402
from experiments.subscription_time_goal import time_accounting, time_goal  # noqa: E402

MODEL = "gpt-6.1-sol"
EFFORT = "medium"
BUDGET_SECONDS = 1800
SLOTS = {
    "ff1": "forgeflow",
    "ff2": "forgeflow",
    "tv1": "trialversion",
    "tv2": "trialversion",
    "pc1": "procurechange",
    "pc2": "procurechange",
    "openf1": "openf1",
    "councilmatic": "councilmatic",
}


def prepare_sources(
    destination: Path,
    external_root: Path,
    *,
    openf1_source: Path,
    councilmatic_source: Path,
) -> dict:
    """Create minimal isolated registrations and source-hash plan, offline.

    This reserves no attempts and starts no deadline or inference. Case sources
    are copied unchanged; benchmark files stay in their original external root.
    The caller explicitly chooses raw or typed OpenF1 acquisition before calling.
    """
    destination.mkdir(parents=True, exist_ok=False)
    registrations = destination / "datasets"
    registrations.mkdir()
    case_sources = {
        "openf1_abu_dhabi_2025": openf1_source,
        "chicago_council_200": councilmatic_source,
    }
    dataset_ids = {
        **SLOTS,
        "openf1": "openf1_abu_dhabi_2025",
        "councilmatic": "chicago_council_200",
    }
    for dataset in dict.fromkeys(dataset_ids.values()):
        folder = registrations / dataset
        folder.mkdir()
        registration = {
            "id": dataset,
            "name": "Relational source database",
            "description": "SQLite source snapshot",
            "database": "source.sqlite",
            "source_type": "sqlite",
        }
        if dataset in case_sources:
            source = case_sources[dataset]
            shutil.copyfile(source, folder / "source.sqlite")
            if digest(source.read_bytes()) != digest(
                (folder / "source.sqlite").read_bytes()
            ):
                raise ValueError("Case source copy digest mismatch")
        else:
            registration["relative_source_path"] = f"{dataset}/source.sqlite"
        (folder / "dataset.yaml").write_text(yaml.safe_dump(registration), "utf-8")
    manager = SourceOnlyEvaluationDatasetManager(
        datasets_root=registrations, external_datasets_root=external_root
    )
    plan = {
        "inference_calls": 0,
        "attempts_reserved": 0,
        "datasets_root": str(registrations.resolve()),
        "external_datasets_root": str(external_root.resolve()),
        "case_original_sources": {k: str(v.resolve()) for k, v in case_sources.items()},
        "slots": {
            slot: {
                "dataset": dataset,
                "source": manager.source_provenance(dataset).model_dump(mode="json"),
            }
            for slot, dataset in dataset_ids.items()
        },
    }
    write_new(destination / "source_plan.json", plan)
    return plan


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def load_manifest(directory: Path) -> dict:
    """Apply an explicitly linked pre-inference transport-only correction."""
    original = (directory / "manifest.json").read_bytes()
    manifest = json.loads(original)
    correction = directory / "transport_revision.json"
    if correction.exists():
        revision = json.loads(correction.read_text("utf-8"))
        if revision["original_manifest_sha256"] != digest(original):
            raise ValueError(
                "Transport correction belongs to another immutable admission"
            )
        manifest = {
            **manifest,
            "config_sha256": revision["config_sha256"],
            "implementation_sha256": revision["implementation_sha256"],
        }
    return manifest


def declare_preinference_newline_correction(directory: Path) -> None:
    """Retain the failed initial admission while fixing Windows newline hashing."""
    original = (directory / "manifest.json").read_bytes()
    manifest = json.loads(original)
    config = (directory / "config.yaml").read_bytes()
    if list((directory / "calls").glob("call_*/request.json")):
        raise ValueError("Pre-inference correction is forbidden after a request exists")
    if digest(config.replace(b"\r\n", b"\n")) != manifest["config_sha256"]:
        raise ValueError(
            "Correction only permits LF/CRLF encoding, never semantic changes"
        )
    current = implementation_hashes()
    changed = {
        key
        for key in current
        if current[key] != manifest["implementation_sha256"].get(key)
    }
    if changed - {"experiments/subscription_pipeline.py"}:
        raise ValueError("Only transport-driver code may change in this correction")
    write_new(
        directory / "transport_revision.json",
        {
            "original_manifest_sha256": digest(original),
            "original_config_sha256": manifest["config_sha256"],
            "config_sha256": digest(config),
            "implementation_sha256": current,
            "reason": "Windows CRLF config serialization differs from pre-write LF digest; transport hashes saved bytes now",
            "inference_requests_before_correction": 0,
            "new_admission": False,
            "semantic_config_changes": False,
            "at": datetime.now(UTC).isoformat(),
        },
    )


def release_response(call: Path, agent_id: str, spawn_args: dict) -> None:
    """Seal the worker's existing bytes, without rewriting its semantic answer.

    Supply the actual spawn result ID and actual arguments from the successful
    built-in runtime call. These are provenance assertions, not OS isolation.
    """
    expected = {"fork_turns": "none", "model": MODEL, "reasoning_effort": EFFORT}
    if not agent_id or any(spawn_args.get(k) != v for k, v in expected.items()):
        raise ValueError("Actual fresh GPT-6.1 Sol medium spawn evidence is required")
    request = (call / "request.json").read_bytes()
    response = (call / "response.txt").read_bytes()
    write_new(
        call / "ready.json",
        {
            **expected,
            "agent_id": agent_id,
            "spawn_args": spawn_args,
            "request_sha256": digest(request),
            "response_sha256": digest(response),
            "request_response_only_instructions": True,
            "external_api_calls": 0,
            "isolation": "instruction_scoped_shared_filesystem",
            "file_io_tool_actions": None,
            "released_at": datetime.now(UTC).isoformat(),
        },
    )


def remaining(deadline: str | None) -> float:
    if deadline is None:
        # Explicit result-first executions have a reporting goal, not a wall
        # abort. Query, evidence, stage and native recovery caps remain intact.
        return float("inf")
    seconds = (datetime.fromisoformat(deadline) - datetime.now(UTC)).total_seconds()
    if seconds <= 0:
        raise TimeoutError("Cumulative 1800-second attempt deadline exhausted")
    return seconds


def deny_network(*args, **kwargs):
    raise RuntimeError("Pipeline host network forbidden; subscription mailbox only")


def lock_host_network() -> None:
    for key in list(os.environ):
        if any(part in key.upper() for part in ("API_KEY", "API_TOKEN")):
            os.environ.pop(key, None)
    os.environ.pop("SSLKEYLOGFILE", None)
    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.create_connection = deny_network


class AuditedSubscriptionMailbox:
    """Reuse only byte-identical accepted envelopes; reject changed inputs.

    The responder writes response.txt first, then exclusively creates ready.json.
    Isolation is supplied by the external runtime and its checked preflight;
    mailbox metadata alone does not prove a filesystem sandbox.
    """

    provider_name = "codex_subscription_mailbox"
    model = MODEL
    temperature = None
    max_tokens = 128000

    def __init__(self, directory: Path, deadline: str | None, *, max_calls: int = 40):
        self.directory = directory
        self.deadline = deadline
        self.max_calls = max_calls
        self.calls = 0
        self.agent_ids: set[str] = set()

    def generate(self, request):
        remaining(self.deadline)
        if self.calls >= self.max_calls:
            raise RuntimeError("Forty subscription calls per attempt exhausted")
        self.calls += 1
        call = self.directory / f"call_{self.calls:02}"
        envelope = json.dumps(asdict(request), ensure_ascii=False).encode("utf-8")
        saved = call / "request.json"
        replay = saved.exists()
        if replay:
            if saved.read_bytes() != envelope:
                raise RuntimeError(f"Exact-request continuation mismatch: {call}")
        else:
            call.mkdir(parents=True, exist_ok=False)
            with saved.open("xb") as stream:
                stream.write(envelope)
            write_new(
                call / "requirements.json",
                {
                    "model": MODEL,
                    "reasoning_effort": EFFORT,
                    "fork_turns": "none",
                    "request_sha256": digest(envelope),
                    "deadline": self.deadline,
                    "context": "only request.system_prompt and request.prompt",
                    "request_response_only_instructions": True,
                    "isolation": "instruction_scoped_shared_filesystem",
                    "external_api_calls": 0,
                },
            )
        print(json.dumps({"awaiting": str(call), "replay": replay}), flush=True)
        while not (call / "ready.json").exists():
            time.sleep(min(0.25, remaining(self.deadline)))
        remaining(self.deadline)
        audit = json.loads((call / "ready.json").read_text("utf-8"))
        content_bytes = (call / "response.txt").read_bytes()
        expected = {
            "model": MODEL,
            "reasoning_effort": EFFORT,
            "fork_turns": "none",
            "request_sha256": digest(envelope),
            "response_sha256": digest(content_bytes),
            "external_api_calls": 0,
            "request_response_only_instructions": True,
            "isolation": "instruction_scoped_shared_filesystem",
        }
        if any(audit.get(k) != v for k, v in expected.items()) or not audit.get(
            "agent_id"
        ):
            raise RuntimeError(
                "Subscription response identity/model/effort/digest mismatch"
            )
        selection = {"fork_turns": "none", "model": MODEL, "reasoning_effort": EFFORT}
        if any(audit.get("spawn_args", {}).get(k) != v for k, v in selection.items()):
            raise RuntimeError("Actual fresh worker spawn selection missing")
        if audit["agent_id"] in self.agent_ids:
            raise RuntimeError(
                "Each subscription request requires a fresh agent identity"
            )
        self.agent_ids.add(audit["agent_id"])
        accepted = call / "accepted.json"
        if accepted.exists():
            if json.loads(accepted.read_text("utf-8")) != audit:
                raise RuntimeError("Previously accepted subscription audit changed")
        else:
            write_new(accepted, audit)
        return LLMResponse(
            content=content_bytes.decode("utf-8"),
            raw_response={"subscription_transport": audit},
            requested_model=MODEL,
            model_provider=self.provider_name,
            response_id=audit["agent_id"],
            cost_source="unavailable",
        )


def implementation_hashes() -> dict:
    files = [
        p
        for folder, pattern in (("backend/app", "*.py"), ("prompts", "*.md"))
        for p in (ROOT / folder).rglob(pattern)
    ]
    files.extend(
        [
            Path(__file__),
            ROOT / "experiments/codex_subscription_smoke.py",
            ROOT / "experiments/run_readiness_attempt.py",
            ROOT / "experiments/evaluation/source_context.py",
        ]
    )
    return {
        p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sorted(files)
    }


def validate_preflight(path: Path) -> dict:
    record = json.loads(path.read_text("utf-8"))
    expected = {
        "passed": True,
        "model": MODEL,
        "reasoning_effort": EFFORT,
        "fresh_context": True,
        "request_response_only_instructions": True,
        "external_api_calls": 0,
        "isolation": "instruction_scoped_shared_filesystem",
        "subscription_auth": True,
    }
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "Successful exact-model subscription/isolation preflight required"
        )
    return record


def worker(directory: Path, segment: Path) -> dict:
    lock_host_network()
    manifest = load_manifest(directory)
    remaining(manifest["deadline"])
    if digest((directory / "config.yaml").read_bytes()) != manifest["config_sha256"]:
        raise ValueError("Saved configuration changed")
    if manifest["implementation_sha256"] != implementation_hashes():
        raise ValueError("Implementation changed; continuation refused")
    manager = SourceOnlyEvaluationDatasetManager(
        datasets_root=manifest["datasets_root"],
        external_datasets_root=manifest["external_datasets_root"],
    )
    if (
        manager.source_provenance(manifest["dataset"]).sha256
        != manifest["source"]["sha256"]
    ):
        raise ValueError("Source changed; continuation refused")
    provider = AuditedSubscriptionMailbox(directory / "calls", manifest["deadline"])
    runner = SubscriptionRunner(
        dataset_manager=manager,
        config_path=directory / "config.yaml",
        output_root=segment / "runs",
        llm_provider=provider,
    )
    request = WorkflowRunRequest.model_validate(manifest["request"])
    state = execute_attempt(runner, request, selection=manifest["selection"])
    result = {
        "status": state.status,
        "current_step": state.current_step,
        "failure_reason": state.failure_reason,
        "codex_turns": provider.calls,
        "output_directory": str(segment / "runs" / request.run_id),
        "total_tokens": state.total_tokens,
        "external_api_calls": 0,
        "source_unchanged": manager.source_provenance(manifest["dataset"]).sha256
        == manifest["source"]["sha256"],
        "actual_token_usage": "unknown",
        "time_accounting": time_accounting(manifest["started_at"]),
    }
    if state.ocel_quality_report:
        result["counts"] = {
            k: v
            for k, v in state.ocel_quality_report.counts.model_dump(mode="json").items()
            if k.startswith("total_")
        }
    return result


def terminate_process_tree(process) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        import signal

        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--slot", choices=tuple(SLOTS), required=True)
    parser.add_argument("--dataset", help="Registered case-study ID override")
    parser.add_argument("--datasets-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--external-datasets-root", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--continue", dest="continuation", action="store_true")
    parser.add_argument("--soft-wall-time", action="store_true",
                        help="Report a 30-minute goal; continue rather than discard a late result")
    parser.add_argument("--worker-segment", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = args.campaign.resolve() / args.slot
    if args.worker_segment:
        try:
            result = worker(directory, args.worker_segment)
        except Exception as exc:
            result = {
                "status": "harness_exception",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            (args.worker_segment / "traceback.txt").write_text(
                traceback.format_exc(), "utf-8"
            )
        write_new(args.worker_segment / "result.json", result)
        return
    if not args.preflight:
        parser.error(
            "--preflight is required; this driver does not run preflight inference"
        )
    preflight = validate_preflight(args.preflight)
    if not args.continuation:
        lock_host_network()
        dataset = args.dataset or SLOTS[args.slot]
        if args.slot not in {"openf1", "councilmatic"} and dataset != SLOTS[args.slot]:
            raise ValueError("Benchmark slots cannot be reassigned to another dataset")
        manager = SourceOnlyEvaluationDatasetManager(
            datasets_root=args.datasets_root,
            external_datasets_root=args.external_datasets_root,
        )
        source = manager.source_provenance(dataset)
        directory.mkdir(parents=True, exist_ok=False)
        config = yaml.safe_load(
            (ROOT / "configs/thesis-evaluation.yaml").read_text("utf-8")
        )
        config["llm"].update(
            default_provider="mock",
            default_model=MODEL,
            available_models=[MODEL],
            reasoning_effort=EFFORT,
        )
        for name in ("agent_1", "agent_3"):
            config["agents"][name].update(provider="mock", model=MODEL)
        config["evidence"]["soft_max_total_cost_usd"] = None
        config_text = yaml.safe_dump(config, sort_keys=False)
        (directory / "config.yaml").write_text(config_text, "utf-8")
        protocol = yaml.safe_load(
            (
                ROOT / "experiments/protocols/thesis_evaluation_plan_20261015.yaml"
            ).read_text("utf-8")
        )
        context = ExtractionInputContext(
            assignment=protocol["common_conditions"]["extraction_assignment_text"],
            documents=(),
        )
        request = WorkflowRunRequest(
            dataset_id=dataset,
            run_id=f"subscription-{args.slot}-{directory.parent.name}",
            human_in_the_loop=False,
            agent_1_mode="llm",
            agent_3_mode="llm",
            enable_review_pause=False,
            sample_limit=3,
            extraction_input_context=context,
        )
        now = datetime.now(UTC)
        manifest = {
            "slot": args.slot,
            "dataset": dataset,
            "model": MODEL,
            "reasoning_effort": EFFORT,
            "source": source.model_dump(mode="json"),
            "datasets_root": str(args.datasets_root.resolve()),
            "external_datasets_root": str(args.external_datasets_root.resolve())
            if args.external_datasets_root
            else None,
            "request": request.model_dump(mode="json"),
            "selection": "widest",
            "started_at": now.isoformat(),
            "deadline": None if args.soft_wall_time else (now + timedelta(seconds=BUDGET_SECONDS)).isoformat(),
            "target_at": time_goal(now.isoformat()),
            "wall_time_policy": "result_first_soft_goal" if args.soft_wall_time else "historical_hard_deadline",
            "implementation_sha256": implementation_hashes(),
            "config_sha256": digest((directory / "config.yaml").read_bytes()),
            "preflight": preflight,
            "source_documents": [],
            "manual_semantic_patches": False,
            "sampling": "runtime default; numerical temperature not controlled",
            "usage_cost": "unknown unless separately reported by runtime; not zero",
            "continuation": "exact_request_reconstruction_not_native_recovery",
        }
        RunBudget(directory.parent / "ledger.json", limit=8).reserve(
            {
                "run_id": request.run_id,
                "slot": args.slot,
                "dataset": dataset,
                "model": MODEL,
            }
        )
        write_new(directory / "manifest.json", manifest)
    manifest = load_manifest(directory)
    if digest((directory / "config.yaml").read_bytes()) != manifest["config_sha256"]:
        raise ValueError("Saved configuration changed")
    timeout = None if manifest["deadline"] is None else remaining(manifest["deadline"])
    segments = directory / "segments"
    segments.mkdir(exist_ok=True)
    segment = segments / f"segment_{len(list(segments.iterdir())) + 1:02}"
    segment.mkdir(exist_ok=False)
    write_new(
        segment / "started.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "remaining_seconds": timeout,
            "reconstruction": args.continuation,
        },
    )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--campaign",
        str(directory.parent),
        "--slot",
        args.slot,
        "--worker-segment",
        str(segment),
    ]
    with (
        (segment / "stdout.jsonl").open("x", encoding="utf-8") as stdout,
        (segment / "stderr.txt").open("x", encoding="utf-8") as stderr,
    ):
        try:
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, start_new_session=os.name != "nt"
            )
            process.wait(timeout=timeout)
            result = {"worker_exit": process.returncode}
            if (segment / "result.json").exists():
                result.update(json.loads((segment / "result.json").read_text("utf-8")))
        except subprocess.TimeoutExpired:
            terminate_process_tree(process)
            result = {"status": "attempt_deadline_exhausted"}
    write_new(
        segment / "supervisor_result.json",
        {**result, "at": datetime.now(UTC).isoformat()},
    )
    if "status" not in result:
        result["status"] = "worker_failed_without_result"
    result["last_segment"] = str(segment)
    result["time_accounting"] = time_accounting(manifest["started_at"])
    # Root summary is a replaceable pointer; every segment and answer stays immutable.
    from app.workflow.storage import atomic_write_text

    atomic_write_text(directory / "result.json", json.dumps(result, indent=2))
    RunBudget(directory.parent / "ledger.json", limit=8).finish(
        manifest["request"]["run_id"], result
    )
    print(json.dumps({"segment": str(segment), **result}), flush=True)


if __name__ == "__main__":
    main()
