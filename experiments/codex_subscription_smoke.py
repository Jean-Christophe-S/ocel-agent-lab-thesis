"""Two development-only pipeline tests using fresh subscription Codex turns.

Never substitutes API-provider evidence in a scientific comparison. The host runs
the ordinary workflow; each CLI child receives only its current LLMRequest.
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
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.config import load_environment  # noqa: E402
from app.datasets.manager import DatasetManager  # noqa: E402
from app.llm.types import LLMRequest, LLMResponse  # noqa: E402
from app.workflow.runner import WorkflowRunner  # noqa: E402
from app.workflow.schemas import WorkflowRunRequest  # noqa: E402
from experiments.evaluation.run_budget import RunBudget  # noqa: E402
from experiments.run_readiness_attempt import execute_attempt  # noqa: E402

DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "shell_snapshot", "multi_agent", "apps",
    "plugins", "browser_use", "browser_use_external", "computer_use",
    "in_app_browser", "image_generation", "goals", "memories", "hooks",
    "workspace_dependencies", "tool_suggest", "skill_mcp_dependency_install",
)


def child_environment() -> dict[str, str]:
    """Keep OS/auth integration but never expose API keys to the CLI child."""
    env = dict(os.environ)
    for key in list(env):
        if any(part in key.upper() for part in ("API_KEY", "API_TOKEN")):
            del env[key]
    for key in ("SSLKEYLOGFILE", "CODEX_THREAD_ID", "OPENAI_BASE_URL"):
        env.pop(key, None)
    return env


def cli_command(executable: str, cwd: Path, instructions: Path, runtime: Path,
                output: Path, model: str) -> list[str]:
    settings = {
        "forced_login_method": "chatgpt",
        "model_provider": "openai",
        "model_reasoning_effort": "medium",
        "web_search": "disabled",
        "tools.view_image": False,
        "tools.web_search": False,
        "project_doc_max_bytes": 0,
        "memories.use_memories": False,
        "memories.generate_memories": False,
        "history.persistence": "none",
        "skills.max_context_tokens": 1,
        "model_instructions_file": str(instructions),
        "log_dir": str(runtime / "logs"),
        "sqlite_home": str(runtime / "state"),
    }
    command = [executable, "--ask-for-approval", "never", "exec",
               "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
               "--sandbox", "read-only", "--json", "--color", "never",
               "--cd", str(cwd), "--model", model,
               "--output-last-message", str(output)]
    for key, value in settings.items():
        command.extend(["-c", f"{key}={json.dumps(value)}"])
    for feature in DISABLED_FEATURES:
        command.extend(["--disable", feature])
    return [*command, "-"]


def parse_events(text: str) -> tuple[dict, str | None]:
    """Reject tool execution and failed turns, including non-command tools."""
    completed = None
    thread_id = None
    for line in text.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event.get("type", "")
        if kind == "thread.started":
            thread_id = event.get("thread_id")
        if kind in {"error", "turn.failed"}:
            raise RuntimeError(f"Codex CLI failed: {event}")
        if kind.startswith("item."):
            item_kind = event.get("item", {}).get("type")
            if item_kind not in {"agent_message", "reasoning", "plan"}:
                raise RuntimeError(f"Non-text CLI action rejected: {item_kind}")
        if kind == "turn.completed":
            completed = event
    if completed is None:
        raise RuntimeError("No completed Codex turn; response cannot be accepted.")
    return completed.get("usage", {}), thread_id


class SubscriptionProvider:
    provider_name = "codex_subscription"
    temperature = None  # Not exposed/controlled by this CLI path.
    max_tokens = 98304  # Workflow admission bound, NOT a claimed CLI output setting.

    def __init__(self, directory: Path, model: str, *, max_calls: int = 40):
        self.directory = directory
        self.model = model
        self.max_calls = max_calls
        self.calls = 0
        self.executable = shutil.which("codex")
        if not self.executable:
            raise RuntimeError("Codex CLI unavailable.")

    def generate(self, request: LLMRequest) -> LLMResponse:
        if self.calls >= self.max_calls:
            raise RuntimeError("Hard per-run Codex turn cap reached.")
        self.calls += 1
        call = self.directory / f"call_{self.calls:02}"
        call.mkdir(parents=True, exist_ok=False)
        (call / "request.json").write_text(
            json.dumps(asdict(request), ensure_ascii=False), encoding="utf-8")
        # CWD intentionally contains no repository, source database, old run or GT.
        # No model-visible read/exec/browser tools are enabled. The host alone
        # writes the output and immutable request/response audit records.
        isolated = Path(tempfile.mkdtemp(prefix="ocel-cli-"))
        (call / "isolation.json").write_text(json.dumps({
            "empty_cwd": str(isolated), "fresh_session": True,
            "project_instructions_bytes": 0, "memory": False,
            "disabled_features": DISABLED_FEATURES,
            "model": self.model, "reasoning_effort": "medium",
            "output_token_setting": "CLI default; workflow bound is not enforced here",
            "auth": "forced_chatgpt", "api_keys_removed": True,
        }, indent=2), encoding="utf-8")
        instructions = call / "instructions.txt"
        instructions.write_text(request.system_prompt or "Return the requested JSON.",
                                encoding="utf-8")
        output = call / "response.txt"
        command = cli_command(self.executable, isolated, instructions, call,
                              output, self.model)
        (call / "command.json").write_text(json.dumps(command), encoding="utf-8")
        print(json.dumps({"codex_call": self.calls,
                          "agent": request.prompt.splitlines()[0],
                          "input_bytes": len(request.prompt.encode())}), flush=True)
        started = perf_counter()
        with (call / "events.jsonl").open("w", encoding="utf-8") as stdout, \
             (call / "stderr.txt").open("w", encoding="utf-8") as stderr:
            result = subprocess.run(command, input=request.prompt, text=True,
                                    encoding="utf-8", env=child_environment(),
                                    stdout=stdout, stderr=stderr, timeout=3600,
                                    cwd=isolated)
        if result.returncode:
            raise RuntimeError(f"Codex exited {result.returncode}; inspect {call}")
        usage, thread_id = parse_events((call / "events.jsonl").read_text("utf-8"))
        if any(isolated.iterdir()):
            raise RuntimeError("Unexpected model workspace mutation; reject response.")
        content = output.read_text("utf-8").strip()
        (call / "audit.json").write_text(json.dumps({
            "elapsed_seconds": round(perf_counter() - started, 2),
            "usage": usage, "thread_id": thread_id, "tool_actions": 0,
            "response_sha256": hashlib.sha256(content.encode()).hexdigest(),
        }, indent=2), encoding="utf-8")
        print(json.dumps({"codex_returned": self.calls, "usage": usage}), flush=True)
        raw = {"usage": {"prompt_tokens": usage.get("input_tokens", 0),
                         "completion_tokens": usage.get("output_tokens", 0),
                         "cached_tokens": usage.get("cached_input_tokens", 0)},
               "billing": "ChatGPT subscription allowance, not API USD"}
        return LLMResponse(content=content, raw_response=raw,
                           requested_model=self.model, model_provider=self.provider_name,
                           response_id=thread_id, cost_source="unavailable",
                           response_timestamp=datetime.now(UTC))


class SubscriptionRunner(WorkflowRunner):
    def _create_agent_1_llm_provider(self, agent_config):
        return self._injected_llm_provider

    def _create_agent_3_llm_provider(self, agent_config):
        return self._injected_llm_provider


class MailboxProvider:
    """Bridge to fresh built-in Codex agents, never to an external API endpoint.

    Access is instruction-scoped/audited, NOT a separate filesystem sandbox.
    A fresh root-visible subagent handles each immutable request envelope.
    """

    provider_name = "codex_subscription_mailbox"
    temperature = None
    max_tokens = 98304

    def __init__(self, directory: Path, model: str, *, max_calls: int = 40):
        self.directory, self.model = directory, model
        self.calls, self.max_calls = 0, max_calls

    def generate(self, request: LLMRequest) -> LLMResponse:
        if self.calls >= self.max_calls:
            raise RuntimeError("Hard per-run Codex turn cap reached.")
        self.calls += 1
        call = self.directory / f"call_{self.calls:02}"
        call.mkdir(parents=True, exist_ok=False)
        (call / "request.json").write_text(json.dumps(asdict(request), ensure_ascii=False),
                                         encoding="utf-8")
        print(json.dumps({"awaiting_fresh_agent": str(call),
                          "agent": request.prompt.splitlines()[0],
                          "input_bytes": len(request.prompt.encode())}), flush=True)
        started = perf_counter()
        while not (call / "ready.json").exists():
            if perf_counter() - started > 3600:
                raise RuntimeError("Fresh agent response deadline exceeded.")
            time.sleep(0.5)
        manifest = json.loads((call / "ready.json").read_text("utf-8"))
        content = (call / "response.txt").read_text("utf-8")
        if hashlib.sha256(content.encode()).hexdigest() != manifest["response_sha256"]:
            raise RuntimeError("Mailbox response digest mismatch.")
        if manifest.get("fork_turns") != "none" or not manifest.get("agent_id"):
            raise RuntimeError("Fresh-agent identity missing.")
        print(json.dumps({"fresh_agent_returned": self.calls,
                          "agent_id": manifest["agent_id"]}), flush=True)
        return LLMResponse(content=content, raw_response={"debug_transport": manifest},
                           requested_model=self.model, model_provider=self.provider_name,
                           response_id=manifest["agent_id"], cost_source="unavailable")


class ReplayMailboxProvider(MailboxProvider):
    """Rebuild an interrupted debug stack without repeating completed inference.

    Only byte-equivalent request envelopes may reuse saved responses. Source and
    configuration checks belong to the resume driver. Original outputs stay intact;
    this is deterministic debug replay, not the product's native recovery path.
    The existing 40-turn cap includes every replayed/pending turn in this lineage.
    """

    def generate(self, request: LLMRequest) -> LLMResponse:
        if self.calls >= self.max_calls:
            raise RuntimeError("Hard per-run Codex turn cap reached.")
        call = self.directory / f"call_{self.calls + 1:02}"
        saved = call / "request.json"
        if not saved.exists():
            return super().generate(request)
        if json.loads(saved.read_text("utf-8")) != asdict(request):
            raise RuntimeError(
                f"Fail-closed replay mismatch at call {self.calls + 1}; "
                "never apply a saved answer to changed inputs."
            )
        self.calls += 1
        started = perf_counter()
        while not (call / "ready.json").exists():
            if perf_counter() - started > 3600:
                raise RuntimeError("Fresh agent response deadline exceeded.")
            time.sleep(0.5)
        manifest = json.loads((call / "ready.json").read_text("utf-8"))
        content = (call / "response.txt").read_text("utf-8")
        if hashlib.sha256(content.encode()).hexdigest() != manifest["response_sha256"]:
            raise RuntimeError("Mailbox response digest mismatch.")
        if not manifest.get("agent_id") or manifest.get("fork_turns") != "none":
            raise RuntimeError("Fresh-agent identity missing.")
        if manifest.get("request_sha256") != hashlib.sha256(saved.read_bytes()).hexdigest():
            raise RuntimeError("Mailbox request digest mismatch.")
        print(json.dumps({"replayed_exact_request": self.calls}), flush=True)
        return LLMResponse(
            content=content, raw_response={"debug_transport": manifest},
            requested_model=self.model, model_provider=self.provider_name,
            response_id=manifest["agent_id"], cost_source="unavailable",
        )


def deny_host_network(*args, **kwargs):
    raise RuntimeError("Pipeline host network blocked; only Codex child inference allowed.")


def resume_mailbox_run(campaign: Path, run_id: str, dataset: str):
    """Continue an existing admission by exact-request replay in a separate root."""
    campaign = campaign.resolve()
    if Path(run_id).name != run_id or "/" in run_id or "\\" in run_id:
        raise ValueError("Invalid saved run identifier.")
    ledger = json.loads((campaign / "mailbox_ledger.json").read_text("utf-8"))
    entry = next((e for e in ledger["attempts"] if e["run_id"] == run_id), None)
    if entry is None or entry["dataset"] != dataset:
        raise ValueError("Resume requires an existing admission for this dataset.")
    manager = DatasetManager()
    source = manager.source_provenance(dataset)
    if source.sha256 != entry["source"]["sha256"]:
        raise ValueError("Saved source hash changed; exact replay is ineligible.")
    directory = campaign / run_id
    config_path = directory / "config.yaml"
    output_root = ROOT / "outputs/cx-runs"
    if (output_root / run_id).exists():
        raise ValueError("Reconstruction already exists; preserve it for inspection.")
    audit = {
        "original_run_id": run_id, "new_stochastic_admission": False,
        "method": "exact_request_reconstruction_not_native_recovery",
        "source_sha256": source.sha256,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "original_outputs_preserved": True, "external_api_network": "denied",
        "output_directory": str(output_root / run_id),
        "started_at": datetime.now(UTC).isoformat(),
    }
    audit_path = directory / "reconstruction_audit.json"
    with audit_path.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2)
    provider = ReplayMailboxProvider(directory / "calls", entry["model"], max_calls=40)
    runner = SubscriptionRunner(dataset_manager=manager, config_path=config_path,
                                output_root=output_root, llm_provider=provider)
    socket.socket.connect = deny_host_network
    socket.socket.connect_ex = deny_host_network
    socket.create_connection = deny_host_network
    try:
        state = execute_attempt(runner, WorkflowRunRequest(
            dataset_id=dataset, run_id=run_id, human_in_the_loop=False,
            agent_1_mode="llm", agent_3_mode="llm", enable_review_pause=False,
            sample_limit=3), selection="widest")
        audit.update(status=state.status, current_step=state.current_step,
                     failure_reason=state.failure_reason)
    except Exception as exc:
        audit.update(status="harness_exception", error=str(exc))
        raise
    finally:
        audit.update(calls_including_replay=provider.calls,
                     finished_at=datetime.now(UTC).isoformat(),
                     source_unchanged=source.sha256 == manager.source_provenance(dataset).sha256)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(json.dumps(audit), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("forgeflow",), required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--transport", choices=("cli", "mailbox"), default="cli")
    parser.add_argument("--resume-run", help="Existing mailbox admission; exact replay only.")
    args = parser.parse_args()
    load_environment()
    if args.resume_run:
        if args.transport != "mailbox":
            parser.error("--resume-run requires --transport mailbox")
        return resume_mailbox_run(args.campaign, args.resume_run, args.dataset)
    os.environ.pop("SSLKEYLOGFILE", None)
    campaign = args.campaign.resolve()
    campaign.mkdir(parents=True, exist_ok=True)
    if args.transport == "mailbox":
        model = "codex-inherited-session-model"
    else:
        catalog = json.loads((campaign / "cli_models.json").read_text("utf-8"))
        default = next(m for m in catalog["result"]["data"] if m.get("isDefault"))
        efforts = {e["reasoningEffort"] for e in default["supportedReasoningEfforts"]}
        if "medium" not in efforts:
            raise RuntimeError("Default subscription model does not support medium.")
        model = default["model"]
    manager = DatasetManager()
    available = manager.check_availability(args.dataset, quick_check=True)
    if not available.available:
        raise RuntimeError(available.reason)
    source = manager.source_provenance(args.dataset, captured_at=datetime.now(UTC))
    run_id = f"codex-debug-{args.dataset}-{uuid4().hex[:12]}"
    directory = campaign / run_id
    directory.mkdir()
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text("utf-8"))
    # The native configuration allowlist has no Codex transport. Its mock slot
    # is only a container for the injected real CLI provider; all actual traces
    # identify codex_subscription and execution_mode=llm, never mock responses.
    config["llm"].update(default_provider="mock", default_model=model,
                         available_models=[model], reasoning_effort="medium",
                         native_structured_output=False, max_retries=0,
                         request_timeout_seconds=3600, max_tokens=98304)
    for name in ("agent_1", "agent_3"):
        config["agents"][name].update(mode="llm", provider="mock",
                                       model=model, max_tokens=98304)
    config["workflow"].update(local_clock_policy="preserve_local", human_in_the_loop=False,
                               enable_repair=True, max_repair_attempts=3,
                               enable_candidate_repair=True,
                               blueprint_repair_strategy="hybrid",
                               enable_post_sql_repair=True, max_post_sql_repair_attempts=2,
                               max_repair_iterations=2)
    config["evidence"].update(enabled=True, enhanced_profiling_enabled=True,
                               adaptive_evidence_enabled=True, sql_preview_enabled=True,
                               soft_max_total_cost_usd=None)
    config_path = directory / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    from app.config import load_config
    from app.workflow.runner import _effective_agent_configs
    _effective_agent_configs(WorkflowRunRequest(dataset_id=args.dataset),
                             load_config(config_path))
    # Earlier bootstrap records remain immutable: configuration refusal and
    # unsupported-model HTTP 400, both before any completed inference. Do not
    # silently reset a scientific run ledger or count those as successful tests.
    budget = RunBudget(campaign / ("mailbox_ledger.json" if args.transport == "mailbox"
                                    else "inference_ledger.json"), limit=2)
    number = budget.reserve({"run_id": run_id, "dataset": args.dataset,
                             "provider": "codex_subscription_" + args.transport,
                             "model": model,
                             "reasoning_effort": ("inherited" if args.transport == "mailbox"
                                                   else "medium"), "selection": "widest",
                             "source": source.model_dump(mode="json"),
                             "purpose": "development smoke test, not scientific comparison",
                             "git_commit": subprocess.check_output(
                                 ["git", "rev-parse", "HEAD"], text=True).strip()})
    provider = (MailboxProvider if args.transport == "mailbox" else SubscriptionProvider)(
        directory / "calls", model)
    runner = SubscriptionRunner(dataset_manager=manager, config_path=config_path,
                                llm_provider=provider)
    # Python cannot call provider/catalog APIs, even if a future code path tries.
    socket.socket.connect = deny_host_network
    socket.socket.connect_ex = deny_host_network
    socket.create_connection = deny_host_network
    print(json.dumps({"attempt": number, "run_id": run_id, "dataset": args.dataset}),
          flush=True)
    started = perf_counter()
    try:
        state = execute_attempt(runner, WorkflowRunRequest(
            dataset_id=args.dataset, run_id=run_id, human_in_the_loop=False,
            agent_1_mode="llm", agent_3_mode="llm", enable_review_pause=False,
            sample_limit=3), selection="widest")
        result = {"status": state.status, "current_step": state.current_step,
                  "failure_reason": state.failure_reason,
                  "total_tokens": state.total_tokens,
                  "output_directory": str(ROOT / "outputs/runs" / run_id)}
        if state.ocel_quality_report:
            result["counts"] = state.ocel_quality_report.counts.model_dump(mode="json")
    except Exception as exc:
        result = {"status": "harness_exception", "error_type": type(exc).__name__,
                  "error": str(exc)}
    result.update(codex_turns=provider.calls,
                  runtime_seconds=round(perf_counter() - started, 2),
                  external_api_calls=0,
                  source_unchanged=source.sha256 == manager.source_provenance(
                      args.dataset, captured_at=datetime.now(UTC)).sha256)
    budget.finish(run_id, result)
    (directory / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
