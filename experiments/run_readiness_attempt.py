"""One real, budgeted development attempt; references are deliberately absent.

Run separately after inspecting the previous attempt. Failed attempts count too.
This harness writes ordinary product runs so they remain inspectable in the UI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.config import load_environment  # noqa: E402
from app.datasets.manager import DatasetManager  # noqa: E402
from app.workflow.runner import WorkflowRunner  # noqa: E402
from app.workflow.schemas import WorkflowRunRequest  # noqa: E402
from experiments.evaluation.run_budget import RunBudget  # noqa: E402

MODELS = ("anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5")
PROVIDERS = ("openrouter", "xai")
READINESS_RUN_LIMIT = 10
SELECTION_POLICIES = ("highest-confidence", "widest")


def execute_attempt(runner, request: WorkflowRunRequest, *, selection: str):
    """Select a predeclared experimental scope within one native attempt.

    The default remains the product's automatic selection. The widest policy
    uses the ordinary manual checkpoint, chooses only this run's saved A1
    candidates and resumes once. It never recovers a failed/review attempt.
    """
    if selection not in SELECTION_POLICIES:
        raise ValueError("Unknown experiment selection policy.")
    if selection == "highest-confidence":
        return runner.create_run(request)
    manual_request = request.model_copy(
        update={
            "manual_process_selection": True,
            "human_in_the_loop": True,
        }
    )
    state = runner.create_run(manual_request)
    if state.status != "waiting_for_process_selection":
        return state
    candidate = max(
        state.process_candidates.candidates,
        key=lambda item: (len(set(item.relevant_tables)), item.confidence),
    )
    return runner.select_process(
        state.run_id,
        selected_candidate_id=candidate.candidate_id,
    )


def metadata_stability(path: Path, original_digest: str) -> dict:
    try:
        current_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        current_digest = None
    return {
        "dataset_metadata_sha256_after": current_digest,
        "dataset_metadata_unchanged": current_digest == original_digest,
    }


def attempt_configuration(
    model: str | None,
    *,
    repair: str,
    condition: str,
    provider: str = "openrouter",
    reasoning_effort: str = "low",
    agent1_output_tokens: int = 16384,
    agent3_output_tokens: int = 49152,
    request_timeout_seconds: int = 900,
) -> dict:
    raw = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    if provider not in PROVIDERS:
        raise ValueError("Only the explicitly authorized providers are admitted.")
    if provider == "openrouter":
        allowed_models = MODELS
        model = model or MODELS[0]
    else:
        # This is a configured allowlist, not a provider-catalog lookup. A
        # configuration for another provider must not admit models to xAI.
        allowed_models = (
            tuple(raw["llm"].get("available_models", []))
            if raw["llm"].get("default_provider") == "xai"
            else ()
        )
        model = model or raw["llm"].get("default_model")
    if not model or model not in allowed_models:
        raise ValueError(
            "Only the explicitly authorized models for the selected provider "
            "are admitted."
        )
    if reasoning_effort not in {"low", "medium", "high", "xhigh"}:
        raise ValueError("Unsupported reasoning effort.")
    if (
        type(request_timeout_seconds) is not int
        or not 60 <= request_timeout_seconds <= 3600
    ):
        raise ValueError(
            "Request timeout must be an integer between 60 and 3600 seconds."
        )
    if any(
        type(n) is not int or not 1024 <= n <= 131072
        for n in (agent1_output_tokens, agent3_output_tokens)
    ):
        raise ValueError(
            "Output token ceilings must be integers between 1024 and 131072."
        )
    raw["llm"].update(
        default_provider=provider,
        default_model=model,
        available_models=list(allowed_models),
        max_retries=0,
        request_timeout_seconds=request_timeout_seconds,
        native_structured_output=False,
        reasoning_effort=reasoning_effort,
    )
    # Revision/repair calls also need room for provider reasoning. This is only
    # a ceiling; the requested bounded JSON delta stays small.
    if reasoning_effort != "low":
        raw["llm"]["max_tokens"] = max(raw["llm"]["max_tokens"], 65536)
    # A complete typed initial plan can legitimately contain many object/E2O
    # mappings. Truncating it causes a second full-generation parse repair,
    # which costs more than permitting the original complete response. This
    # is a ceiling, not a target; subsequent A3 revisions remain small deltas.
    # A1 retains relevant candidate distinctions without repeating global
    # outside-scope timestamp decisions for every candidate.
    for name, output_limit in (
        ("agent_1", agent1_output_tokens),
        ("agent_3", agent3_output_tokens),
    ):
        raw["agents"][name].update(
            mode="llm",
            provider=provider,
            model=model,
            temperature=0.0,
            max_tokens=output_limit,
        )
    raw["workflow"].update(
        local_clock_policy="preserve_local",
        human_in_the_loop=False,
        enable_repair=repair != "off",
        max_repair_attempts=3 if repair != "off" else 0,
        enable_candidate_repair=repair == "hybrid",
        max_candidate_repair_attempts=1,
        blueprint_repair_strategy="hybrid"
        if repair == "hybrid"
        else "deterministic_only",
        enable_post_sql_repair=repair == "hybrid",
        max_post_sql_repair_attempts=2,
        max_repair_iterations=2,
    )
    raw["evidence"].update(
        enabled=condition != "static",
        enhanced_profiling_enabled=condition != "static",
        adaptive_evidence_enabled=condition == "adaptive",
        sql_preview_enabled=condition == "adaptive",
    )
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--provider", choices=PROVIDERS, default="openrouter")
    parser.add_argument("--model", help="Exact provider-allowlisted model ID.")
    parser.add_argument(
        "--reasoning-effort", choices=("low", "medium", "high", "xhigh"), default="low"
    )
    parser.add_argument("--agent1-output-tokens", type=int, default=16384)
    parser.add_argument("--agent3-output-tokens", type=int, default=49152)
    parser.add_argument("--request-timeout-seconds", type=int, default=900)
    parser.add_argument(
        "--repair", choices=("off", "deterministic", "hybrid"), default="hybrid"
    )
    parser.add_argument(
        "--condition", choices=("static", "enhanced", "adaptive"), default="adaptive"
    )
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--phase", choices=("development", "confirmation"), default="development"
    )
    parser.add_argument(
        "--selection",
        choices=SELECTION_POLICIES,
        default="highest-confidence",
        help="Predeclared scope policy; widest does not change product defaults.",
    )
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args()
    load_environment()
    configuration = attempt_configuration(
        args.model,
        repair=args.repair,
        condition=args.condition,
        provider=args.provider,
        reasoning_effort=args.reasoning_effort,
        agent1_output_tokens=args.agent1_output_tokens,
        agent3_output_tokens=args.agent3_output_tokens,
        request_timeout_seconds=args.request_timeout_seconds,
    )
    model = configuration["llm"]["default_model"]
    manager = DatasetManager()
    availability = manager.check_availability(args.dataset, quick_check=True)
    if not availability.available:
        raise RuntimeError(f"Dataset is unavailable: {availability.reason}")
    metadata_path = manager.datasets_root / args.dataset / "dataset.yaml"
    metadata_digest = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    experiment_root = args.experiment_root.resolve()
    experiment_root.mkdir(parents=True, exist_ok=True)
    run_id = f"readiness-{args.dataset}-{uuid4().hex[:12]}"
    config_path = experiment_root / "configs" / f"{run_id}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8"
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    diff = subprocess.check_output(
        ["git", "diff", "HEAD", "--", "backend", "frontend", "prompts", "configs"],
        cwd=ROOT,
    )
    budget = RunBudget(experiment_root / "ledger.json", limit=READINESS_RUN_LIMIT)
    number = budget.reserve(
        dict(
            run_id=run_id,
            dataset=args.dataset,
            provider=args.provider,
            model=model,
            selection=args.selection,
            reasoning_effort=configuration["llm"]["reasoning_effort"],
            agent1_output_tokens=configuration["agents"]["agent_1"]["max_tokens"],
            agent3_output_tokens=configuration["agents"]["agent_3"]["max_tokens"],
            request_timeout_seconds=configuration["llm"]["request_timeout_seconds"],
            condition=args.condition,
            repair=args.repair,
            label=args.label,
            phase=args.phase,
            git_commit=revision,
            runtime_diff_sha256=hashlib.sha256(diff).hexdigest(),
            dataset_metadata_sha256=metadata_digest,
            config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        )
    )
    print(
        json.dumps(
            dict(
                attempt=number,
                run_id=run_id,
                phase=args.phase,
                dataset=args.dataset,
                provider=args.provider,
                model=model,
                label=args.label,
            )
        ),
        flush=True,
    )
    runner = WorkflowRunner(dataset_manager=manager, config_path=config_path)
    started = perf_counter()
    try:
        state = execute_attempt(
            runner,
            WorkflowRunRequest(
                dataset_id=args.dataset,
                run_id=run_id,
                manual_process_selection=False,
                human_in_the_loop=False,
                agent_1_mode="llm",
                agent_3_mode="llm",
                agent_1_provider=args.provider,
                agent_3_provider=args.provider,
                agent_1_model=model,
                agent_3_model=model,
                enable_review_pause=False,
                sample_limit=3,
            ),
            selection=args.selection,
        )
        result = dict(
            status=state.status,
            current_step=state.current_step,
            failure_reason=state.failure_reason,
            runtime_seconds=round(perf_counter() - started, 2),
            total_tokens=state.total_tokens,
            provider_calls=sum(t.provider_attempt_count for t in state.agent_traces),
            output_directory=str((ROOT / "outputs/runs" / run_id).resolve()),
        )
        if state.process_selection:
            candidate = state.process_selection.selected_candidate
            result["selected_process"] = state.process_selection.selected_process_name
            result["selected_tables"] = candidate.relevant_tables
        if state.ocel_quality_report:
            counts = state.ocel_quality_report.counts
            result["counts"] = dict(
                events=counts.total_events,
                objects=counts.total_objects,
                e2o=counts.total_e2o,
                o2o=counts.total_o2o,
            )
    except Exception as exc:
        result = dict(
            status="harness_exception",
            error_type=type(exc).__name__,
            runtime_seconds=round(perf_counter() - started, 2),
        )
        result.update(metadata_stability(metadata_path, metadata_digest))
        budget.finish(run_id, result)
        print(json.dumps(result), flush=True)
        raise
    result.update(metadata_stability(metadata_path, metadata_digest))
    budget.finish(run_id, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
