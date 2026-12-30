"""Append-only source-only baseline records for fresh builtin Codex agents.

This is instruction-scoped isolation, not a separate OS sandbox. This module
never invokes any model; the calling coordinator supplies actual spawn evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLOTS = {
    f"b{i + 1:02}": (dataset, repetition)
    for i, (repetition, dataset) in enumerate(
        (r, d)
        for r in range(1, 4)
        for d in ("forgeflow", "trialversion", "procurechange")
    )
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2)


def prepare(campaign: Path, slot: str, external_root: Path) -> dict:
    dataset, repetition = SLOTS[slot]
    directory = campaign / slot
    directory.mkdir(parents=True, exist_ok=False)
    work = directory / "work"
    work.mkdir()
    source = external_root / dataset / "source.sqlite"
    copied = work / "source.sqlite"
    shutil.copyfile(source, copied)
    assert digest(copied) == digest(source), "Source copy mismatch"
    prompt = ROOT / "experiments/protocols/codex_benchmark_prompt_v2.txt"
    shutil.copyfile(prompt, work / "prompt.txt")
    record = {
        "slot": slot,
        "run_id": f"direct-sol-{slot}-{campaign.parent.name}",
        "dataset": dataset,
        "repetition": repetition,
        "model": "gpt-6.1-sol",
        "reasoning_effort": "medium",
        "source": str(source.resolve()),
        "source_sha256": digest(source),
        "work": str(work.resolve()),
        "prompt_sha256": digest(prompt),
        "initial_inputs": ["prompt.txt", "source.sqlite"],
        "source_documentation_policy": "none",
        "initial_profiles": False,
        "isolation": "instruction_scoped_shared_filesystem",
        "os_enforced_blindness": False,
        "fresh_context": True,
        "external_api_inference_calls": 0,
        "token_cap": None,
        "timeout_seconds": 1800,
    }
    write_new(directory / "prepared.json", record)
    return record


def start(directory: Path) -> dict:
    prepared = json.loads((directory / "prepared.json").read_text("utf8"))
    now = datetime.now(UTC)
    record = {
        **prepared,
        "started_at": now.isoformat(),
        "deadline": (now + timedelta(seconds=1800)).isoformat(),
    }
    write_new(directory / "manifest.json", record)
    return record


def register(directory: Path, agent_id: str) -> None:
    write_new(
        directory / "agent.json",
        {
            "agent_id": agent_id,
            "model": "gpt-6.1-sol",
            "reasoning_effort": "medium",
            "fork_turns": "none",
            "selection_basis": "actual collaboration.spawn_agent arguments",
            "recorded_at": datetime.now(UTC).isoformat(),
        },
    )


def finish(directory: Path, status: str, error: str | None = None) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text("utf8"))
    now = datetime.now(UTC)
    elapsed = (now - datetime.fromisoformat(manifest["started_at"])).total_seconds()
    work = Path(manifest["work"])
    source_unchanged = digest(work / "source.sqlite") == manifest["source_sha256"]
    result = {
        **manifest,
        "status": status,
        "error": error,
        "finished_at": now.isoformat(),
        "runtime_seconds": elapsed,
        "source_unchanged": source_unchanged,
        "output_directory": str(work),
        "export": str(work / "ocel2.sqlite"),
        "actual_agent": json.loads((directory / "agent.json").read_text("utf8")),
        "usage": None,
        "usage_interpretation": "Not exposed; unknown, not zero.",
    }
    if not source_unchanged:
        result.update(status="failed", error="Supplied source was modified")
    # A late coordinator check never turns a late result into an in-budget success.
    if elapsed > 1800 and status == "completed":
        done = work / "worker_finish.json"
        declared_finish = (
            json.loads(done.read_text("utf8")).get("finished_at")
            if done.is_file()
            else None
        )
        if not declared_finish or datetime.fromisoformat(
            declared_finish
        ) > datetime.fromisoformat(manifest["deadline"]):
            result.update(
                status="timeout",
                error="Export completion not established within 1800 seconds",
            )
    write_new(directory / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "start", "register", "finish"))
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--slot", choices=tuple(SLOTS), required=True)
    parser.add_argument("--external-root", type=Path)
    parser.add_argument("--agent-id")
    parser.add_argument("--status", default="completed")
    args = parser.parse_args()
    directory = args.campaign / args.slot
    if args.mode == "prepare":
        value = prepare(args.campaign, args.slot, args.external_root)
    elif args.mode == "start":
        value = start(directory)
    elif args.mode == "register":
        register(directory, args.agent_id)
        value = {"registered": args.agent_id}
    else:
        value = finish(directory, args.status)
    print(json.dumps(value))


if __name__ == "__main__":
    main()
