"""Immutable inputs for local paired repair replay, without prompts or references."""

import json
from pathlib import Path

from app.domain.models import WorkflowRunState


def persist_repair_pair_context(state: WorkflowRunState, attempt_dir: Path) -> Path:
    path = attempt_dir / "context_state.json"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        snapshot = state.model_dump(
            mode="json",
            include={
                "run_id",
                "dataset_id",
                "dataset_provenance",
                "git_commit_hash",
                "config",
                "current_step",
                "status",
                "schema_context",
                "schema_evidence_catalog",
                "process_selection",
                "materialized_fanout_ratio_threshold",
                "enable_post_sql_repair",
                "local_clock_policy",
            },
        )
        with path.open("x", encoding="utf-8") as stream:
            json.dump(snapshot, stream, indent=2)
    return path
