"""Publish immutable run copies with presentation-only artifact path rebasing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from experiments.subscription_pipeline import digest, write_new


def publish_ui_copy(root: Path, original: Path, *, audit_path: Path) -> dict:
    root, original = root.resolve(), original.resolve()
    if not original.is_relative_to(root / "outputs"):
        # A short workspace path avoids Windows MAX_PATH during a documented
        # reconstruction. Only that recorded child may be published from it.
        receipt = original.parent.parent / "transport_reconstruction.json"
        allowed = False
        if original.is_relative_to(root / ".codex_tmp") and receipt.is_file():
            transport = json.loads(receipt.read_text("utf-8"))
            allowed = (
                transport.get("kind") == "transport_reconstruction_same_logical_child"
                and transport.get("child_id") == original.name
                and original.parent.name == "runs"
                and Path(transport["original_attempt"]).resolve().is_relative_to(
                    root / "outputs"
                )
                and transport.get("new_native_child") is False
            )
        if not allowed:
            raise ValueError("Original run must be an output or recorded workspace transport child")
    destination = root / "outputs/runs" / original.name
    if destination.exists():
        raise FileExistsError("Never replace a published run")
    before = {
        p.relative_to(original).as_posix(): digest(p.read_bytes())
        for p in original.rglob("*")
        if p.is_file()
    }
    shutil.copytree(original, destination)
    changes = {}
    for name in ("workflow_state.json", "metadata.json"):
        path = destination / name
        if not path.exists():
            continue
        value = json.loads(path.read_text("utf-8"))
        changed = {}
        for key, stored in value.get("output_paths", {}).items():
            resolved = Path(stored)
            if not resolved.is_absolute():
                resolved = root / resolved
            resolved = resolved.resolve()
            if resolved.is_relative_to(original):
                updated = (
                    (destination / resolved.relative_to(original))
                    .relative_to(root)
                    .as_posix()
                )
                value["output_paths"][key] = updated
                changed[key] = {"original": stored, "presentation": updated}
        if changed:
            # The only modified JSON field is output_paths; all semantic fields
            # and all blueprint/SQL/OCEL/evidence bytes stay exactly as produced.
            path.write_text(json.dumps(value, indent=2, ensure_ascii=False), "utf-8")
            changes[name] = changed
    after = {
        p.relative_to(original).as_posix(): digest(p.read_bytes())
        for p in original.rglob("*")
        if p.is_file()
    }
    if before != after:
        raise RuntimeError("Original run changed during presentation publication")
    for name, expected in before.items():
        if (
            name not in changes
            and digest((destination / name).read_bytes()) != expected
        ):
            raise RuntimeError("Presentation copy changed a semantic artifact")
    result = {
        "kind": "complete_copy_with_output_path_metadata_rebase",
        "original": str(original),
        "presentation": str(destination),
        "metadata_changes": changes,
        "original_sha256": before,
        "all_other_bytes_unchanged": True,
        "actual_model_token_usage": "unknown",
    }
    write_new(audit_path, result)
    return result
