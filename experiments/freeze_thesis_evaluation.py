"""Freeze source-only context and implementation hashes, without LLM calls."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

from app.config import load_environment
from app.datasets.manager import DatasetManager
from app.domain.extraction_input import ExtractionInputContext, ExtractionSourceDocument
from app.validation.local_clocks import policy_context
from app.validation.schema_evidence import build_schema_evidence_catalog
from experiments.evaluation.ocel_scoring import load_profile, sha256
from experiments.evaluation.frozen_input import PROTOCOL_FILE
from experiments.evaluation.source_context import (
    SourceOnlyEvaluationDatasetManager,
    documentation_policy,
)

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_SECTIONS = {
    "Persistence pattern",
    "Tables and fields",
    "Deterministic ambiguity rules",
    "Time and identity",
}


def permitted_documentation(text: str) -> str:
    """Keep source storage conventions, never generator/case-view instructions."""
    included = False
    lines = []
    for line in text.splitlines():
        if line.startswith("# "):
            lines.append(line)
        if line.startswith("## "):
            included = line[3:].strip() in ALLOWED_SECTIONS
        if included:
            lines.append(line)
    result = "\n".join(lines).strip() + "\n"
    forbidden = ("ground_truth", "generate_data", "case_views", "business_glossary")
    if any(value in result.casefold() for value in forbidden):
        raise ValueError("Permitted documentation still mentions an excluded artifact")
    return result


def freeze(output: Path, external_root: Path) -> dict:
    protocol = yaml.safe_load((ROOT / PROTOCOL_FILE).read_bytes())
    assignment = protocol["common_conditions"]["extraction_assignment_text"]
    document_mode = documentation_policy(protocol)
    output.mkdir(parents=True, exist_ok=False)
    manager_class = (
        SourceOnlyEvaluationDatasetManager if document_mode == "none" else DatasetManager
    )
    manager = manager_class(external_datasets_root=external_root)
    manifest = {
        "protocol": "thesis-evaluation-20261015",
        "created_at": datetime.now(UTC).isoformat(),
        "kind": "offline_freeze",
        "new_llm_calls": 0,
        "source_documentation_policy": document_mode,
        "git_head_at_capture": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("pydantic", "sqlglot", "PyYAML", "pm4py")
        },
        "datasets": {},
        "implementation_sha256": {},
    }
    for dataset in ("forgeflow", "trialversion", "procurechange"):
        rules = load_profile(dataset)
        source_dir = external_root / dataset
        source_files = [
            ("source", "source.sqlite"),
            ("reference", "ground_truth.ocel2.sqlite"),
        ]
        if document_mode == "checked_source_sections":
            source_files.append(("source_documentation", "source_documentation.md"))
        for name, file in source_files:
            if sha256(source_dir / file) != rules[name + "_sha256"]:
                raise ValueError(f"Frozen {dataset}/{file} hash mismatch")
        context = output / "context" / dataset
        context.mkdir(parents=True)
        schema = manager.inspect_schema_discovery(dataset, sample_limit=3)
        schema.metadata["local_clock_policy"] = policy_context("preserve_local")
        schema.to_json_file(context / "schema_context.json")
        build_schema_evidence_catalog(schema).to_json_file(
            context / "schema_evidence_catalog.json"
        )
        documents = ()
        if document_mode == "checked_source_sections":
            filtered_documentation = permitted_documentation(
                (source_dir / "source_documentation.md").read_bytes().decode("utf-8")
            )
            (context / "permitted_source_documentation.md").write_text(
                filtered_documentation,
                encoding="utf-8",
            )
            documents = (
                ExtractionSourceDocument(
                    name="permitted_source_documentation.md",
                    provenance=(
                        f"{dataset}/source_documentation.md; "
                        f"source_file_sha256={rules['source_documentation_sha256']}; "
                        "filter=permitted_documentation; sections="
                        + ", ".join(sorted(ALLOWED_SECTIONS))
                    ),
                    text=filtered_documentation,
                ),
            )
        extraction_input = ExtractionInputContext(
            assignment=assignment,
            documents=documents,
        )
        (context / "extraction_input_context.json").write_text(
            extraction_input.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        manifest["datasets"][dataset] = {
            **rules,
            "context_files": {
                str(p.relative_to(output)): sha256(p) for p in sorted(context.iterdir())
            },
            "context_acquisition": "bounded discovery at freeze; actual per-run context hashes must also be recorded; acquisition and truncation may differ",
        }
    paths = [
        *sorted((ROOT / "backend/app").rglob("*.py")),
        *sorted((ROOT / "prompts").rglob("*.md")),
        *sorted((ROOT / "experiments/evaluation").glob("*.py")),
        ROOT / "experiments/run_readiness_attempt.py",
        ROOT / "experiments/replay_saved_repair_pair.py",
        Path(__file__),
        ROOT / "experiments/protocols/thesis_evaluation_plan_20261015.yaml",
        ROOT / "experiments/protocols/thesis_scoring_v2.yaml",
        ROOT / "experiments/protocols/thesis_relation_equivalences_v1.yaml",
        ROOT / "configs/thesis-evaluation.yaml",
    ]
    paths.extend(
        ROOT / f"datasets/{name}/dataset.yaml" for name in manifest["datasets"]
    )
    manifest["implementation_sha256"] = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in paths
    }
    (output / "freeze_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--external-root", required=True, type=Path)
    args = parser.parse_args()
    load_environment()
    manifest = freeze(args.output, args.external_root)
    print(
        json.dumps(
            {
                "manifest": str(args.output / "freeze_manifest.json"),
                "new_llm_calls": 0,
                "datasets": list(manifest["datasets"]),
            }
        )
    )


if __name__ == "__main__":
    main()
