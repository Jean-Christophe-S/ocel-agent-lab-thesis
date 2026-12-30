import argparse
import json
from pathlib import Path

from app.config import load_config, load_environment
from app.datasets.manager import DatasetManager
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceAccessScope,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.models import EvidenceQuestionType as Question
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run one deterministic provider-free dataset evidence probe."
    )
    parser.add_argument("--dataset", default="forgeflow")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    load_environment()
    manager = DatasetManager()
    metadata = manager.load_metadata(args.dataset)
    source = manager.resolve_source_path(metadata)
    provenance = manager.source_provenance(args.dataset)
    schema = manager.inspect_schema_tier0(args.dataset)
    table = next(
        table
        for table in sorted(schema.tables, key=lambda item: item.name)
        if table.columns
    )
    column = sorted(table.columns, key=lambda item: item.name)[0]
    run_id = f"{args.dataset}-evidence-smoke"
    configured = load_config().evidence
    policy = configured.model_copy(
        update={"enabled": True, "enhanced_profiling_enabled": True}
    )
    request = EvidenceRequest(
        request_id=f"{run_id}-representative-values",
        need_id=f"{run_id}-metadata-smoke",
        run_id=run_id,
        stage=EvidenceStage.AGENT_1,
        dataset_id=args.dataset,
        dataset_hash=provenance.sha256,
        policy_version=policy.policy_version,
        probe_version=policy.probe_version,
        probe_type=Question.REPRESENTATIVE_VALUES,
        tier=1,
        tables=[table.name],
        columns={table.name: [column.name]},
        parameters={"limit": min(5, policy.max_rows_per_query)},
        expected_result_shape=EvidenceResultShape.ROWS,
        access_scope=EvidenceAccessScope(run_id=run_id),
    )
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent]),
        store=EvidenceStore(args.output / "cache"),
    )
    outcome = service.execute(
        request,
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=args.output,
    )
    print(
        json.dumps(
            {
                "dataset_id": args.dataset,
                "dataset_hash": provenance.sha256,
                "provider_calls": 0,
                "execution": outcome.execution.model_dump(mode="json"),
                "summary": outcome.summary.model_dump(mode="json"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
