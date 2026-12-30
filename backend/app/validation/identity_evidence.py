"""Prove undeclared scalar key substitutions using full, bounded source probes."""

import json

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from app.domain.models import ForeignKeyInfo
from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceAccessScope,
    EvidenceBudgetLedger,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.service import EvidenceProbeService, EvidenceProbeServiceError
from app.evidence.sql_sandbox import (
    EvidenceExecutionError,
    EvidenceSecurityError,
    EvidenceSQLSandbox,
)
from app.evidence.store import EvidenceStore
from app.validation.o2o_endpoints import (
    analyze_o2o_endpoints,
)
from app.workflow.storage import atomic_write_text


def _identity_column(expression):
    """A single qualified key, optionally cast to text and given literal affixes."""
    try:
        tree = parse_one(expression, read="sqlite")
    except ParseError:
        return None

    def allowed(node):
        if isinstance(node, exp.Column):
            return bool(node.table)
        if isinstance(node, exp.Literal):
            return node.is_string
        if isinstance(node, exp.Paren):
            return allowed(node.this)
        if isinstance(node, exp.Cast):
            return node.to.sql(dialect="sqlite").upper() == "TEXT" and allowed(
                node.this
            )
        if isinstance(node, exp.DPipe):
            return allowed(node.this) and allowed(node.expression)
        return False

    columns = list(tree.find_all(exp.Column))
    if not allowed(tree) or len(columns) != 1:
        return None
    return tree, columns[0]


def verify_identity_substitutions(state, blueprint, datasets, run_directory):
    """No guessed relation semantics, new joins, or LLM calls; fail closed."""
    policy = EvidencePolicy.model_validate(state.config.get("evidence", {}))
    if not policy.enabled or state.dataset_provenance is None:
        return
    # Do not reuse a summary-only cache as proof of full coverage.
    policy = policy.model_copy(update={"cache_enabled": False})
    schema = state.schema_context
    prior = schema.metadata.get("identity_evidence_budget")
    if prior is None:
        checkpoint = (
            state.agent_3_evidence_checkpoint or state.agent_1_evidence_checkpoint
        )
        prior = checkpoint.get("budget_ledger") if checkpoint else None
    budget = EvidenceBudgetTracker(
        policy, EvidenceBudgetLedger.model_validate(prior) if prior else None
    )
    source = datasets.resolve_source_path(datasets.load_metadata(state.dataset_id))
    service = EvidenceProbeService(
        datasets=datasets,
        sandbox=EvidenceSQLSandbox([source.parent]),
        store=EvidenceStore(run_directory / "evidence" / "identity-cache"),
    )
    tables = {t.name: t for t in schema.tables}
    objects = {o.object_type: o for o in blueprint.object_mappings}
    proofs, attempts, seen = [], [], set()
    # Recompute any saved proofs against the hash-verified source.
    schema.metadata.pop("verified_identity_pairs", None)
    for relation in blueprint.object_to_object_mappings:
        source_object = objects.get(relation.source_object_type)
        target_object = objects.get(relation.target_object_type)
        if source_object is None or target_object is None or relation.join_path:
            continue
        if analyze_o2o_endpoints(
            schema, relation, source_object, target_object
        ).target_expression_compatible:
            continue
        left = _identity_column(relation.target_object_id_expression)
        right = _identity_column(target_object.object_id_expression)
        if left is None or right is None:
            continue
        left_tree, left_column = left
        right_tree, right_column = right
        rewritten = right_tree.transform(
            lambda node, column=left_column: column.copy()
            if isinstance(node, exp.Column) else node
        )
        if rewritten != left_tree:
            continue  # Same values do not authorize a different ID prefix or cast.
        st, sc = left_column.table, left_column.name
        tt, tc = right_column.table, right_column.name
        if (
            st != source_object.source_table
            or tt != target_object.source_table
            or st == tt
            or st not in tables
            or tt not in tables
            or sc not in {c.name for c in tables[st].columns}
            or tables[tt].primary_key != [tc]
        ):
            continue
        key = (st, sc, tt, tc)
        if key in seen or len(seen) >= 3:
            continue
        seen.add(key)
        request = EvidenceRequest(
            request_id=f"identity-{len(seen)}",
            need_id=f"identity-{len(seen)}",
            run_id=state.run_id,
            stage=EvidenceStage.VALIDATION,
            dataset_id=state.dataset_id,
            dataset_hash=state.dataset_provenance.sha256,
            policy_version=policy.policy_version,
            probe_version=policy.probe_version,
            probe_type=EvidenceQuestionType.RELATION_COVERAGE,
            tier=2,
            tables=[st, tt],
            columns={st: [sc], tt: [tc]},
            expected_result_shape=EvidenceResultShape.RELATION_METRICS,
            access_scope=EvidenceAccessScope(run_id=state.run_id),
        )
        record = {"columns": list(key), "verified": False}
        try:
            outcome = service.execute(
                request,
                schema=schema,
                policy=policy,
                budget=budget,
                run_directory=run_directory,
            )
            raw = outcome.raw_result
            if raw and not raw.truncated and len(raw.rows) == 1:
                row = raw.rows[0]
                count = row.get("source_non_null_rows", 0)
                if count > 0 and count == row.get("matched_source_rows"):
                    proof = ForeignKeyInfo(
                        source_table=st,
                        source_columns=[sc],
                        target_table=tt,
                        target_columns=[tc],
                        metadata={
                            "relation_basis": "verified_identity_substitution",
                            "evidence_id": raw.evidence_id,
                            "dataset_hash": raw.dataset_hash,
                            "source_non_null_rows": count,
                        },
                    )
                    proofs.append(proof.model_dump(mode="json"))
                    record.update(
                        verified=True, evidence_id=raw.evidence_id, rows=count
                    )
        except (
            EvidenceBudgetExceeded,
            EvidenceProbeServiceError,
            EvidenceExecutionError,
            EvidenceSecurityError,
        ) as exc:
            record["error"] = str(exc)
        attempts.append(record)
    schema.metadata["verified_identity_pairs"] = proofs
    schema.metadata["identity_evidence_budget"] = budget.snapshot().model_dump(
        mode="json"
    )
    path = run_directory / "evidence" / "identity_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path, json.dumps({"attempts": attempts, "proofs": proofs}, indent=2)
    )
