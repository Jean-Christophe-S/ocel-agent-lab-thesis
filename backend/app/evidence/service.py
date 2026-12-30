from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from app.datasets.manager import DatasetManager
from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceBudgetRequest,
    EvidenceCacheStatus,
    EvidencePolicy,
    EvidenceProbeExecution,
    EvidenceProbeStatus,
    EvidenceRequest,
    EvidenceResourceUsage,
    RawProbeResult,
    StatisticalEvidenceSummary,
)
from app.evidence.probes import DeterministicProbeCompiler, EvidenceProbeCompilerError
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.evidence.sql_sandbox import (
    EvidenceDatasetChangedError,
    EvidenceExecutionError,
    EvidenceSecurityError,
    EvidenceSQLSandbox,
)
from app.evidence.store import EvidenceStore
from app.evidence.summaries import DeterministicProbeSummarizer
from app.workflow.storage import atomic_write_text


class EvidenceProbeServiceError(RuntimeError):
    pass


def is_recoverable_probe_failure(exc: Exception) -> bool:
    """Only known bounded SQL failures are diagnostic feedback, never proof."""
    return (
        isinstance(exc, EvidenceExecutionError)
        and not isinstance(exc, EvidenceDatasetChangedError)
        and exc.code in {"query_timeout", "query_execution_failed"}
    )


@dataclass(frozen=True)
class EvidenceProbeOutcome:
    execution: EvidenceProbeExecution
    summary: StatisticalEvidenceSummary
    raw_result: RawProbeResult | None


class EvidenceProbeService:
    """Execute compiler-owned probes with hard budgets and run-owned artifacts."""

    def __init__(
        self,
        *,
        datasets: DatasetManager,
        sandbox: EvidenceSQLSandbox,
        store: EvidenceStore,
        compiler: DeterministicProbeCompiler | None = None,
        summarizer: DeterministicProbeSummarizer | None = None,
    ) -> None:
        self.datasets = datasets
        self.sandbox = sandbox
        self.store = store
        self.compiler = compiler or DeterministicProbeCompiler()
        self.summarizer = summarizer or DeterministicProbeSummarizer()

    def execute(
        self,
        request: EvidenceRequest,
        *,
        schema,
        policy: EvidencePolicy,
        budget: EvidenceBudgetTracker,
        run_directory: Path,
    ) -> EvidenceProbeOutcome:
        if not policy.enabled:
            raise EvidenceProbeServiceError("Database evidence is disabled by policy.")
        if request.policy_version != policy.policy_version:
            raise EvidenceProbeServiceError("Evidence policy versions do not match.")
        if request.probe_version != policy.probe_version:
            raise EvidenceProbeServiceError("Evidence probe versions do not match.")
        if budget.policy != policy:
            raise EvidenceProbeServiceError("Evidence budget and policy do not match.")

        request_signature = evidence_request_signature(request)
        artifact_directory = _artifact_directory(run_directory, request_signature)
        _write_artifact(artifact_directory / "request.json", request)
        try:
            query = self.compiler.compile(request, schema, policy)
        except EvidenceProbeCompilerError as exc:
            # Invalid typed requests are rejected before any SQL or reservation.
            # Persist the rejection so coordinators can stop optional exploration
            # without disguising a compiler-contract failure as acquired evidence.
            failed = _execution(
                request=request,
                request_signature=request_signature,
                query_signature=None,
                status=EvidenceProbeStatus.FAILED,
                cache_status=EvidenceCacheStatus.MISS,
                evidence_id=None,
                summary_id=None,
                budget=budget,
                actual=EvidenceResourceUsage(),
                artifact_paths=["request.json", "execution.json"],
                error_code=exc.code,
            )
            _write_artifact(artifact_directory / "execution.json", failed)
            raise
        validated = self.sandbox.validate(query, policy)
        database_path = self._verified_source(request)
        # A compiler change must not relabel an old summary as a new query.
        # Access boundaries and the stable logical request identity stay intact.
        cache_identity = stable_signature(
            {
                "request_signature": request_signature,
                "query_signature": validated.query_signature,
            }
        )

        summary_key = self.store.cache_key(
            request_signature=stable_signature({
                "probe_cache_identity": cache_identity,
                "summarizer_version": self.summarizer.VERSION,
            }),
            dataset_hash=request.dataset_hash,
            policy=policy,
            kind="statistics",
            scope=request.access_scope,
        )
        summary = self.store.get_summary(
            summary_key,
            request.access_scope,
            policy,
            run_directory=run_directory,
        )
        if summary is not None:
            budget.record_cache(hit=True)
            execution = _execution(
                request=request,
                request_signature=request_signature,
                query_signature=validated.query_signature,
                status=EvidenceProbeStatus.CACHE_HIT,
                cache_status=EvidenceCacheStatus.HIT,
                evidence_id=summary.evidence_id,
                summary_id=summary.summary_id,
                budget=budget,
                actual=EvidenceResourceUsage(),
                artifact_paths=[
                    "request.json",
                    "summary.json",
                    "cache_reuse.json",
                ],
            )
            _write_artifact(artifact_directory / "summary.json", summary)
            _write_artifact(artifact_directory / "cache_reuse.json", execution)
            return _registered_outcome(schema, request, execution, summary, None)

        raw_key = self.store.cache_key(
            request_signature=cache_identity,
            dataset_hash=request.dataset_hash,
            policy=policy,
            kind="raw",
            scope=request.access_scope,
        )
        cached_raw = self.store.get_raw(
            raw_key,
            request.access_scope,
            policy,
            run_directory=run_directory,
        )
        if cached_raw is not None:
            budget.record_cache(hit=True)
            summary = self.summarizer.summarize(cached_raw)
            self.store.put_summary(
                summary_key,
                request.access_scope,
                policy,
                summary,
            )
            execution = _execution(
                request=request,
                request_signature=request_signature,
                query_signature=validated.query_signature,
                status=EvidenceProbeStatus.CACHE_HIT,
                cache_status=EvidenceCacheStatus.HIT,
                evidence_id=cached_raw.evidence_id,
                summary_id=summary.summary_id,
                budget=budget,
                actual=EvidenceResourceUsage(),
                artifact_paths=[
                    "request.json",
                    "raw_result.json",
                    "summary.json",
                    "cache_reuse.json",
                ],
            )
            _write_artifact(artifact_directory / "raw_result.json", cached_raw)
            _write_artifact(artifact_directory / "summary.json", summary)
            _write_artifact(artifact_directory / "cache_reuse.json", execution)
            return _registered_outcome(schema, request, execution, summary, cached_raw)

        budget.record_cache(hit=False)
        reservation_id = f"reservation-{request_signature.removeprefix('sha256:')[:24]}"
        reservation = _reservation(request.budget_request, policy)
        try:
            budget.reserve(reservation_id, request_signature, reservation)
        except Exception as exc:
            failed = _execution(
                request=request,
                request_signature=request_signature,
                query_signature=validated.query_signature,
                status=EvidenceProbeStatus.FAILED,
                cache_status=EvidenceCacheStatus.MISS,
                evidence_id=None,
                summary_id=None,
                budget=budget,
                actual=EvidenceResourceUsage(),
                artifact_paths=["request.json", "execution.json"],
                error_code=_error_code(exc),
            )
            _write_artifact(artifact_directory / "execution.json", failed)
            raise
        actual = EvidenceResourceUsage()
        started = monotonic()
        execution_returned = False
        try:
            evidence_id = f"evidence-{request_signature.removeprefix('sha256:')[:24]}"
            raw = self.sandbox.execute(
                database_path,
                query,
                policy,
                request_id=request.request_id,
                request_signature=request_signature,
                evidence_id=evidence_id,
                expected_dataset_hash=request.dataset_hash,
            )
            execution_returned = True
            actual = EvidenceResourceUsage(
                queries=1,
                database_milliseconds=raw.database_milliseconds,
                rows=raw.rows_returned,
                bytes=raw.bytes_returned,
                cells=raw.cells_returned,
            )
            budget.consume(reservation_id, actual)
        except Exception as exc:
            if not execution_returned and is_recoverable_probe_failure(exc):
                actual = EvidenceResourceUsage(
                    queries=1,
                    database_milliseconds=max(0, int((monotonic() - started) * 1_000)),
                )
                try:
                    budget.consume(reservation_id, actual)
                except EvidenceBudgetExceeded:
                    # Keep the reservation if clock overrun exceeds admission.
                    # Releasing it would let failed work consume unlimited time.
                    # The execution record still reports the measured usage.
                    pass
            elif not execution_returned:
                budget.release(reservation_id)
            failed = _execution(
                request=request,
                request_signature=request_signature,
                query_signature=validated.query_signature,
                status=EvidenceProbeStatus.FAILED,
                cache_status=EvidenceCacheStatus.MISS,
                evidence_id=None,
                summary_id=None,
                budget=budget,
                actual=actual,
                artifact_paths=["request.json", "execution.json"],
                error_code=_error_code(exc),
            )
            _write_artifact(artifact_directory / "execution.json", failed)
            raise

        summary = self.summarizer.summarize(raw)
        raw_stored = self.store.put_raw(
            raw_key,
            request.access_scope,
            policy,
            raw,
        )
        summary_stored = self.store.put_summary(
            summary_key,
            request.access_scope,
            policy,
            summary,
        )
        cache_status = (
            EvidenceCacheStatus.STORED
            if raw_stored or summary_stored
            else EvidenceCacheStatus.MISS
        )
        execution = _execution(
            request=request,
            request_signature=request_signature,
            query_signature=validated.query_signature,
            status=EvidenceProbeStatus.COMPLETED,
            cache_status=cache_status,
            evidence_id=raw.evidence_id,
            summary_id=summary.summary_id,
            budget=budget,
            actual=actual,
            artifact_paths=[
                "request.json",
                "raw_result.json",
                "summary.json",
                "execution.json",
            ],
        )
        _write_artifact(artifact_directory / "raw_result.json", raw)
        _write_artifact(artifact_directory / "summary.json", summary)
        _write_artifact(artifact_directory / "execution.json", execution)
        return _registered_outcome(schema, request, execution, summary, raw)

    def _verified_source(self, request: EvidenceRequest) -> Path:
        metadata = self.datasets.load_metadata(request.dataset_id)
        path = self.datasets.resolve_source_path(metadata).resolve()
        return self.sandbox.verify_dataset_source(path, request.dataset_hash)


def _reservation(
    requested: EvidenceBudgetRequest,
    policy: EvidencePolicy,
) -> EvidenceBudgetRequest:
    return EvidenceBudgetRequest(
        queries=max(1, requested.queries),
        database_milliseconds=max(
            policy.query_timeout_milliseconds,
            requested.database_milliseconds,
        ),
        rows=max(policy.max_rows_per_query, requested.rows),
        bytes=max(policy.max_bytes_per_query, requested.bytes),
        cells=max(policy.max_cells_per_query, requested.cells),
        prompt_tokens=requested.prompt_tokens,
        provider_calls=requested.provider_calls,
        provider_worst_case_usd=requested.provider_worst_case_usd,
    )


def _registered_outcome(schema, request, execution, summary, raw):
    from app.evidence.registry import register_probe_outcome

    outcome = EvidenceProbeOutcome(execution, summary, raw)
    register_probe_outcome(schema, request, outcome)
    return outcome


def _execution(
    *,
    request: EvidenceRequest,
    request_signature: str,
    query_signature: str | None,
    status: EvidenceProbeStatus,
    cache_status: EvidenceCacheStatus,
    evidence_id: str | None,
    summary_id: str | None,
    budget: EvidenceBudgetTracker,
    actual: EvidenceResourceUsage,
    artifact_paths: list[str],
    error_code: str | None = None,
) -> EvidenceProbeExecution:
    payload = {
        "request_signature": request_signature,
        "query_signature": query_signature,
        "status": status,
        "evidence_id": evidence_id,
        "summary_id": summary_id,
    }
    return EvidenceProbeExecution(
        execution_id=(
            f"execution-{stable_signature(payload).removeprefix('sha256:')[:24]}"
        ),
        request_id=request.request_id,
        request_signature=request_signature,
        query_signature=query_signature,
        status=status,
        cache_status=cache_status,
        evidence_id=evidence_id,
        summary_id=summary_id,
        actual_usage=actual,
        budget_ledger=budget.snapshot(),
        remaining_budget=budget.remaining(),
        artifact_paths=artifact_paths,
        error_code=error_code,
    )


def _artifact_directory(run_directory: Path, request_signature: str) -> Path:
    run_root = run_directory.resolve()
    destination = (
        run_root
        / "evidence"
        / "probes"
        / request_signature.removeprefix("sha256:")[:24]
    ).resolve()
    if destination == run_root or not destination.is_relative_to(run_root):
        raise EvidenceProbeServiceError("Evidence artifact path escapes the run.")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _write_artifact(path: Path, artifact) -> None:
    atomic_write_text(path, artifact.to_json() + "\n")


def _error_code(exc: Exception) -> str:
    if isinstance(exc, (EvidenceSecurityError, EvidenceExecutionError)):
        return exc.code
    if isinstance(exc, EvidenceBudgetExceeded):
        return f"budget_{exc.resource}"
    return type(exc).__name__
