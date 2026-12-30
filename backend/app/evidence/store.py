import json
import time
from pathlib import Path
from typing import Literal, TypeVar

from app.domain.models import ArtifactModel
from app.evidence.models import (
    EvidenceAccessScope,
    EvidenceCacheStatus,
    EvidencePolicy,
    RawProbeResult,
    StatisticalEvidenceSummary,
)
from app.evidence.signatures import stable_signature
from app.workflow.storage import atomic_write_text

TArtifact = TypeVar("TArtifact", bound=ArtifactModel)


class EvidenceStoreError(RuntimeError):
    pass


class EvidenceStore:
    """Version-isolated evidence cache with run-owned cache-hit snapshots."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()

    @staticmethod
    def cache_key(
        *,
        request_signature: str,
        dataset_hash: str,
        policy: EvidencePolicy,
        kind: Literal["raw", "statistics"],
        scope: EvidenceAccessScope,
    ) -> str:
        boundary = (
            scope.raw_boundary if kind == "raw" else scope.statistics_boundary
        )
        return stable_signature(
            {
                "request_signature": request_signature,
                "dataset_hash": dataset_hash,
                "policy_version": policy.policy_version,
                "probe_version": policy.probe_version,
                "summary_version": (
                    policy.summary_version if kind == "statistics" else None
                ),
                "kind": kind,
                "boundary": boundary,
            }
        )

    def get_raw(
        self,
        cache_key: str,
        scope: EvidenceAccessScope,
        policy: EvidencePolicy,
        *,
        run_directory: Path | None = None,
    ) -> RawProbeResult | None:
        if not policy.cache_enabled or not policy.cache_raw_results:
            return None
        path = self._entry_path("raw", scope.raw_boundary, cache_key)
        result = self._read(path, RawProbeResult, policy)
        if result is None:
            return None
        hit = result.model_copy(update={"cache_status": EvidenceCacheStatus.HIT})
        if run_directory is not None:
            self._copy_hit(run_directory, hit)
        return hit

    def put_raw(
        self,
        cache_key: str,
        scope: EvidenceAccessScope,
        policy: EvidencePolicy,
        result: RawProbeResult,
    ) -> bool:
        if not policy.cache_enabled or not policy.cache_raw_results:
            return False
        stored = result.model_copy(update={"cache_status": EvidenceCacheStatus.STORED})
        self._write(
            self._entry_path("raw", scope.raw_boundary, cache_key),
            stored,
            policy,
        )
        return True

    def get_summary(
        self,
        cache_key: str,
        scope: EvidenceAccessScope,
        policy: EvidencePolicy,
        *,
        run_directory: Path | None = None,
    ) -> StatisticalEvidenceSummary | None:
        if not policy.cache_enabled or not policy.cache_statistics:
            return None
        path = self._entry_path(
            "statistics",
            scope.statistics_boundary,
            cache_key,
        )
        result = self._read(path, StatisticalEvidenceSummary, policy)
        if result is not None and run_directory is not None:
            self._copy_hit(run_directory, result)
        return result

    def put_summary(
        self,
        cache_key: str,
        scope: EvidenceAccessScope,
        policy: EvidencePolicy,
        summary: StatisticalEvidenceSummary,
    ) -> bool:
        if not policy.cache_enabled or not policy.cache_statistics:
            return False
        self._write(
            self._entry_path(
                "statistics",
                scope.statistics_boundary,
                cache_key,
            ),
            summary,
            policy,
        )
        return True

    def prune(self, policy: EvidencePolicy) -> int:
        cache_root = self.root / "cache"
        if not cache_root.exists():
            return 0
        removed = 0
        now = time.time()
        files = sorted(
            (path for path in cache_root.rglob("*.json") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
        )
        for path in list(files):
            if now - path.stat().st_mtime > policy.cache_ttl_seconds:
                self._safe_unlink(path)
                files.remove(path)
                removed += 1
        total = sum(path.stat().st_size for path in files)
        while files and total > policy.cache_max_bytes:
            oldest = files.pop(0)
            size = oldest.stat().st_size
            self._safe_unlink(oldest)
            total -= size
            removed += 1
        return removed

    def clear(self) -> int:
        """Safely delete cache entries but retain run-owned evidence artifacts."""
        cache_root = self.root / "cache"
        if not cache_root.exists():
            return 0
        files = [path for path in cache_root.rglob("*.json") if path.is_file()]
        for path in files:
            self._safe_unlink(path)
        return len(files)

    def _entry_path(self, kind: str, boundary: str, cache_key: str) -> Path:
        # Keep Windows paths comfortably below legacy MAX_PATH while retaining
        # 96 bits for boundary isolation and 128 bits for cache identity.
        boundary_id = stable_signature(boundary).removeprefix("sha256:")[:24]
        key = _signature_filename(cache_key)
        return self.root / "cache" / kind / boundary_id / f"{key}.json"

    def _read(
        self,
        path: Path,
        artifact_type: type[TArtifact],
        policy: EvidencePolicy,
    ) -> TArtifact | None:
        if not path.is_file():
            return None
        if time.time() - path.stat().st_mtime > policy.cache_ttl_seconds:
            self._safe_unlink(path)
            return None
        try:
            return artifact_type.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._safe_unlink(path)
            return None

    def _write(
        self,
        path: Path,
        artifact: ArtifactModel,
        policy: EvidencePolicy,
    ) -> None:
        payload = artifact.to_json() + "\n"
        payload_size = len(payload.encode("utf-8"))
        if payload_size > policy.cache_max_bytes:
            raise EvidenceStoreError(
                "Evidence cache entry exceeds the cache size limit."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, payload)
        self.prune(policy)

    def _copy_hit(self, run_directory: Path, artifact: ArtifactModel) -> None:
        destination_root = (run_directory / "evidence" / "cache_hits").resolve()
        run_root = run_directory.resolve()
        if (
            destination_root == run_root
            or not destination_root.is_relative_to(run_root)
        ):
            raise EvidenceStoreError("Cache-hit destination escapes its run directory.")
        destination_root.mkdir(parents=True, exist_ok=True)
        artifact_id = stable_signature(
            json.loads(artifact.model_dump_json())
        ).removeprefix("sha256:")
        atomic_write_text(
            destination_root / f"{artifact_id}.json",
            artifact.to_json() + "\n",
        )

    def _safe_unlink(self, path: Path) -> None:
        cache_root = (self.root / "cache").resolve()
        resolved = path.resolve()
        if resolved == cache_root or not resolved.is_relative_to(cache_root):
            raise EvidenceStoreError("Refusing to delete outside the evidence cache.")
        resolved.unlink(missing_ok=True)


def _signature_filename(value: str) -> str:
    if not value.startswith("sha256:") or len(value) != 71:
        raise ValueError("Evidence cache keys must be SHA-256 signatures.")
    return value.removeprefix("sha256:")[:32]
