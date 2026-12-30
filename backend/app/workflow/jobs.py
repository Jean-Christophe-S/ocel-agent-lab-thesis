"""Small bounded job queue with persistent receipts and explicit crash recovery.

Single backend process only. In-flight jobs are never automatically replayed after
a restart: their provider outcome may be unknown. Accepted run artifacts survive.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import BoundedSemaphore, Lock
from uuid import uuid4

from app.workflow.storage import atomic_write_text


class JobQueue:
    def __init__(self, workers=2, capacity=6):
        self.instance = uuid4().hex
        self.executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="ocel-job"
        )
        self.slots = BoundedSemaphore(capacity)
        self.lock = Lock()
        self.active_runs = set()

    def submit(self, root, run_id, action, payload, operation):
        with self.lock:
            if run_id in self.active_runs:
                raise ValueError("This run already has an active job.")
            if not self.slots.acquire(blocking=False):
                raise ValueError("Job capacity reached; retry after a job finishes.")
            job_id = uuid4().hex
            path = Path(root) / ".jobs" / f"{job_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "job_id": job_id,
                "run_id": run_id,
                "action": action,
                "status": "queued",
                "instance": self.instance,
                "submitted_at": datetime.now(UTC).isoformat(),
                "request": payload,
            }
            try:
                atomic_write_text(path, json.dumps(record, indent=2))
                self.active_runs.add(run_id)
                self.executor.submit(self._execute, path, record, operation)
            except Exception:
                self.active_runs.discard(run_id)
                self.slots.release()
                raise
            return dict(record)

    def _execute(self, path, record, operation):
        try:
            record = {**record, "status": "running"}
            atomic_write_text(path, json.dumps(record, indent=2))
            state = operation()
            record.update(status="finished", run_status=state.status)
        except Exception as exc:
            record.update(status="failed", error=str(exc)[:500])
        finally:
            record["finished_at"] = datetime.now(UTC).isoformat()
            try:
                atomic_write_text(path, json.dumps(record, indent=2))
            finally:
                with self.lock:
                    self.active_runs.discard(record["run_id"])
                    self.slots.release()

    def get(self, root, job_id):
        if len(job_id) != 32 or not job_id.isalnum():
            raise ValueError("Invalid job ID.")
        path = Path(root) / ".jobs" / f"{job_id}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["instance"] != self.instance and record["status"] in {
            "queued",
            "running",
        }:
            record.update(
                status="interrupted",
                error=(
                    "Backend restarted. Provider outcome may be unknown; "
                    "inspect the saved run and explicitly recover it."
                ),
            )
        return record

    def is_interrupted(self, root, run_id):
        if run_id in self.active_runs:
            return False
        records = []
        for path in (Path(root) / ".jobs").glob("*.json"):
            record = self.get(root, path.stem)
            if record["run_id"] == run_id:
                records.append(record)
        return (
            bool(records)
            and max(records, key=lambda item: item["submitted_at"])["status"]
            == "interrupted"
        )


jobs = JobQueue()
