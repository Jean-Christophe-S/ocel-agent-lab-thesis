"""Result-first wall-time accounting; never relax semantic or resource gates."""

from datetime import UTC, datetime, timedelta

TARGET_SECONDS = 1800
FINALIZATION_SECONDS = 1500
GUIDANCE = (
    "The user prefers a valid result near the 30-minute time goal. Within the "
    "requested stage and exact response schema, prefer completing the currently "
    "supported scope over optional further exploration. Finalize only if its "
    "mandatory technical and evidence requirements are satisfied. Disclose "
    "remaining omissions and uncertainty; never invent support, erase blockers, "
    "or claim complete coverage to meet time. If safe completion still needs "
    "work, return the required typed response for honest continuation. Overtime "
    "is allowed and recorded separately."
)


def time_goal(started_at: str) -> str:
    return (
        datetime.fromisoformat(started_at) + timedelta(seconds=TARGET_SECONDS)
    ).isoformat()


def time_accounting(started_at: str, finished_at: str | None = None) -> dict:
    end = datetime.fromisoformat(finished_at) if finished_at else datetime.now(UTC)
    elapsed = max(0.0, (end - datetime.fromisoformat(started_at)).total_seconds())
    return {
        "target_seconds": TARGET_SECONDS,
        "wall_seconds": elapsed,
        "overtime_seconds": max(0.0, elapsed - TARGET_SECONDS),
        "target_exceeded": elapsed > TARGET_SECONDS,
        "abort_at_target": False,
    }


def finalization_guidance(started_at: str, *, now: str | None = None) -> str | None:
    elapsed = time_accounting(started_at, now)["wall_seconds"]
    return GUIDANCE if elapsed >= FINALIZATION_SECONDS else None
