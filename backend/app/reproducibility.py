import subprocess
from pathlib import Path

from app.config import REPO_ROOT


def get_git_commit_hash(repo_root: Path | str = REPO_ROOT) -> str | None:
    """Return the current git commit hash if it can be read safely."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(repo_root),
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0:
        return None

    commit_hash = result.stdout.strip()
    return commit_hash or None
