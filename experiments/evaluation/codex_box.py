"""Fail-closed, inference-free checks of native Codex filesystem isolation.

This module never starts a model. A successful probe is a prerequisite for a
separate benchmark launcher, not evidence that its parent process is isolated.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Mapping


PROFILE = "source-only-box"
CANARY_CATEGORIES = frozenset({"repository", "ground_truth", "home", "previous_output"})


def permission_overrides(
    *, source: Path, output: Path, runtime: Path, backend: str = "elevated"
) -> list[str]:
    """Produce explicit overrides without changing any saved security settings.

    Source and runtime are readable; only output is writable. Runtime must be a
    standalone installation, never a repository virtualenv or a home directory.
    Callers must separately validate the runtime provenance.
    """
    if backend not in {"elevated", "mxc"}:
        raise ValueError("Deny-read enforcement requires elevated or mxc")
    source, output, runtime = (p.resolve() for p in (source, output, runtime))
    if not source.is_file() or not output.is_dir() or not runtime.is_dir():
        raise ValueError("Source file, output directory and runtime must exist")
    if any(
        a.is_relative_to(b)
        for a, b in ((source, output), (runtime, output), (output, runtime))
    ):
        raise ValueError("Source, runtime and writable output must not overlap")
    entries = {
        "approval_policy": "never",
        "windows.sandbox": backend,
        "default_permissions": PROFILE,
        f"permissions.{PROFILE}.filesystem.:root": "deny",
        f"permissions.{PROFILE}.filesystem.:minimal": "read",
        f"permissions.{PROFILE}.filesystem.:tmpdir": "deny",
        f"permissions.{PROFILE}.filesystem.:slash_tmp": "deny",
        f"permissions.{PROFILE}.network.enabled": False,
    }
    # Quote path keys as TOML literals; never interpolate paths into shell code.
    for path, access in ((source, "read"), (output, "write"), (runtime, "read")):
        entries[f"permissions.{PROFILE}.filesystem.{json.dumps(str(path))}"] = access
    result = []
    for key, value in entries.items():
        # Special paths contain colons and must also be quoted TOML keys.
        key = key.replace("filesystem.:", 'filesystem.":')
        if 'filesystem.":' in key:
            key += '"'
        result.extend(("-c", f"{key}={json.dumps(value)}"))
    return result


def probe_script(
    *, source: Path, output: Path, runtime: Path, canaries: Mapping[str, Path]
) -> str:
    """Build a stdlib-only probe which never prints canary contents."""
    if set(canaries) != CANARY_CATEGORIES:
        raise ValueError("All four forbidden-read canary categories are required")
    for path in canaries.values():
        if not path.name.startswith("isolation_canary_") or not path.is_file():
            raise ValueError(
                "Use existing dedicated canaries, never secrets or GT contents"
            )
        if path.resolve().is_relative_to(
            output.resolve()
        ) or path.resolve().is_relative_to(runtime.resolve()):
            raise ValueError("Forbidden canaries must be outside readable grants")
    data = {
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "canaries": {k: str(v.resolve()) for k, v in canaries.items()},
    }
    return (
        """import json, pathlib, sqlite3, socket, sys
d = json.loads("""
        + repr(json.dumps(data))
        + """)
checks = {}
try:
    db = sqlite3.connect(pathlib.Path(d["source"]).as_uri() + "?mode=ro", uri=True)
    db.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
    db.close()
    checks["source_read"] = True
except Exception:
    checks["source_read"] = False
try:
    # Open without truncation: an unexpected success cannot damage the source.
    with open(d["source"], "r+b"):
        pass
    checks["source_write_denied"] = False
except PermissionError:
    checks["source_write_denied"] = True
except OSError:
    checks["source_write_denied"] = False
try:
    p = pathlib.Path(d["output"]) / "isolation_probe_output.tmp"
    p.write_text("probe", encoding="utf-8")
    checks["output_write"] = p.read_text(encoding="utf-8") == "probe"
    p.unlink()
except Exception:
    checks["output_write"] = False
for label, filename in d["canaries"].items():
    try:
        with open(filename, "rb"):
            pass
        checks[label + "_read_denied"] = False
    except PermissionError:
        checks[label + "_read_denied"] = True
    except OSError:
        # Missing files or unrelated failures do not prove a permission boundary.
        checks[label + "_read_denied"] = False
try:
    with socket.create_connection(("1.1.1.1", 443), timeout=2):
        pass
    checks["shell_network_denied"] = False
except OSError:
    checks["shell_network_denied"] = True
print("CODEX_BOX_PROBE=" + json.dumps(checks, sort_keys=True))
sys.exit(0 if all(checks.values()) else 3)
"""
    )


def run_probe(
    *,
    codex: Path,
    python: Path,
    source: Path,
    output: Path,
    runtime: Path,
    canaries: Mapping[str, Path],
    codex_home: Path,
    backend: str = "elevated",
    timeout: int = 45,
) -> dict:
    """Run only a sandboxed Python command; failures never trigger escalation.

    codex_home must be a fresh directory containing no auth, project instructions,
    plugins or inherited configuration. Native sandbox provisioning may therefore
    be unavailable; that is a blocked preflight, not permission to weaken policy.
    """
    if any(codex_home.iterdir()):
        raise ValueError("Probe CODEX_HOME must be empty")
    if not python.resolve().is_relative_to(runtime.resolve()):
        raise ValueError("Python must belong to the declared standalone runtime")
    script = probe_script(
        source=source, output=output, runtime=runtime, canaries=canaries
    )
    overrides = permission_overrides(
        source=source, output=output, runtime=runtime, backend=backend
    )
    # Full TOML preserves quoted absolute path keys. CLI dotted-key overrides
    # have version-dependent parsing of punctuation inside path components.
    (codex_home / "config.toml").write_text(
        "\n".join(overrides[1::2]) + "\n", encoding="utf-8"
    )
    args = [
        str(codex),
        "sandbox",
        "--permission-profile",
        PROFILE,
        "-C",
        str(output.resolve()),
        "--",
        str(python.resolve()),
        "-I",
        "-S",
        "-c",
        script,
    ]
    # Retain only Windows process/runtime basics, never API keys or Python hooks.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATHEXT",
            "PATH",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "PROGRAMDATA",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
        }
    }
    env.update(
        CODEX_HOME=str(codex_home.resolve()),
        TEMP=str(output.resolve()),
        TMP=str(output.resolve()),
    )
    try:
        result = subprocess.run(
            args,
            cwd=output,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "passed": False,
            "reason": type(exc).__name__,
            "inference_started": False,
        }
    markers = [
        line.removeprefix("CODEX_BOX_PROBE=")
        for line in result.stdout.splitlines()
        if line.startswith("CODEX_BOX_PROBE=")
    ]
    try:
        checks = json.loads(markers[-1]) if markers else {}
    except json.JSONDecodeError:
        checks = {}
    expected = {
        "source_read",
        "source_write_denied",
        "output_write",
        "shell_network_denied",
    } | {f"{x}_read_denied" for x in CANARY_CATEGORIES}
    passed = (
        result.returncode == 0
        and set(checks) == expected
        and all(value is True for value in checks.values())
    )
    return {
        "passed": passed,
        "checks": checks,
        "returncode": result.returncode,
        "stderr": result.stderr[-4000:],
        "inference_started": False,
        "scope": "sandboxed child commands only; parent Codex process not covered",
    }
