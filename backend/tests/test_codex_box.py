"""Isolation policy and fail-closed probe checks, without model requests."""

import json
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from experiments.evaluation.codex_box import (
    CANARY_CATEGORIES,
    permission_overrides,
    probe_script,
    run_probe,
)


def fixtures(tmp_path):
    source = tmp_path / "input" / "source.sqlite"
    source.parent.mkdir()
    sqlite3.connect(source).close()
    output = tmp_path / "output"
    output.mkdir()
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    canaries = {}
    for label in CANARY_CATEGORIES:
        folder = tmp_path / label
        folder.mkdir()
        canaries[label] = folder / "isolation_canary_probe.txt"
        canaries[label].write_text("dedicated harmless fixture")
    return source, output, runtime, canaries


def test_profile_has_no_broad_read_or_write_grants(tmp_path):
    source, output, runtime, _ = fixtures(tmp_path)
    args = permission_overrides(source=source, output=output, runtime=runtime)
    config = tomllib.loads("\n".join(args[1::2]))
    fs = config["permissions"]["source-only-box"]["filesystem"]
    assert fs == {
        ":root": "deny",
        ":minimal": "read",
        ":tmpdir": "deny",
        ":slash_tmp": "deny",
        str(source.resolve()): "read",
        str(output.resolve()): "write",
        str(runtime.resolve()): "read",
    }
    assert config["approval_policy"] == "never"
    assert config["permissions"]["source-only-box"]["network"]["enabled"] is False


def test_unelevated_backend_and_overlapping_grants_rejected(tmp_path):
    source, output, runtime, _ = fixtures(tmp_path)
    with pytest.raises(ValueError, match="Deny-read"):
        permission_overrides(
            source=source, output=output, runtime=runtime, backend="unelevated"
        )
    with pytest.raises(ValueError, match="overlap"):
        permission_overrides(source=source, output=source.parent, runtime=runtime)


def test_probe_detects_unsandboxed_escape_without_printing_contents(tmp_path):
    source, output, runtime, canaries = fixtures(tmp_path)
    script = probe_script(
        source=source, output=output, runtime=runtime, canaries=canaries
    )
    # Exercise the local denial checks without contacting an external host.
    script = (
        "import socket\n"
        "def offline(*args, **kwargs):\n"
        "    raise OSError('offline test')\n"
        "socket.create_connection = offline\n" + script
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 3
    checks = json.loads(result.stdout.split("CODEX_BOX_PROBE=", 1)[1])
    assert all(checks[f"{label}_read_denied"] is False for label in canaries)
    assert checks["source_write_denied"] is False
    assert "dedicated harmless fixture" not in result.stdout


def test_missing_canary_or_noncanary_file_is_not_a_success(tmp_path):
    source, output, runtime, canaries = fixtures(tmp_path)
    canaries["home"].unlink()
    with pytest.raises(ValueError, match="dedicated canaries"):
        probe_script(source=source, output=output, runtime=runtime, canaries=canaries)


def test_native_sandbox_failure_does_not_retry_or_escalate(tmp_path, monkeypatch):
    source, output, runtime, canaries = fixtures(tmp_path)
    home = tmp_path / "codex-home"
    home.mkdir()
    calls = []

    def fail(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 1, "", "sandbox setup unavailable")

    monkeypatch.setattr(subprocess, "run", fail)
    report = run_probe(
        codex=Path("codex.exe"),
        python=runtime / "python.exe",
        source=source,
        output=output,
        runtime=runtime,
        canaries=canaries,
        codex_home=home,
    )
    assert report["passed"] is False
    assert report["inference_started"] is False
    assert len(calls) == 1
    assert "exec" not in calls[0][0]
    assert "--dangerously-bypass-approvals-and-sandbox" not in calls[0][0]
    assert calls[0][1]["env"]["CODEX_HOME"] == str(home)
