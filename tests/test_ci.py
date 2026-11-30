"""The CI workflows: one job per platform with the engine cached by its fingerprint, and the weekly run's retry."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from textblast.engine.build import BuildOptions, fingerprint, resolve_openmp
from textblast.engine.versions import DEFAULT_VERSION, get_release

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"
RETRY = REPO / ".github" / "workflows" / "retry.yml"
KEY_SCRIPT = REPO / ".github" / "scripts" / "engine_key.py"

pytestmark = pytest.mark.skipif(not WORKFLOW.is_file(), reason="no .github folder (e.g. tests from the sdist)")


def test_engine_key_is_the_fingerprint(tmp_path: Path) -> None:
    output = tmp_path / "github_output"
    env = {**os.environ, "GITHUB_OUTPUT": str(output), "TEXTBLAST_CACHE": str(tmp_path / "cache")}
    subprocess.run([sys.executable, str(KEY_SCRIPT)], check=True, capture_output=True, env=env)
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    expected = fingerprint(get_release(DEFAULT_VERSION), BuildOptions(resolve_openmp("auto"), "restricted"))
    assert values["fingerprint"] == expected
    assert values["key"] == f"engine-{DEFAULT_VERSION}-{expected}"
    assert values["engine_dir"] == str(tmp_path / "cache" / "engine" / f"{DEFAULT_VERSION}-{expected}")
    assert values["tarball"] == str(tmp_path / "cache" / "src" / get_release(DEFAULT_VERSION).tarball_name)


def test_one_job_per_platform_with_its_engine_cache() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    caches = [
        step["with"]
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/cache/")
    ]
    assert len(caches) == 2  # restore and save, in `tests`
    assert len({(c["key"], c["path"]) for c in caches}) == 1
    tests = workflow["jobs"]["tests"]
    assert "needs" not in tests  # the platforms don't wait for each other
    assert "python" not in tests["strategy"]["matrix"]  # one runner per platform, for both Python versions


def test_tests_run_on_the_oldest_and_the_newest_python() -> None:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["tests"]["steps"]
    versions = [s["with"]["python-version"] for s in steps if s.get("uses", "").startswith("actions/setup-python@")]
    minimum = re.search(r'requires-python = ">=(3\.\d+)"', (REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert minimum is not None
    assert versions[0] == minimum.group(1)
    assert len(versions) == 2


def test_retry_acts_only_on_the_weekly_run() -> None:
    ci = yaml.safe_load(WORKFLOW.read_text())
    retry = yaml.safe_load(RETRY.read_text())
    # YAML 1.1 reads the key `on` as True.
    assert ci[True]["schedule"]
    assert retry[True]["workflow_run"]["workflows"] == [ci["name"]]
    assert retry["permissions"] == {"actions": "write"}
    condition = retry["jobs"]["rerun"]["if"]
    for part in ("event == 'schedule'", "head_branch == 'main'", "conclusion == 'failure'", "run_attempt < 3"):
        assert part in condition
    assert not any("actions/checkout" in step.get("uses", "") for step in retry["jobs"]["rerun"]["steps"])
