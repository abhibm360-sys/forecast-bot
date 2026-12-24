"""The GitHub Actions files: secrets, permissions, scheduling and pinned actions."""

from __future__ import annotations

import re

import pytest
import yaml
from conftest import ROOT

FILES = {p.name: p for p in (ROOT / ".github" / "workflows").glob("*.yml")}
SECRET = re.compile(r"\$\{\{\s*secrets\.([A-Z_]+)\s*\}\}")


def load(name):
    data = yaml.safe_load(FILES[name].read_text())
    data["on"] = data.get("on", data.get(True))  # YAML 1.1 reads `on` as true
    return data


def steps(data):
    return [s for job in data["jobs"].values() for s in job["steps"]]


def test_expected_workflows_exist():
    assert set(FILES) == {"forecast.yml", "test-run.yml", "review.yml", "ci.yml"}


@pytest.mark.parametrize("name", sorted(FILES))
def test_actions_are_pinned_to_a_commit(name):
    for step in steps(load(name)):
        if "uses" in step:
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


@pytest.mark.parametrize("name", sorted(FILES))
def test_secrets_appear_only_in_step_env(name):
    data = load(name)
    allowed = {v for s in steps(data) for v in (s.get("env") or {}).values() if isinstance(v, str)}
    for match in SECRET.finditer(FILES[name].read_text()):
        assert any(match.group(0) in v for v in allowed), f"{match.group(1)} is used outside a step's env"
    assert not any("secrets." in str(s.get("run", "")) for s in steps(data))


@pytest.mark.parametrize("name", sorted(FILES))
def test_no_untrusted_trigger_and_no_shell_injection(name):
    data = load(name)
    assert not {"pull_request_target", "pull_request", "issue_comment", "issues"} & set(data["on"])
    assert not any("${{" in str(s.get("run", "")) for s in steps(data)), (
        "expressions go through env, not into the shell"
    )


def test_ci_needs_no_secrets():
    assert not SECRET.search(FILES["ci.yml"].read_text())


def test_forecast_workflow_schedule_and_safety():
    data = load("forecast.yml")
    crons = [c["cron"] for c in data["on"]["schedule"]]
    assert len(crons) >= 3 and "workflow_dispatch" in data["on"]
    minutes = {int(m) for c in crons for m in c.split()[0].split(",")}
    assert 0 not in minutes and 30 not in minutes, "the top of the hour is when GitHub drops most runs"
    assert data["concurrency"]["cancel-in-progress"] is False
    assert data["permissions"] == {"contents": "read"}
    job = next(iter(data["jobs"].values()))
    assert job["timeout-minutes"] <= 90
    checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False


def test_only_the_review_job_may_write():
    for name in FILES:
        perms = load(name)["permissions"]
        assert perms == ({"contents": "write"} if name == "review.yml" else {"contents": "read"})


def test_state_is_saved_even_when_the_run_fails():
    save = [s for s in steps(load("forecast.yml")) if "cache/save" in s.get("uses", "")]
    assert save and save[0]["if"] == "always()"


def test_dependencies_are_installed_from_a_hashed_lock_file():
    lock = (ROOT / "requirements.lock").read_text()
    assert "--hash=sha256:" in lock
    for name in ("forecast.yml", "test-run.yml", "review.yml"):
        assert any(
            "--require-hashes -r requirements.lock" in str(s.get("run", "")) for s in steps(load(name))
        )


def test_readme_documents_every_secret():
    readme = (ROOT / "README.md").read_text()
    names = {m for p in FILES.values() for m in SECRET.findall(p.read_text())}
    assert {"METACULUS_TOKEN", "GEMINI_API_KEY"} <= names
    assert all(f"`{n}`" in readme for n in names)


def test_no_personal_details_in_the_repository():
    for path in ROOT.rglob("*"):
        if (
            path.is_file()
            and ".git/" not in str(path)
            and path.suffix in {".py", ".md", ".toml", ".yml", ".js", ".txt"}
        ):
            text = path.read_text(errors="ignore")
            assert not re.search(
                r"gh[opsur]_[A-Za-z0-9]{30}|github_pat_[A-Za-z0-9_]{30}|AIza[0-9A-Za-z_-]{30}|[\w.]+@gmail\.com",
                text,
            ), path
