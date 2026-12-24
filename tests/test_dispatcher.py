"""The optional Cloudflare timer, run under Node with a fake network."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from conftest import ROOT

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")

HARNESS = """
import worker from %s;
const calls = [];
globalThis.fetch = async (url, init) => { calls.push({url, init}); return new Response(null, {status: %d}); };
let error = null;
try { await worker.scheduled({}, %s); } catch (e) { error = String(e); }
console.log(JSON.stringify({calls, error}));
"""


def fire(tmp_path, status=204, env=None):
    env = env or {"GITHUB_TOKEN": "tok", "GITHUB_REPO": "me/forecast-bot"}
    script = tmp_path / "run.mjs"
    module = tmp_path / "worker.mjs"
    module.write_text((ROOT / "dispatcher" / "worker.js").read_text())
    script.write_text(HARNESS % (json.dumps(module.as_uri()), status, json.dumps(env)))
    return json.loads(
        subprocess.run(["node", script], capture_output=True, text=True, check=True, timeout=30).stdout
    )


def test_it_starts_the_forecast_workflow(tmp_path):
    out = fire(tmp_path)
    assert out["error"] is None
    call = out["calls"][0]
    assert (
        call["url"]
        == "https://api.github.com/repos/me/forecast-bot/actions/workflows/forecast.yml/dispatches"
    )
    assert call["init"]["headers"]["Authorization"] == "Bearer tok" and json.loads(call["init"]["body"]) == {
        "ref": "main"
    }


def test_failures_are_visible_but_do_not_leak_the_token(tmp_path):
    out = fire(tmp_path, status=401)
    assert "401" in out["error"] and "tok" not in out["error"].replace("token", "")
