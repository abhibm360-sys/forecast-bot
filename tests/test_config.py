"""The shipped settings must be safe as they are."""

from __future__ import annotations

import pytest
from conftest import ROOT

from forecast_bot.config import ConfigError, load_config


def test_shipped_config_spends_nothing():
    cfg = load_config(env={})
    assert cfg.limits.max_usd == 0
    assert cfg.models and all(m.free for m in cfg.models)
    assert all(m.id.endswith(":free") for m in cfg.models if m.provider == "openrouter")


def test_shipped_config_targets_the_right_contests():
    cfg = load_config(env={})
    enabled = [t.slug for t in cfg.tournaments if t.enabled]
    assert enabled == ["spring-futureeval-2027", "minibench"]
    assert cfg.tournaments[0].project_id == 33232, "the number survives a change of the address"
    assert cfg.test_tournament == "bot-testing-area"
    mantic = [t for t in cfg.tournaments if t.platform == "mantic"]
    assert mantic and not any(t.enabled for t in mantic), "unverified terms, so it stays off"


def test_every_role_has_a_model_and_a_backup():
    cfg = load_config(env={})
    for role, least in (("agent", 2), ("forecast", 3)):   # no free Google Search grounding for new projects, so no search model
        assert sum(role in m.roles for m in cfg.models) >= least


def test_keys_come_only_from_the_environment():
    cfg = load_config(env={"METACULUS_TOKEN": " abc ", "GEMINI_API_KEY": "g", "OPENROUTER_API_KEY": ""})
    assert cfg.keys == {"metaculus": "abc", "gemini": "g"}
    assert "abc" not in repr(cfg), "secrets must not leak through logging of the settings"
    text = (ROOT / "config.toml").read_text().lower()
    assert "token =" not in text and "api_key =" not in text


def test_placeholders_do_not_count_as_keys():
    assert load_config(env={"METACULUS_TOKEN": "REPLACE_ME"}).keys == {}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("max_usd = 0.0", "max_usd = -1", "max_usd"),
        ("[limits]", "[limits]\ntypo_setting = 3", "typo_setting"),
        ("min_members = 3", "min_members = 0", "min_members"),
    ],
)
def test_mistakes_in_the_file_are_reported(tmp_path, old, new, message):
    text = (ROOT / "config.toml").read_text()
    assert old in text
    path = tmp_path / "config.toml"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        load_config(path, env={})
