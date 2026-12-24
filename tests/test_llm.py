"""Model calls: request shape, retries with backoff, quota handling, fall-over between models."""

from __future__ import annotations

import pytest
from fakes import DropConnection, FakeLLM, gemini_429, gemini_reply

from forecast_bot.budget import Budget, Limits, Model
from forecast_bot.llm import LLM, NoModelAvailable
from forecast_bot.state import State

FIRST = Model(
    id="gemini-first", provider="gemini", roles=("agent", "forecast"), rpm=100, daily=50, thinking="high"
)
SECOND = Model(id="gemini-second", provider="gemini", roles=("forecast",), rpm=100, daily=50)
OPEN = Model(id="vendor/model:free", provider="openrouter", roles=("forecast",), rpm=100, daily=50)
SEARCH = Model(id="gemini-search", provider="gemini", roles=("search",), rpm=100, daily=50)


@pytest.fixture
def build(llm_server, clock):
    def make(models=(FIRST, SECOND), script=None, state=None, keys=None, **limits):
        if script:
            llm_server.script = script
        budget = Budget(Limits(**limits), state or State(None), clock)
        return LLM(
            list(models),
            keys or {"gemini": FakeLLM.KEY, "openrouter": "or-key-123456"},
            budget,
            clock,
            endpoints={"gemini": llm_server.url + "/v1beta", "openrouter": llm_server.url + "/api/v1"},
        )

    return make


ASK = [{"role": "user", "text": "What is the chance?"}]


def test_gemini_request_shape(build, llm_server):
    llm = build(script=lambda m, p, b: gemini_reply("fine", thoughts="secret thinking"))
    history = [*ASK, {"role": "assistant", "text": "earlier"}, {"role": "user", "text": "again"}]
    reply = llm.complete("agent", "be careful", history)
    assert reply.text == "fine", "thinking parts are not part of the answer"
    assert (reply.model, reply.prompt_tokens, reply.output_tokens) == ("gemini-first", 100, 50)
    req = llm_server.requests[0]
    assert "key" not in req["query"] and req["headers"]["x-goog-api-key"] == FakeLLM.KEY
    body = req["body"]
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["systemInstruction"]["parts"][0]["text"] == "be careful"
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "high"}
    assert "tools" not in body and body["generationConfig"]["responseMimeType"] == "application/json"


PYTHON = "You can run Python."


def code_reply(text, reason="STOP"):
    """What the API returns after running code: the code, its output and the answer are separate parts."""
    reply = gemini_reply(text)
    candidate = reply["candidates"][0]
    candidate["content"]["parts"] = [
        {"executableCode": {"language": "PYTHON", "code": "print({'not': 'the answer'})"}},
        {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": '{"not": "the answer"}'}},
        *([{"text": text}] if text else []),
    ]
    candidate["finishReason"] = reason
    return reply


def test_python_runs_at_google_and_only_the_final_text_counts(build, llm_server):
    llm = build(script=lambda m, p, b: code_reply("final"))
    reply = llm.complete("forecast", "be careful", ASK, python=PYTHON)
    assert reply.text == "final" and reply.python
    body = llm_server.requests[0]["body"]
    assert body["tools"] == [{"code_execution": {}}] and "responseMimeType" not in body["generationConfig"]
    assert body["systemInstruction"]["parts"][0]["text"] == f"be careful\n\n{PYTHON}"


def test_a_model_that_refuses_python_is_asked_without_it_from_then_on(build, llm_server):
    refusal = 400, {"error": {"code": 400, "message": "The requested feature is not supported here."}}
    llm = build([FIRST], script=lambda m, p, b: refusal if b.get("tools") else "plain")
    for _ in range(2):
        reply = llm.complete("forecast", "s", ASK, python=PYTHON)
        assert reply.text == "plain" and not reply.python
    assert [bool(r["body"].get("tools")) for r in llm_server.requests] == [True, False, False]
    assert PYTHON not in llm_server.requests[1]["body"]["systemInstruction"]["parts"][0]["text"], (
        "a model without the tool must not be told that it has one"
    )


def test_a_python_run_without_an_answer_is_repeated_without_it(build, llm_server):
    def script(model, prompt, body):
        return code_reply("", reason="TOO_MANY_TOOL_CALLS") if body.get("tools") else "plain"

    llm = build([FIRST], script=script)
    assert llm.complete("forecast", "s", ASK, python=PYTHON).text == "plain"
    llm.complete("forecast", "s", ASK, python=PYTHON)
    asked = [bool(r["body"].get("tools")) for r in llm_server.requests]
    assert asked == [True, False, True, False], "one failed run is not a refusal"


def test_other_providers_are_never_offered_python(build, llm_server):
    llm = build([OPEN], script=lambda m, p, b: "ok")
    assert not llm.complete("forecast", "sys", ASK, python=PYTHON).python
    body = llm_server.requests[0]["body"]
    assert "tools" not in body and PYTHON not in body["messages"][0]["content"]
    llm = build([OPEN, FIRST], script=lambda m, p, b: "" if m == OPEN.id else "next")
    assert llm.complete("forecast", "sys", ASK, python=PYTHON).text == "next"
    assert llm_server.count("POST", "/chat/completions") == 2, "nothing to repeat without Python there"


def test_openrouter_request_shape_and_free_only(build, llm_server):
    llm = build([OPEN], script=lambda m, p, b: "ok")
    assert llm.complete("forecast", "sys", ASK).text == "ok"
    req = llm_server.requests[0]
    assert req["headers"]["authorization"] == "Bearer or-key-123456"
    assert req["body"]["messages"][0] == {"role": "system", "content": "sys"}


def test_a_model_without_the_free_suffix_is_never_called_on_openrouter(build, llm_server):
    paid = Model(id="vendor/frontier", provider="openrouter", roles=("forecast",))
    with pytest.raises(NoModelAvailable):
        build([paid]).complete("forecast", "s", ASK)
    assert llm_server.requests == []


def test_models_without_a_key_are_ignored(build):
    llm = build([FIRST, OPEN], keys={"gemini": FakeLLM.KEY})
    assert [m.id for m in llm.available("forecast")] == ["gemini-first"]


def test_server_errors_are_retried_with_growing_waits(build, llm_server, clock):
    llm = build(script=lambda m, p, b: "ok")
    llm_server.fault("gemini-first", (503, {"error": {"message": "overloaded"}}), (500, {}), DropConnection)
    assert llm.complete("agent", "s", ASK).text == "ok"
    assert llm_server.count("POST", "gemini-first") == 4
    assert len(clock.slept) == 3 and clock.slept[0] < clock.slept[1] < clock.slept[2]


def test_after_repeated_failures_the_next_model_takes_over(build, llm_server):
    llm = build(script=lambda m, p, b: f"from {m}")
    llm_server.fault("gemini-first", *[(503, {})] * 10)
    assert llm.complete("forecast", "s", ASK).text == "from gemini-second"


def test_per_minute_limit_waits_as_long_as_the_server_asks(build, llm_server, clock):
    llm = build(script=lambda m, p, b: f"from {m}")
    llm_server.fault("gemini-first", gemini_429("minute", "17s"))
    assert llm.complete("agent", "s", ASK).text == "from gemini-first"
    assert 17 <= sum(clock.slept) <= 25


def test_daily_quota_switches_model_at_once_and_is_remembered(build, llm_server, clock):
    state = State(None)
    llm = build(script=lambda m, p, b: f"from {m}", state=state)
    llm_server.fault("gemini-first", gemini_429("day", "40000s"))
    assert llm.complete("forecast", "s", ASK).text == "from gemini-second"
    assert sum(clock.slept) == 0
    llm.complete("forecast", "s", ASK)
    assert llm_server.count("POST", "gemini-first") == 1, "an exhausted model is not asked again today"


def test_unsupported_thinking_setting_is_dropped_not_fatal(build, llm_server):
    llm = build(script=lambda m, p, b: "ok")
    llm_server.fault(
        "gemini-first", (400, {"error": {"message": "Thinking level is not supported for this model."}})
    )
    assert llm.complete("agent", "s", ASK).text == "ok"
    assert "thinkingConfig" not in llm_server.requests[-1]["body"]["generationConfig"]
    llm.complete("agent", "s", ASK)
    assert "thinkingConfig" not in llm_server.requests[-1]["body"]["generationConfig"]


def test_bad_requests_are_not_repeated(build, llm_server):
    llm = build([FIRST])
    llm_server.fault("gemini-first", *[(400, {"error": {"message": "contents is empty"}})] * 5)
    with pytest.raises(NoModelAvailable, match="contents is empty"):
        llm.complete("agent", "s", ASK)
    assert llm_server.count("POST", "gemini-first") == 1


@pytest.mark.parametrize(
    "broken",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": []},
        {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"role": "model"}}]},
    ],
)
def test_empty_or_blocked_answers_move_on_to_the_next_model(build, broken):
    llm = build(script=lambda m, p, b: broken if m == "gemini-first" else "ok")
    assert llm.complete("forecast", "s", ASK).model == "gemini-second"


def test_openrouter_error_inside_a_200_reply(build):
    llm = build(
        [OPEN, SECOND],
        script=lambda m, p, b: {"error": {"code": 502, "message": "upstream"}} if ":free" in m else "ok",
    )
    assert llm.complete("forecast", "s", ASK).model == "gemini-second"


def test_a_reported_cost_stops_everything(build, llm_server):
    answer = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.002},
    }
    llm = build([OPEN, SECOND], script=lambda m, p, b: answer)
    with pytest.raises(NoModelAvailable, match="cost"):
        llm.complete("forecast", "s", ASK)
    with pytest.raises(NoModelAvailable):
        llm.complete("forecast", "s", ASK)
    assert len(llm_server.requests) == 1


def test_model_choice_can_be_steered(build):
    llm = build(script=lambda m, p, b: m)
    assert llm.complete("forecast", "s", ASK, prefer=["gemini-second"]).text == "gemini-second"
    assert llm.complete("forecast", "s", ASK, exclude={"gemini-first"}).text == "gemini-second"


def test_discovery_drops_retired_models_and_survives_failure(build, llm_server):
    llm = build()
    llm_server.models = ["gemini-second"]
    llm.discover()
    assert [m.id for m in llm.available("forecast")] == ["gemini-second"]
    llm = build()
    llm_server.fault("/models", *[(500, {})] * 9)
    llm.discover()
    assert len(llm.available("forecast")) == 2, "if the list cannot be read, keep the configured models"


def test_search_returns_sources_and_rejects_ungrounded_answers(build, llm_server):
    chunks = [("https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc", "example.org")]
    llm = build([SEARCH], script=lambda m, p, b: gemini_reply("- fact", chunks=chunks))
    reply = llm.search("latest value")
    assert reply.sources == [
        ("https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc", "example.org")
    ]
    assert llm_server.requests[0]["body"]["tools"] == [{"google_search": {}}]
    llm = build([SEARCH], script=lambda m, p, b: gemini_reply("from memory", chunks=[]))
    with pytest.raises(NoModelAvailable, match="no sources"):
        llm.search("latest value")


def test_errors_never_contain_the_key(build, llm_server):
    llm = build([FIRST])
    llm_server.fault("gemini-first", *[(403, {"error": {"message": f"key {FakeLLM.KEY} is disabled"}})] * 5)
    with pytest.raises(NoModelAvailable) as e:
        llm.complete("agent", "s", ASK)
    assert FakeLLM.KEY not in str(e.value)


def test_run_limit_is_reported_as_no_model(build):
    llm = build(script=lambda m, p, b: "ok", requests_per_run=1)
    llm.complete("agent", "s", ASK)
    with pytest.raises(NoModelAvailable, match="run"):
        llm.complete("agent", "s", ASK)


def test_a_refused_key_is_reported_as_such(build, llm_server):
    from forecast_bot.llm import BadKey

    llm = build()
    llm_server.fault(
        "/models", (400, {"error": {"message": "API key not valid. Please pass a valid API key."}})
    )
    with pytest.raises(BadKey, match="GEMINI_API_KEY"):
        llm.discover()
    assert llm.available("forecast") == []


def test_newer_flash_models_stand_in_when_too_few_are_left(build, llm_server):
    llm = build()
    llm_server.models = [
        "gemini-5-flash",
        "gemini-5-flash-image",
        "gemini-5-flash-live",
        "gemini-6-pro",
        "text-embedding-9",
    ]
    llm.discover()
    assert [m.id for m in llm.available("agent")] == ["gemini-5-flash"], (
        "only plain text flash models qualify"
    )


def test_json_mode_is_dropped_when_a_model_refuses_it(build, llm_server):
    llm = build([SECOND], script=lambda m, p, b: "{}")
    llm_server.fault(
        "gemini-second", (400, {"error": {"message": "JSON mode is not enabled for this model"}})
    )
    assert llm.complete("forecast", "s", ASK).text == "{}"
    assert "responseMimeType" not in llm_server.requests[-1]["body"]["generationConfig"]


def test_a_model_that_keeps_failing_is_dropped_for_the_run(build, llm_server):
    llm = build(script=lambda m, p, b: (503, {}) if m == "gemini-first" else "ok")
    for _ in range(4):
        assert llm.complete("forecast", "s", ASK).model == "gemini-second"
    assert llm_server.count("POST", "gemini-first") == 8, "two full rounds of four tries, then no more"
