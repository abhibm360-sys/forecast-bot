"""Talk to free model tiers: Google's Gemini API directly, and optionally OpenRouter's free models.

A request goes to the first usable model in the configured order. Temporary failures are retried
with growing waits, a used-up daily quota moves on to the next model at once, and anything that
would cost money is refused.
"""

from __future__ import annotations

import random
import re
import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import httpx

from .budget import Budget, CostGuard, Model, ModelExhausted, RunLimitReached
from .clock import Clock

ENDPOINTS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openrouter": "https://openrouter.ai/api/v1",
}
ATTEMPTS = 4
LONGEST_WAIT = 90  # seconds; beyond this another model is the better choice
MAX_STRIKES = 2  # complete failures before a model is dropped for the rest of the run
# Used only if so many configured models have been retired that too few are left.
STAND_IN = re.compile(r"^gemini-[\w.-]*flash[\w.-]*$")
NOT_TEXT = re.compile(r"image|tts|audio|live|embed|transcribe|robotics|computer|omni|preview-\d\d-", re.I)

SEARCH_PROMPT = """Search the web for: {query}

Report what the search results say, as short bullet points with dates and exact figures. Put the most
recent and most authoritative facts first. Say when sources disagree. Do not guess or predict, and if
the results do not answer the query, say so."""


class LLMError(Exception):
    pass


class NoModelAvailable(LLMError):
    """No model could answer; the message lists why, model by model."""


class BadKey(LLMError):
    """The provider refused the key itself."""


class _TryNext(Exception):
    """This model cannot serve this request."""


@dataclass
class Reply:
    text: str
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    sources: list[tuple[str, str]] = field(default_factory=list)
    python: bool = False  # the model ran code before it answered


class LLM:
    def __init__(
        self,
        models: Sequence[Model],
        keys: dict[str, str],
        budget: Budget,
        clock: Clock | None = None,
        endpoints: dict[str, str] | None = None,
        timeout: float = 240,
        max_output_tokens: int = 32768,
        log=lambda message: None,
    ):
        self.models, self.keys, self.budget = list(models), keys, budget
        self.clock = clock or Clock()
        self.endpoints = {**ENDPOINTS, **(endpoints or {})}
        self.max_output_tokens = max_output_tokens
        self.log = log
        self.client = httpx.Client(timeout=httpx.Timeout(timeout, connect=20))
        self._dropped: set[str] = set()
        self._plain: dict[str, set[str]] = {}  # settings a model turned out not to accept
        self._strikes: Counter = Counter()
        self._lock = threading.Lock()

    # Which models -----------------------------------------------------------------------------
    def _usable(self, model: Model) -> bool:
        if not self.keys.get(model.provider) or model.id in self._dropped:
            return False
        return not (
            model.provider == "openrouter"
            and not model.id.endswith(":free")
            and self.budget.limits.max_usd <= 0
        )

    def available(self, role: str) -> list[Model]:
        return [m for m in self.models if role in m.roles and self._usable(m) and self.budget.available(m)]

    def capacity(self) -> int:
        """Research and forecasting requests that can still be planned today."""
        return self.budget.capacity(
            [m for m in self.models if self._usable(m) and {"agent", "forecast"} & set(m.roles)]
        )

    def discover(self) -> None:
        """Drop configured Gemini models that no longer exist, and stand in for them if few are left."""
        if not self.keys.get("gemini"):
            return
        try:
            response = self.client.get(
                f"{self.endpoints['gemini']}/models",
                params={"pageSize": 1000},
                headers=self._headers("gemini"),
            )
            if response.status_code in (400, 401, 403):
                self._dropped |= {m.id for m in self.models if m.provider == "gemini"}
                raise BadKey(
                    f"GEMINI_API_KEY was refused by Google (HTTP {response.status_code}). Create a new key at https://aistudio.google.com/apikey."
                )
            response.raise_for_status()
            listed = {
                m["name"].removeprefix("models/")
                for m in response.json()["models"]
                if "generateContent" in m.get("supportedGenerationMethods", [])
            }
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            self.log(
                f"could not read the list of Gemini models ({type(e).__name__}); using the configured ones"
            )
            return
        for model in self.models:
            if model.provider == "gemini" and model.id not in listed:
                self._dropped.add(model.id)
                self.log(f"model {model.id} is not offered any more; skipping it")
        known = {m.id for m in self.models}
        spare = sorted(
            (n for n in listed - known if STAND_IN.match(n) and not NOT_TEXT.search(n)), reverse=True
        )
        while spare and (len(self.available("forecast")) < 3 or not self.available("agent")):
            name = spare.pop(0)
            self.models.append(Model(id=name, provider="gemini", roles=("agent", "forecast")))
            self.log(f"model {name} stands in for a retired one; update config.toml")

    # Asking -----------------------------------------------------------------------------------
    def complete(
        self,
        role: str,
        system: str,
        messages: Sequence[dict],
        *,
        deadline: float | None = None,
        prefer: Iterable[str] = (),
        exclude: Iterable[str] = (),
        python: str = "",
    ) -> Reply:
        """One answer from the first model of this role that gives one. Messages are
        {"role": "user" | "assistant", "text": ...}. With `python`, a note for the model about it,
        Gemini may run code in Google's own sandbox first; nothing a model writes is ever run here."""
        prefer, exclude = list(prefer or ()), set(exclude)
        models = [m for m in self.available(role) if m.id not in exclude]
        models.sort(key=lambda m: prefer.index(m.id) if m.id in prefer else len(prefer))
        return self._first(models, role, lambda m: self._answer(m, system, messages, deadline, python=python))

    def search(self, query: str, deadline: float | None = None) -> Reply:
        """Google Search through a Gemini model that offers it for free, with its sources."""
        ask = [{"role": "user", "text": SEARCH_PROMPT.format(query=query)}]

        def run(model: Model) -> Reply:
            reply = self._answer(model, "", ask, deadline, search=True)
            if not reply.sources:
                raise _TryNext("no sources in the answer")
            return reply

        return self._first(self.available("search"), "search", run)

    def _first(self, models: list[Model], role: str, run) -> Reply:
        reasons = []
        for model in models:
            try:
                return run(model)
            except (_TryNext, ModelExhausted) as e:
                reasons.append(f"{model.id}: {self._clean(str(e))}")
            except (RunLimitReached, CostGuard) as e:
                raise NoModelAvailable(self._clean(str(e))) from None
        raise NoModelAvailable("; ".join(reasons) or f"no model with free quota left for {role}")

    # One model --------------------------------------------------------------------------------
    def _headers(self, provider: str) -> dict[str, str]:
        key = self.keys[provider]
        if provider == "gemini":
            return {"x-goog-api-key": key}  # as a header, so that it never appears in a logged address
        return {"Authorization": f"Bearer {key}", "X-Title": "forecast-bot"}

    def _clean(self, text: str) -> str:
        for key in self.keys.values():
            if key:
                text = text.replace(key, "***")
        return text[:300]

    def _body(
        self, model: Model, system: str, messages: Sequence[dict], search: bool, python: str
    ) -> tuple[str, dict]:
        refused = self._plain.get(model.id, set())
        if model.provider == "openrouter":
            chat = ([{"role": "system", "content": system}] if system else []) + [
                {"role": m["role"], "content": m["text"]} for m in messages
            ]
            return "/chat/completions", {
                "model": model.id,
                "messages": chat,
                "max_tokens": min(self.max_output_tokens, 16384),
            }
        settings: dict = {"maxOutputTokens": self.max_output_tokens}
        if model.thinking and "thinking" not in refused:
            settings["thinkingConfig"] = {"thinkingLevel": model.thinking}
        if not search and not python and "mime" not in refused:
            settings["responseMimeType"] = "application/json"
        body: dict = {
            "contents": [
                {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["text"]}]}
                for m in messages
            ],
            "generationConfig": settings,
        }
        if text := "\n\n".join(t for t in (system, python) if t):
            body["systemInstruction"] = {"parts": [{"text": text}]}
        if search or python:
            body["tools"] = [{"google_search": {}} if search else {"code_execution": {}}]
        return f"/models/{model.id}:generateContent", body

    def _answer(
        self,
        model: Model,
        system: str,
        messages: Sequence[dict],
        deadline: float | None,
        search: bool = False,
        python: str = "",
    ) -> Reply:
        problem = "no answer"
        for attempt in range(ATTEMPTS):
            if deadline is not None and self.clock.time() >= deadline:
                raise _TryNext("out of time")
            if model.provider != "gemini" or "python" in self._plain.get(model.id, ()):
                python = ""
            path, body = self._body(model, system, messages, search, python)
            self.budget.reserve(model, deadline)
            wait = 2 ** (attempt + 1) * random.uniform(1.0, 1.2)
            try:
                response = self.client.post(
                    self.endpoints[model.provider] + path, json=body, headers=self._headers(model.provider)
                )
            except httpx.HTTPError as e:
                problem = f"connection problem ({type(e).__name__})"
            else:
                if response.status_code != 200:
                    problem, wait = self._explain(model, response, wait, bool(python))
                else:
                    try:
                        reply = self._read(model, response)
                    except _TryNext as e:
                        if not python:
                            raise
                        problem, wait, python = str(e), 0, ""  # it got lost in its code, so once more without
                    else:
                        self.budget.record(model, reply.cost_usd)
                        return reply
            if attempt + 1 == ATTEMPTS:
                break
            if wait > LONGEST_WAIT or (deadline is not None and self.clock.time() + wait > deadline):
                raise _TryNext(f"{problem}; the wait would be too long")
            if wait:
                self.clock.sleep(wait)
        with self._lock:
            self._strikes[model.id] += 1
            if self._strikes[model.id] >= MAX_STRIKES:
                self._dropped.add(model.id)
        raise _TryNext(f"{problem}, {ATTEMPTS} times in a row")

    def _explain(
        self, model: Model, response: httpx.Response, wait: float, python: bool = False
    ) -> tuple[str, float]:
        """What a refusal means: (problem, seconds to wait before retrying), or _TryNext."""
        try:
            error = response.json().get("error") or {}
        except (ValueError, AttributeError):
            error = {}
        error = error if isinstance(error, dict) else {"message": str(error)}
        message = str(error.get("message") or response.text[:200])
        status = response.status_code
        if status == 429:
            daily, asked = self._quota_details(error, response)
            if daily:
                self.budget.mark_exhausted(model, refused=1)
                raise _TryNext("free quota for today is used up")
            return "too many requests per minute", (asked + random.uniform(0.5, 2)) if asked else wait
        if status in (408, 500, 502, 503, 504, 529):
            return f"HTTP {status}", wait
        if status == 400:
            suspects = [("thinking", "thinking"), ("mime", r"mime|json mode")]
            if python:
                suspects.append(("python", ""))  # whatever the message says, first try without the tool
            for setting, pattern in suspects:
                if re.search(pattern, message, re.I) and setting not in self._plain.get(model.id, set()):
                    self._plain.setdefault(model.id, set()).add(setting)
                    self.log(f"model {model.id} does not accept the setting '{setting}'; asking without it")
                    return message, 0
        if status in (401, 403, 404):
            self._dropped.add(model.id)
        raise _TryNext(f"HTTP {status}: {message}")

    @staticmethod
    def _quota_details(error: dict, response: httpx.Response) -> tuple[bool, float | None]:
        """(is it the daily quota, how long the service asks us to wait)."""
        daily, asked = False, None
        for item in error.get("details") or []:
            if not isinstance(item, dict):
                continue
            for violation in item.get("violations") or []:
                daily |= "perday" in str(violation.get("quotaId", "")).replace("_", "").lower()
            if match := re.fullmatch(r"([\d.]+)s", str(item.get("retryDelay", ""))):
                asked = float(match[1])
        if re.search(r"free-models-per-day|per day", str(error.get("message", "")), re.I):
            daily = True
        header = response.headers.get("retry-after", "")
        if asked is None and header.isdigit():
            asked = float(header)
        return daily, asked

    @staticmethod
    def _read(model: Model, response: httpx.Response) -> Reply:
        try:
            data = response.json()
        except ValueError as e:
            raise _TryNext("unreadable answer") from e
        if model.provider == "openrouter":
            if data.get("error"):
                raise _TryNext(f"provider error: {data['error'].get('message', '')}")
            usage = data.get("usage") or {}
            choice = (data.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            reply = Reply(
                text,
                model.id,
                usage.get("prompt_tokens") or 0,
                usage.get("completion_tokens") or 0,
                float(usage.get("cost") or 0),
            )
            ended = choice.get("finish_reason")
        else:
            usage = data.get("usageMetadata") or {}
            candidate = (data.get("candidates") or [{}])[0]
            parts = (candidate.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            chunks = (candidate.get("groundingMetadata") or {}).get("groundingChunks") or []
            sources = [
                (c["web"]["uri"], c["web"].get("title") or "")
                for c in chunks
                if (c.get("web") or {}).get("uri")
            ]
            reply = Reply(
                text,
                model.id,
                usage.get("promptTokenCount") or 0,
                usage.get("candidatesTokenCount") or 0,
                sources=sources,
                python=any("executableCode" in p for p in parts),
            )
            ended = (data.get("promptFeedback") or {}).get("blockReason") or candidate.get("finishReason")
        if not reply.text.strip():
            raise _TryNext(f"empty answer ({ended or 'no reason given'})")
        return reply
