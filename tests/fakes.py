"""Local HTTP stand-ins for Metaculus, Gemini and an OpenAI-style API.

They speak real HTTP on 127.0.0.1, so the tests exercise the bot's actual request code. The
Metaculus stand-in stores what it accepts and rejects what the real server would reject.
"""

from __future__ import annotations

import json
import re
import threading
from collections import defaultdict
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from server_rules import forecast_errors

# The gateway in front of the real API sets every other question field to null and keeps its key
# (Metaculus's docs/openapi.yml, "Field availability on posts and questions", 24 Dec 2026).
ALWAYS_RETURNED = {
    "id", "post_id", "title", "short_title", "label", "type", "status", "options", "group_variable", "group_rank",
    "unit", "scaling", "open_upper_bound", "open_lower_bound", "inbound_outcome_count", "created_at", "open_time",
    "cp_reveal_time", "spot_scoring_time", "scheduled_close_time", "actual_close_time", "scheduled_resolve_time",
    "actual_resolve_time", "resolution_set_time", "include_bots_in_aggregates", "question_weight",
    "default_score_type", "default_aggregation_method", "average_coverage", "my_forecasts",
}  # fmt: skip
QUESTION_TEXT = {"description", "resolution_criteria", "fine_print"}


def hide_like_the_gateway(q: dict) -> dict:
    """Text is shown while a question is open or once it was forecast, the resolution only then."""
    forecast = bool((q.get("my_forecasts") or {}).get("latest"))
    visible = ALWAYS_RETURNED | (QUESTION_TEXT if forecast or q.get("status") == "open" else set())
    if forecast:
        visible = visible | {"resolution"}
    return {name: value if name in visible else None for name, value in q.items()}


class DropConnection(Exception):
    """Raised by a fault to close the socket without answering."""


class FakeService:
    """Base: records requests, plays scripted faults first, then answers normally."""

    def __init__(self):
        self.requests: list[dict] = []
        self.faults: dict[str, list] = defaultdict(list)
        self.lock = threading.RLock()
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def _serve(self, method):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                parts = urlsplit(self.path)
                req = {
                    "method": method,
                    "path": parts.path,
                    "query": parse_qs(parts.query),
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(raw) if raw else None,
                }
                try:
                    with service.lock:
                        service.requests.append(req)
                        status, body, headers = service.answer(req)
                except DropConnection:
                    self.close_connection = True
                    self.connection.close()
                    return
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                for k, v in {"Content-Type": "application/json", **headers}.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def fault(self, route: str, *answers):
        """Queue one-off answers: (status, body[, headers]), DropConnection, or 'store-then-drop'."""
        self.faults[route].extend(answers)

    def count(self, method: str, path_part: str) -> int:
        return sum(r["method"] == method and path_part in r["path"] for r in self.requests)

    def answer(self, req):
        for route, queue in self.faults.items():
            if route in req["path"] and queue:
                item = queue.pop(0)
                if item == "store-then-drop":
                    self.handle(req)
                    raise DropConnection
                if item is DropConnection:
                    raise DropConnection
                status, body, *rest = item
                return status, body, rest[0] if rest else {}
        result = self.handle(req)
        return (*result, {}) if len(result) == 2 else result

    def handle(self, req):
        raise NotImplementedError


class FakeMetaculus(FakeService):
    TOKEN = "test-metaculus-token-0123456789"

    def __init__(self, posts=()):
        self.user = {"id": 7, "username": "test-bot", "is_bot": True, "is_primary_bot": True}
        self.tournaments: dict[str, list[dict]] = {}
        self.accepted: list[dict] = []
        self.comments: list[dict] = []
        self.atomic_endpoint = True
        self.comment_lookup = True
        self.refusal = 401  # what a bad token gets; the gateway's documentation says 403
        self.now = lambda: datetime.now(UTC)  # a simulation can put its own clock here
        self.report_forecasts = True  # False imitates a list that lags behind the bot's own submissions
        if posts:
            self.tournaments["test-cup"] = list(posts)
        super().__init__()

    # helpers used by tests -------------------------------------------------------------
    def questions(self):
        for posts in self.tournaments.values():
            for post in posts:
                subs = (post.get("group_of_questions") or {}).get("questions") or [post.get("question")]
                for q in subs:
                    if q:
                        yield post, q

    def find(self, question_id):
        return next(((p, q) for p, q in self.questions() if q["id"] == question_id), (None, None))

    def forecasts_for(self, question_id):
        return [f for f in self.accepted if f["question"] == question_id]

    # request handling ------------------------------------------------------------------
    def handle(self, req):
        if req["headers"].get("authorization") != f"Token {self.TOKEN}":
            return self.refusal, {"detail": "Invalid token."}
        path, method = req["path"], req["method"]
        if path.endswith("/users/me/"):
            return 200, self.user
        if method == "GET" and path.endswith("/posts/"):
            slug = req["query"].get("tournaments", [""])[0]
            if slug not in self.tournaments:
                return 400, {"tournaments": ["Some of the projects do not exist"]}
            posts = self.tournaments[slug]
            wanted = req["query"].get("statuses", [])
            if wanted:
                posts = [p for p in posts if self._status(p) in wanted]
            limit = int(req["query"].get("limit", ["20"])[0])
            offset = int(req["query"].get("offset", ["0"])[0])
            page = posts[offset : offset + limit]
            more = offset + limit < len(posts)
            return 200, {
                "next": f"{self.url}/next" if more else None,
                "previous": None,
                "results": [self._view(p) for p in page],
            }
        if method == "GET" and (m := re.search(r"/posts/(\d+)/$", path)):
            post = next((p for ps in self.tournaments.values() for p in ps if p["id"] == int(m[1])), None)
            return (200, self._view(post)) if post else (404, {"detail": "Post not found"})
        if method == "POST" and path.endswith("/questions/bulk-forecast-comment/"):
            if not self.atomic_endpoint:
                return 404, {"detail": "Not found."}
            body = req["body"]
            errors = [e for f in body.get("forecasts", []) for e in self._check(f)]
            errors += [
                "only private comments are allowed"
                for c in body.get("comments", [])
                if not c.get("is_private")
            ]
            if errors:
                return 400, errors
            self.accepted += body.get("forecasts", [])
            self.comments += body.get("comments", [])
            return 201, {}
        if method == "POST" and path.endswith("/questions/forecast/"):
            errors = [e for f in req["body"] for e in self._check(f)]
            if closed := next((e for e in errors if "closed to forecasting" in e), None):
                return 405, {"error": closed}
            if errors:
                return 400, {"non_field_errors": errors}
            self.accepted += req["body"]
            return 201, {}
        if method == "GET" and path.endswith("/comments/"):
            own = req["query"].get("author") == [str(self.user["id"])]
            if not self.comment_lookup or not (own or req["query"].get("author_is_staff") == ["true"]):
                return 403, {"detail": "Filter by your own user ID or by author_is_staff=true."}
            wanted = int(req["query"].get("post", ["0"])[0])
            mine = [c for c in self.comments if c["on_post"] == wanted and c.get("is_private")]
            return 200, {"next": None, "results": mine if req["query"].get("is_private") == ["true"] else []}
        if method == "POST" and path.endswith("/comments/create/"):
            self.comments.append(req["body"])
            return 201, {"id": len(self.comments)}
        return 404, {"detail": "Not found."}

    def _check(self, forecast):
        _, question = self.find(forecast.get("question"))
        if question is None:
            return [f"question with id {forecast.get('question')} does not exist."]
        if question["status"] != "open" or question["scheduled_close_time"] < self.now().isoformat():
            return [f"Question {question['id']} is already closed to forecasting !"]
        return forecast_errors(question, forecast)

    @staticmethod
    def _status(post):
        q = post.get("question") or (post.get("group_of_questions") or {}).get("questions", [{}])[0]
        return q.get("status")

    def _view(self, post):
        post = json.loads(json.dumps(post))
        group = post.get("group_of_questions") or {}
        subs = group.get("questions") or [post.get("question")]
        for q in filter(None, subs):
            mine = self.forecasts_for(q.get("id"))
            if mine and self.report_forecasts:
                entry = {
                    "question_id": q["id"],
                    "start_time": 1.0,
                    "end_time": None,
                    "forecast_values": [0.5, 0.5],
                }
                q["my_forecasts"] = {"history": [entry], "latest": entry, "score_data": {}}
            q.update(hide_like_the_gateway(q))
        return post


def gemini_reply(text, *, prompt_tokens=100, output_tokens=50, thoughts=None, chunks=None):
    parts = ([{"text": thoughts, "thought": True}] if thoughts else []) + [{"text": text}]
    candidate = {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}
    if chunks is not None:
        candidate["groundingMetadata"] = {
            "webSearchQueries": ["q"],
            "groundingChunks": [{"web": {"uri": u, "title": t}} for u, t in chunks],
        }
    return {
        "candidates": [candidate],
        "usageMetadata": {"promptTokenCount": prompt_tokens, "candidatesTokenCount": output_tokens},
    }


def gemini_429(kind="minute", retry="2s"):
    quota = (
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
        if kind == "day"
        else "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
    )
    details = [
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": quota, "quotaValue": "20"}],
        },
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry},
    ]
    return 429, {
        "error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": details}
    }


class FakeLLM(FakeService):
    """Gemini and OpenAI-style endpoints. `script(model, prompt_text, body)` decides the answer text."""

    KEY = "test-gemini-key-abcdef"

    def __init__(self, script=None, models=()):
        self.script = script or (lambda model, prompt, body: "{}")
        self.models = list(models)
        super().__init__()

    def handle(self, req):
        path = req["path"]
        if path.endswith("/models"):
            return 200, {
                "models": [
                    {"name": f"models/{m}", "supportedGenerationMethods": ["generateContent"]}
                    for m in self.models
                ]
            }
        if m := re.search(r"/models/([^/:]+):generateContent$", path):
            if req["headers"].get("x-goog-api-key") != self.KEY:
                return 403, {"error": {"code": 403, "message": "bad key"}}
            body = req["body"]
            prompt = "\n".join(p.get("text", "") for c in body["contents"] for p in c["parts"])
            answer = self.script(m[1], prompt, body)
            return (
                answer
                if isinstance(answer, tuple)
                else (200, answer if isinstance(answer, dict) else gemini_reply(answer))
            )
        if path.endswith("/chat/completions"):
            body = req["body"]
            prompt = "\n".join(m["content"] for m in body["messages"])
            answer = self.script(body["model"], prompt, body)
            if isinstance(answer, tuple):
                return answer
            return 200, answer if isinstance(answer, dict) else {
                "choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        return 404, {"error": "not found"}


class FakeClock:
    """Time that only moves when someone sleeps."""

    def __init__(self, start=datetime(2027, 1, 20, 12, 0, tzinfo=UTC)):
        self.t = start.timestamp()
        self.slept: list[float] = []
        self.lock = threading.Lock()

    def time(self) -> float:
        return self.t

    def now(self) -> datetime:
        return datetime.fromtimestamp(self.t, UTC)

    def sleep(self, seconds: float):
        with self.lock:
            self.slept.append(seconds)
            self.t += max(0.0, seconds)
