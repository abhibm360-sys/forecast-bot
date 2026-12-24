"""The Metaculus API: read open questions, submit one forecast with one private comment.

Endpoints and rules were read from the platform's own source and API documentation
(github.com/Metaculus/metaculus, docs/openapi.yml). A gateway in front of the real site hides some
fields and refuses some requests; it is not open source, so nothing here relies on an endpoint that
its documentation does not promise.

The forecast and its comment go through `questions/bulk-forecast-comment/`, which stores both or
neither; the template's two separate calls remain as a fallback. After any unclear answer the bot
looks whether the forecast arrived before it sends anything again.
"""

from __future__ import annotations

import random
from datetime import timedelta

import httpx

from .clock import Clock
from .questions import Question, SkippedPost, parse_post

PAGE = 100
NO_CROWD = {
    "with_cp": "false",
    "include_cp_history": "false",
    "include_movements": "false",
    "include_cp_scores": "false",
    "include_coherence": "false",
}
TEMPORARY = {408, 429, 500, 502, 503, 504, 520, 522, 524}
NOT_OPEN = ("closed to forecasting", "not open for forecasting", "not scheduled for forecasting")


class MetaculusError(Exception):
    pass


class AuthError(MetaculusError):
    """The token was refused."""


class UnknownTournament(MetaculusError):
    """The slug does not exist or is not public yet."""


class Unavailable(MetaculusError):
    """The site did not answer properly, even after retries."""


class Rejected(MetaculusError):
    """The site understood the request and refused it."""

    def __init__(self, reason: str, status: int = 0):
        super().__init__(reason)
        self.status = status


class NotOpen(MetaculusError):
    """The question does not take forecasts any more."""


class CommentMissing(MetaculusError):
    """The forecast is in, the comment is not."""


class ReadOnly(MetaculusError):
    """This client may not send anything."""


class _Unclear(Exception):
    """The request may or may not have been processed."""

    def __init__(self, problem: str, wait: float | None = None):
        super().__init__(problem)
        self.wait = wait


class Metaculus:
    def __init__(
        self,
        token: str,
        base_url: str = "https://www.metaculus.com/api",
        clock: Clock | None = None,
        read_only: bool = False,
        attempts: int = 4,
        min_interval: float = 3.5,  # the pace of Metaculus's own client
        close_margin: float = 30,
    ):
        self.base = base_url.rstrip("/")
        self.site = self.base.removesuffix("/api")
        self.clock, self.read_only, self.attempts = clock or Clock(), read_only, attempts
        self.min_interval, self.close_margin = min_interval, close_margin
        self._token = token
        self._last = 0.0
        self._combined = True
        self._me: dict | None = None
        self.client = httpx.Client(
            timeout=45, headers={"Authorization": f"Token {token}", "Accept-Language": "en"}
        )

    # Plumbing ---------------------------------------------------------------------------------
    def _send(self, method: str, path: str, **kw) -> httpx.Response:
        """One request, spaced from the last. Raises _Unclear when the outcome is unknown."""
        wait = self._last + self.min_interval - self.clock.time()
        if wait > 0:
            self.clock.sleep(wait)
        self._last = self.clock.time()
        try:
            response = self.client.request(method, self.base + path, **kw)
        except httpx.HTTPError as e:
            raise _Unclear(f"connection problem ({type(e).__name__})") from e
        if response.status_code == 401:
            raise AuthError("Metaculus refused the token")
        if response.status_code == 403 and "html" in response.headers.get("content-type", ""):
            raise _Unclear("HTTP 403 with a web page instead of data")  # a bot wall, not the API
        if response.status_code in TEMPORARY:
            after = response.headers.get("retry-after", "")
            raise _Unclear(
                f"HTTP {response.status_code}", min(float(after), 120) if after.isdigit() else None
            )
        return response

    def _pause(self, attempt: int, problem: _Unclear) -> None:
        self.clock.sleep(
            problem.wait if problem.wait is not None else 2 ** (attempt + 1) * random.uniform(1, 1.2)
        )

    def _get(self, path: str, **params):
        """Reading is harmless, so it is simply retried."""
        problem = None
        for attempt in range(self.attempts):
            try:
                response = self._send("GET", path, params=params)
            except _Unclear as e:
                problem = e
                if attempt + 1 < self.attempts:
                    self._pause(attempt, e)
                continue
            if response.status_code >= 400:
                raise Rejected(self._reason(response), response.status_code)
            return response.json()
        raise Unavailable(f"Metaculus is not answering: {problem}")

    def _reason(self, response: httpx.Response) -> str:
        return f"HTTP {response.status_code}: {response.text.replace(self._token, '***')[:400]}"

    # Reading ----------------------------------------------------------------------------------
    def me(self) -> dict:
        """This account. Empty when the gateway does not offer the endpoint; whether the token is
        good then shows when questions are listed."""
        if self._me is None:
            try:
                self._me = self._get("/users/me/")
            except Rejected as e:
                if e.status != 403:
                    raise
                self._me = {}
        return self._me

    def _posts(self, slug: str, status: str, **extra) -> list[dict]:
        posts, offset = [], 0
        while offset < 50 * PAGE:
            try:
                page = self._get(
                    "/posts/",
                    tournaments=slug,
                    statuses=status,
                    limit=PAGE,
                    offset=offset,
                    order_by="scheduled_close_time",
                    **NO_CROWD,
                    **extra,
                )
            except Rejected as e:
                if e.status == 403 and not self.me():  # nothing has shown that the token is good
                    raise AuthError("Metaculus refused the token") from e
                raise UnknownTournament(str(e)) from e
            results = page.get("results") or []
            posts += results
            offset += PAGE
            if len(results) < PAGE and not page.get("next"):
                break
        return posts

    def open_questions(self, key: str, name: str = "") -> tuple[list[Question], list[str]]:
        """(questions that can be forecast, reasons for posts that were left out). `key` is the
        contest's slug or number, `name` what to call it."""
        found, skipped = {}, []
        for post in self._posts(key, "open"):
            try:
                for q in parse_post(post, name or key, self.site):
                    if q.status == "open":
                        found.setdefault(q.question_id, q)
            except SkippedPost as e:
                skipped.append(f"post {post.get('id')}: {e}")
        return list(found.values()), skipped

    def resolved_posts(self, slug: str) -> list[dict]:
        """Resolved posts of a tournament as raw data with this account's scores."""
        me = self.me().get("id")
        return self._posts(slug, "resolved", **({"forecaster_id": me} if me else {}))

    def refresh(self, q: Question) -> Question:
        """The question as it stands now, including whether this account has forecast it."""
        post = self._get(f"/posts/{q.post_id}/", **NO_CROWD)
        try:
            return next(
                f for f in parse_post(post, q.tournament, self.site) if f.question_id == q.question_id
            )
        except (SkippedPost, StopIteration) as e:
            raise NotOpen("the question has disappeared") from e

    # Submitting -------------------------------------------------------------------------------
    def _ensure_open(self, q: Question) -> None:
        if q.status != "open" or self.clock.now() >= q.close_time - timedelta(seconds=self.close_margin):
            raise NotOpen("the question has closed")

    def submit(self, q: Question, payload: dict, comment: str) -> str:
        """Send one forecast and one private comment, never twice.

        Returns "atomic", "two-step", or "already" when a forecast is there already, which
        includes one of our own whose confirmation got lost."""
        if self.read_only:
            raise ReadOnly("this is a read-only run")
        problem = None
        for attempt in range(self.attempts):
            fresh = self.refresh(q)
            if fresh.already_forecast:
                return "already"
            self._ensure_open(fresh)
            if not self._combined:
                return self._two_calls(q, payload, comment)
            body = {
                "forecasts": [{"question": q.question_id, **payload}],
                "comments": [
                    {"on_post": q.post_id, "text": comment, "is_private": True, "included_forecast": True}
                ],
            }
            try:
                response = self._send("POST", "/questions/bulk-forecast-comment/", json=body)
            except _Unclear as e:
                problem = e
                self._pause(attempt, e)
                continue
            if response.status_code in (403, 404, 405):
                self._combined = False
                return self._two_calls(q, payload, comment)
            self._check(response)
            return "atomic"
        if self.refresh(q).already_forecast:
            return "already"
        raise Unavailable(f"the forecast could not be delivered: {problem}")

    def _check(self, response: httpx.Response) -> None:
        if response.status_code >= 400:
            reason = self._reason(response)
            if response.status_code == 405 or any(s in reason for s in NOT_OPEN):
                raise NotOpen(reason)
            raise Rejected(reason, response.status_code)

    def _two_calls(self, q: Question, payload: dict, comment: str) -> str:
        """Forecast first, comment second: the way of the official template."""
        body = [{"question": q.question_id, "source": "api", **payload}]
        problem = None
        for attempt in range(self.attempts):
            if attempt and self.refresh(q).already_forecast:
                break  # an earlier try did arrive
            try:
                response = self._send("POST", "/questions/forecast/", json=body)
            except _Unclear as e:
                problem = e
                self._pause(attempt, e)
                continue
            self._check(response)
            break
        else:
            if not self.refresh(q).already_forecast:
                raise Unavailable(f"the forecast could not be delivered: {problem}")
        self.add_comment(q, comment)
        return "two-step"

    def _comment_is_there(self, q: Question, text: str) -> bool | None:
        """None when the site does not let this account look."""
        if not (me := self.me().get("id")):
            return None
        try:  # the gateway refuses comment searches that do not name their own author
            page = self._get("/comments/", post=q.post_id, author=me, is_private="true", limit=PAGE)
        except Rejected:
            return None
        return any((c.get("text") or "")[:300] == text[:300] for c in page.get("results") or [])

    def add_comment(self, q: Question, text: str) -> None:
        """Post the private comment unless it is there already."""
        if self.read_only:
            raise ReadOnly("this is a read-only run")
        body = {
            "on_post": q.post_id,
            "parent": None,
            "text": text,
            "is_private": True,
            "included_forecast": True,
        }
        problem: object = None
        sent = False
        for attempt in range(self.attempts):
            try:
                there = self._comment_is_there(q, text)
                if there:
                    return
                if there is None and sent:
                    break  # an earlier try may have arrived, and there is no way to find out
                sent = True
                response = self._send("POST", "/comments/create/", json=body)
            except (_Unclear, Unavailable) as e:
                problem = e
                self._pause(attempt, e if isinstance(e, _Unclear) else _Unclear(str(e)))
                continue
            if response.status_code >= 400:
                problem = self._reason(response)
                break
            return
        raise CommentMissing(f"the comment could not be posted: {problem}")
