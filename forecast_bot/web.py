"""Fetch public web pages and JSON, politely and safely.

The research agent chooses the addresses, and pages can contain anything, so this module refuses
private networks, odd ports, credentials in URLs and oversized downloads, and re-checks redirects.
"""

from __future__ import annotations

import html
import io
import ipaddress
import json
import os
import random
import re
import socket
import threading
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from . import __version__
from .clock import Clock

USER_AGENT = f"forecast-bot/{__version__} (automated research for forecasting questions)"
# GDELT asks for one request every five seconds; AskNews' free plan allows one every ten.
MIN_INTERVAL = {"api.gdeltproject.org": 5.5, "api.asknews.app": 10.5}
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


class FetchFailed(Exception):
    """The page could not be read; the message says why."""


class Blocked(FetchFailed):
    """The address is not one the bot will visit."""


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    truncated: bool = False


class _Text(HTMLParser):
    """Bare fallback: visible text without scripts and styles."""

    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        self.hidden += tag in ("script", "style", "noscript", "template")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "template") and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


def html_to_text(source: str) -> tuple[str, str]:
    """(title, main text) of an HTML page."""
    import trafilatura

    match = re.search(r"<title[^>]*>(.*?)</title>", source, re.I | re.S)
    title = re.sub(r"\s+", " ", html.unescape(match[1])).strip() if match else ""
    text = trafilatura.extract(source, include_tables=True, favor_recall=True) or ""
    if len(text) < 400:
        parser = _Text()
        parser.feed(source)
        bare = "\n".join(parser.parts)
        text = bare if len(bare) > 2 * len(text) else text
    return title, text


def pdf_to_text(raw: bytes, pages: int = 25) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    return "\n".join((page.extract_text() or "") for page in reader.pages[:pages])


class Web:
    def __init__(
        self,
        clock: Clock | None = None,
        allow_private: bool | set[str] = False,
        max_bytes: int = 3_000_000,
        timeout: float = 20,
    ):
        self.clock = clock or Clock()
        self.allow_private = allow_private
        self.max_bytes = max_bytes
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=8),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=False,
        )
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    # Safety -----------------------------------------------------------------------------------
    def _allowed(self, host: str) -> bool:
        return self.allow_private is True or (
            isinstance(self.allow_private, set) and host in self.allow_private
        )

    def check(self, url: str) -> None:
        try:
            parts = urlsplit(url)
            host, port = parts.hostname, parts.port
        except ValueError as e:
            raise Blocked("not a valid address") from e
        if parts.scheme not in ("http", "https") or not host:
            raise Blocked("only http and https addresses can be read")
        if parts.username or parts.password:
            raise Blocked("addresses with a user name are not allowed")
        if self._allowed(host):
            return
        if port not in (None, 80, 443):
            raise Blocked("only the standard web ports are allowed")
        try:
            found = {ipaddress.ip_address(host)}
        except ValueError:
            try:
                found = {
                    ipaddress.ip_address(info[4][0].split("%")[0]) for info in socket.getaddrinfo(host, None)
                }
            except OSError as e:
                if any(os.environ.get(k) for k in ("HTTPS_PROXY", "https_proxy")):
                    return  # behind a proxy the name is resolved there
                raise FetchFailed(f"unknown host {host}") from e
        if any(not address.is_global for address in found):
            raise Blocked("private or reserved network addresses are not allowed")

    def _wait_turn(self, host: str) -> None:
        gap = MIN_INTERVAL.get(host)
        if not gap:
            return
        with self._lock:
            now = self.clock.time()
            start = max(now, self._last.get(host, 0) + gap)
            self._last[host] = start
        if start > now:
            self.clock.sleep(start - now)

    # Requests ---------------------------------------------------------------------------------
    def _once(self, method: str, url: str, **kw) -> tuple[httpx.Response, bytes, bool]:
        for _ in range(6):
            self.check(url)
            self._wait_turn(urlsplit(url).hostname)
            with self.client.stream(method, url, **kw) as response:
                if response.is_redirect and response.headers.get("location"):
                    url, method = urljoin(url, response.headers["location"]), "GET"
                    for name in ("params", "json", "headers"):  # never carry a key to another address
                        kw.pop(name, None)
                    continue
                body, truncated = b"", False
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > self.max_bytes:
                        body, truncated = body[: self.max_bytes], True
                        break
                return response, body, truncated
        raise FetchFailed("too many redirects")

    def request(self, method: str, url: str, attempts: int = 3, **kw) -> tuple[httpx.Response, bytes, bool]:
        problem = ""
        for attempt in range(attempts):
            wait = 2 ** (attempt + 1) * random.uniform(1, 1.2)
            try:
                response, body, truncated = self._once(method, url, **dict(kw))
            except httpx.HTTPError as e:
                problem = f"connection problem ({type(e).__name__})"
            else:
                if response.status_code < 400:
                    return response, body, truncated
                problem = f"HTTP {response.status_code}"
                if response.status_code not in RETRY_STATUS:
                    break
                after = response.headers.get("retry-after", "")
                if after.isdigit():
                    if int(after) > 60:
                        break
                    wait = int(after) + 0.5
            if attempt + 1 < attempts:
                self.clock.sleep(wait)
        raise FetchFailed(problem)

    def resolve(self, url: str) -> str | None:
        """Where a redirect link points, without opening the target. None if that cannot be told."""
        try:
            self.check(url)
            response = self.client.get(url, timeout=10)
        except (httpx.HTTPError, FetchFailed):
            return None
        target = response.headers.get("location") if response.is_redirect else None
        return urljoin(url, target) if target else None

    def fetch(self, url: str) -> Page:
        """A page as plain text."""
        response, body, truncated = self.request("GET", url)
        kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
        final = str(response.url)
        if kind == "application/pdf" or body[:5] == b"%PDF-":
            try:
                return Page(final, "", pdf_to_text(body), truncated)
            except Exception as e:  # pypdf raises many kinds of errors on damaged files
                raise FetchFailed(f"unreadable PDF ({type(e).__name__})") from e
        if kind.startswith(("image/", "video/", "audio/", "font/")) or kind in (
            "application/zip",
            "application/octet-stream",
        ):
            raise FetchFailed(f"not a text page ({kind})")
        text = body.decode(response.charset_encoding or "utf-8", errors="replace")
        if "html" in kind or (not kind and "<html" in text[:2000].lower()):
            title, text = html_to_text(text)
            return Page(final, title, text, truncated)
        return Page(final, "", text, truncated)

    def json(self, url: str, method: str = "GET", **kw):
        _, body, _ = self.request(method, url, **kw)
        try:
            return json.loads(body)
        except ValueError as e:
            raise FetchFailed(f"unexpected answer: {body[:120].decode(errors='replace').strip()!r}") from e
