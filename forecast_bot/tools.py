"""The research tools: free sources, bounded output, and text instead of exceptions.

Google News feeds are left out on purpose: their terms limit them to personal feed readers.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import operator
import re
import statistics
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from urllib.parse import quote, urlsplit

import numpy as np

from .cache import Cache
from .clock import Clock
from .questions import Question
from .web import FetchFailed, Web

ENDPOINTS = {
    "asknews": "https://api.asknews.app/v1/news/search",
    "gdelt": "https://api.gdeltproject.org/api/v2/doc/doc",
    "keenable": "https://api.keenable.ai/v1/search",
    "wikipedia": "https://en.wikipedia.org/w/api.php",
    "manifold": "https://api.manifold.markets/v0/search-markets",
    "polymarket": "https://gamma-api.polymarket.com/public-search",
    "fred": "https://fred.stlouisfed.org/graph/fredgraph.csv",
    "stooq": "https://stooq.com/q/d/l/",
    "wayback": "https://archive.org/wayback/available",
}
REDIRECT = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/"
THIN_USD = 10_000  # below this, prices were no better than a strong model's own estimate (README)
FORECAST_SITES = ("metaculus.com", "competitions.mantic.com")  # they show rivals' forecasts
MAX_FAILURES = 3  # in a row, before a source is skipped for the rest of the run
SPECS = """web_search(query): general web search with sources. The best first choice.
news(query, days=30): recent news headlines with dates. Use 2 to 4 keywords.
read_page(url, focus=""): the text of one web page, PDF, CSV or JSON file. `focus` picks out the parts around those words.
wikipedia(query): opening paragraphs of the best matching articles. Good for background and history.
markets(query): prices on Polymarket and Manifold. Use 2 or 3 keywords.
data_series(id, horizon_days=30): a time series with its latest values and how much it usually moves over that horizon. id is "fred:SERIES" (for example fred:DGS10, fred:SP500, fred:DCOILWTICO, fred:DEXINUS), "stooq:SYMBOL" (for example stooq:aapl.us) or "csv:URL#column".
calculate(expression): arithmetic, plus mean, median, stdev, sqrt, log, exp, min, max, normal_cdf(x, mean, sd), poisson_at_least(k, expected), binomial_at_least(k, n, p)."""

STOPWORDS = set(
    [
        "a",
        "about",
        "above",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "end",
        "ending",
        "first",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "last",
        "least",
        "less",
        "many",
        "may",
        "month",
        "more",
        "most",
        "much",
        "new",
        "next",
        "no",
        "not",
        "number",
        "of",
        "on",
        "only",
        "or",
        "other",
        "out",
        "over",
        "own",
        "per",
        "question",
        "report",
        "reported",
        "resolve",
        "said",
        "same",
        "shall",
        "she",
        "should",
        "since",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "through",
        "to",
        "total",
        "under",
        "until",
        "up",
        "value",
        "was",
        "week",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "would",
        "year",
        "yes",
        "your",
        "according",
        "released",
        "official",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
)


class ToolError(Exception):
    """The call cannot be done; the message is shown to the model."""


@dataclass(frozen=True)
class Source:
    url: str
    title: str = ""


@dataclass(frozen=True)
class ToolResult:
    text: str
    sources: list[Source] = field(default_factory=list)
    ok: bool = True
    label: str = ""


def keywords(text: str, limit: int = 6) -> list[str]:
    """The words that narrow a search most: acronyms, then names, then ordinary content words."""
    seen, ranked = set(), []
    for position, word in enumerate(re.findall(r"[A-Za-z][\w'’&.-]*[\w]|[A-Za-z]", text)):
        word = re.sub(r"['’]s$", "", word)
        low = word.lower()
        if low in STOPWORDS or low in seen or len(word) < 2:
            continue
        seen.add(low)
        rank = 0 if word.isupper() else 1 if word[0].isupper() and position > 0 else 2
        ranked.append((rank, position, word))
    return [w for _, _, w in sorted(ranked)][:limit]


# Calculator ------------------------------------------------------------------------------------------
def _poisson_at_least(k, expected):
    k = int(k)
    if not (0 <= k <= 5000 and 0 <= expected <= 5000):
        raise ToolError("poisson_at_least works for values up to 5000")
    if expected == 0:
        return 1.0 if k == 0 else 0.0
    below = math.fsum(math.exp(i * math.log(expected) - expected - math.lgamma(i + 1)) for i in range(k))
    return max(0.0, 1 - below)


def _binomial_at_least(k, n, p):
    k, n = int(k), int(n)
    if not (k >= 0 and 0 <= n <= 5000 and 0 <= p <= 1):
        raise ToolError("binomial_at_least needs n up to 5000 and p between 0 and 1")
    return min(1.0, math.fsum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def _normal_cdf(x, mean, sd):
    return statistics.NormalDist(mean, sd).cdf(x)


FUNCTIONS: dict[str, Callable] = {
    "abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt, "log": math.log, "exp": math.exp,
    "mean": lambda *v: statistics.fmean(v), "median": lambda *v: statistics.median(v), "stdev": lambda *v: statistics.stdev(v),
    "normal_cdf": _normal_cdf, "poisson_at_least": _poisson_at_least, "binomial_at_least": _binomial_at_least,
}  # fmt: skip
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}  # fmt: skip


def calculate(expression: str) -> float:
    """Arithmetic only: the text is walked as a syntax tree and never executed."""

    def value(node):
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            a, b = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 200 or abs(a) > 1e9):
                raise ToolError("that power is too large")
            return OPERATORS[type(node.op)](a, b)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):
            return FUNCTIONS[node.func.id](*(value(a) for a in node.args))
        raise ToolError("only numbers, + - * / % ** and the listed functions are allowed")

    try:
        result = float(value(ast.parse(str(expression)[:500], mode="eval")))
    except ToolError:
        raise
    except (
        SyntaxError,
        ValueError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        RecursionError,
        statistics.StatisticsError,
    ) as e:
        raise ToolError(f"cannot calculate that ({type(e).__name__})") from e
    if not math.isfinite(result):
        raise ToolError("the result is not a finite number")
    return result


# Time series -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Outlook:
    latest: float
    quantiles: dict[float, float]
    windows: int


def series_outlook(values: Sequence[float], steps: int, relative: bool | None = None) -> Outlook | None:
    """Today's value moved by each change seen over past windows of the same length."""
    v = np.asarray(values, float)
    if steps < 1 or len(v) < steps + 20:
        return None
    if relative is None:
        relative = bool((v > 0).all())
    before, after = v[:-steps], v[steps:]
    ends = v[-1] * after / before if relative else v[-1] + after - before
    levels = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)
    return Outlook(float(v[-1]), {p: float(np.quantile(ends, p)) for p in levels}, len(ends))


def _read_series(text: str, column: str = "") -> list[tuple[date, float]]:
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        raise ToolError("no data returned")
    header = [h.strip().lower() for h in rows[0]]
    wanted = column.strip().lower() or ("close" if "close" in header else "")
    if wanted and wanted not in header:
        raise ToolError(f"no column {column!r}; the columns are {', '.join(rows[0])[:200]}")
    at = header.index(wanted) if wanted else 1
    points = []
    for row in rows[1:]:
        try:
            points.append((date.fromisoformat(row[0].strip()[:10]), float(row[at].replace(",", ""))))
        except (ValueError, IndexError):
            continue  # missing values are written as "." or left empty
    if not points:
        raise ToolError("no readable values; the first column must hold dates")
    return sorted(points)


def _money(value) -> str:
    value = float(value or 0)
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if value >= size:
            return f"${value / size:.1f}{unit}"
    return f"${value:.0f}"


# The toolbox --------------------------------------------------------------------------------------------
class Toolbox:
    """All tools for one question. `failures` is shared by a run, so dead sources are dropped once."""

    def __init__(
        self,
        question: Question,
        web: Web,
        llm=None,
        cache: Cache | None = None,
        clock: Clock | None = None,
        endpoints: dict[str, str] | None = None,
        keys: dict[str, str] | None = None,
        failures: Counter | None = None,
    ):
        self.question, self.web, self.llm, self.cache = question, web, llm, cache
        self.clock = clock or Clock()
        self.endpoints = {**ENDPOINTS, **(endpoints or {})}
        self.keys = keys or {}
        self.failures = failures if failures is not None else Counter()
        self.sources: list[Source] = []
        self._memory: dict[str, ToolResult] = {}
        self._lock = threading.Lock()

    def specs(self) -> str:
        return SPECS

    # Calling ----------------------------------------------------------------------------------
    def call(self, name: str, args: dict) -> ToolResult:
        """Run one tool. Problems come back as text so that the model can react to them."""
        tools = {
            n: getattr(self, f"_{n}")
            for n in ("web_search", "news", "read_page", "wikipedia", "markets", "data_series", "calculate")
        }
        args = args if isinstance(args, dict) else {}
        label = f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"[:200]
        if name not in tools:
            return ToolResult(f"unknown tool {name!r}; available: {', '.join(tools)}", ok=False, label=label)
        key = json.dumps([name, args], sort_keys=True, default=str)
        if key in self._memory:
            return self._memory[key]
        if self.cache and (hit := self.cache.get(key)):
            result = ToolResult(hit["text"], [Source(*s) for s in hit["sources"]], label=label)
        else:
            try:
                result = replace(tools[name](**args), label=label)
            except (ToolError, FetchFailed) as e:
                return ToolResult(f"failed: {e}", ok=False, label=label)
            except TypeError as e:
                return ToolResult(f"failed: wrong arguments ({e})", ok=False, label=label)
            except Exception as e:  # one broken source must never end the research
                return ToolResult(f"failed: {type(e).__name__}", ok=False, label=label)
            if self.cache and not result.text.startswith(
                "[grounded]"
            ):  # Google's terms restrict storing these
                self.cache.put(
                    key, {"text": result.text, "sources": [[s.url, s.title] for s in result.sources]}
                )
        with self._lock:
            self._memory[key] = result
            known = {s.url for s in self.sources}
            self.sources += [s for s in result.sources if s.url not in known]
        return result

    def _ask(self, source: str, url: str | None = None, **kw):
        """JSON from a named source, unless it has already failed several times in a row."""
        if self.failures[source] >= MAX_FAILURES:
            raise ToolError(f"{source} is not responding in this run")
        try:
            data = self.web.json(url or self.endpoints[source], **kw)
        except FetchFailed as e:
            self.failures[source] += 1
            raise ToolError(f"{source}: {e}") from e
        self.failures[source] = 0
        return data

    @staticmethod
    def _query(query) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty text")
        return re.sub(r"\s+", " ", query).strip()[:300]

    @staticmethod
    def _ladder(query: str) -> list[str]:
        """Some searches need every word to match, so try fewer words until something is found."""
        words = keywords(query, 4) or query.split()[:3]
        return list(dict.fromkeys(" ".join(words[:n]) for n in (4, 3, 2) if words[:n]))

    # Opening ----------------------------------------------------------------------------------
    def cited_urls(self, limit: int = 3) -> list[str]:
        """Pages the question itself names, most often the source that decides it."""
        q = self.question
        found = re.findall(
            r"https?://[^\s<>\"'\]]+", "\n".join((q.resolution_criteria, q.fine_print, q.description))
        )
        clean = []
        for url in found:
            while url.endswith((".", ",", ";", ":", "*", "_")) or (
                url.endswith(")") and url.count("(") < url.count(")")
            ):
                url = url[:-1]
            clean.append(url)
        return [u for u in dict.fromkeys(clean) if not self._shows_forecasts(u)][:limit]

    def opening(self) -> list[ToolResult]:
        """Lookups every question needs, done before the first model call to save requests."""
        title = self.question.title
        jobs = [("read_page", {"url": u, "focus": title}) for u in self.cited_urls()]
        jobs += [("web_search", {"query": title}), ("news", {"query": title}), ("markets", {"query": title})]
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda job: self.call(*job), jobs))

    # Search -----------------------------------------------------------------------------------
    def _web_search(self, query: str) -> ToolResult:
        query = self._query(query)
        if self.llm is not None:
            try:
                reply = self.llm.search(query)
                sources = self._real_addresses(reply.sources[:10])
                return ToolResult(f"[grounded] {reply.text.strip()[:5000]}", sources)
            except Exception:  # quota used up or service down: fall through to the keyless search
                pass
        key = self.keys.get("keenable")
        url = self.endpoints["keenable"] + (
            "" if key or self.endpoints["keenable"] != ENDPOINTS["keenable"] else "/public"
        )
        headers = {"X-API-Key": key} if key else {"X-Keenable-Title": "forecast-bot"}
        data = self._ask(
            "keenable", url, method="POST", json={"query": query, "max_results": 8}, headers=headers
        )
        items = [i for i in data.get("results") or [] if i.get("url")]
        if not items:
            return ToolResult("No results.")
        lines = [
            f"- {i.get('title') or i['url']} ({i['url']}): {(i.get('description') or i.get('snippet') or '')[:500]}"
            for i in items
        ]
        return ToolResult("\n".join(lines), [Source(i["url"], i.get("title") or "") for i in items])

    def _real_addresses(self, links: Sequence[tuple[str, str]]) -> list[Source]:
        """Google hands out long redirect links. Follow each one step, or fall back to the site name."""

        def look(link: tuple[str, str]) -> Source:
            url, title = link
            if not url.startswith(REDIRECT):
                return Source(url, title)
            return Source(self.web.resolve(url) or title or "unnamed source", title)

        with ThreadPoolExecutor(max_workers=5) as pool:
            return list(dict.fromkeys(pool.map(look, links)))

    def _news(self, query: str, days: int = 30) -> ToolResult:
        query = self._query(query)
        days = min(max(int(days), 1), 90)
        if self.keys.get("asknews"):
            try:
                return self._asknews(query, days)
            except ToolError:
                pass
        for attempt in self._ladder(query):
            params = {
                "query": f"{attempt} sourcelang:english",
                "mode": "artlist",
                "format": "json",
                "maxrecords": 20,
                "sort": "datedesc",
                "timespan": f"{days}d",
            }
            articles = self._ask("gdelt", params=params).get("articles") or []
            if articles:
                break
        else:
            return ToolResult(f"No news found for {query!r} in the last {days} days.")
        lines, sources, titles = [], [], set()
        for a in articles:
            title = re.sub(r"\s+", " ", a.get("title") or "").strip()
            if not title or title.lower() in titles:
                continue
            titles.add(title.lower())
            seen = a.get("seendate") or ""
            when = f"{seen[:4]}-{seen[4:6]}-{seen[6:8]}" if len(seen) >= 8 else "undated"
            lines.append(f"- {when} {title} ({a.get('domain', '')}) {a.get('url', '')}")
            sources.append(Source(a.get("url", ""), title))
        return ToolResult("\n".join(lines[:15]), sources[:15])

    def _asknews(self, query: str, days: int) -> ToolResult:
        params = {
            "query": query,
            "n_articles": 10,
            "return_type": "dicts",
            "method": "nl",
            "strategy": "news knowledge" if days > 3 else "latest news",
        }
        data = self._ask(
            "asknews", params=params, headers={"Authorization": f"Bearer {self.keys['asknews']}"}
        )
        articles = data.get("as_dicts") or []
        if not articles:
            raise ToolError("asknews found nothing")
        articles.sort(key=lambda a: a.get("pub_date") or "", reverse=True)
        lines = []
        for a in articles:
            points = " ".join(a.get("key_points") or []) or a.get("summary") or ""
            lines.append(
                f"- {(a.get('pub_date') or '')[:10]} {a.get('eng_title') or a.get('title')} ({a.get('source_id', '')}): {points[:600]}"
            )
        return ToolResult(
            "\n".join(lines),
            [Source(str(a.get("article_url", "")), a.get("eng_title") or "") for a in articles],
        )

    def _wikipedia(self, query: str) -> ToolResult:
        params = {
            "action": "query", "format": "json", "generator": "search", "gsrsearch": self._query(query), "gsrlimit": 3,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 3,
        }  # fmt: skip
        pages = list(((self._ask("wikipedia", params=params).get("query") or {}).get("pages") or {}).values())
        if not pages:
            return ToolResult("No matching article.")
        pages.sort(key=lambda p: p.get("index", 99))
        text = "\n\n".join(f"{p['title']}: {(p.get('extract') or '').strip()[:1800]}" for p in pages)
        return ToolResult(
            text,
            [
                Source("https://en.wikipedia.org/wiki/" + quote(p["title"].replace(" ", "_")), p["title"])
                for p in pages
            ],
        )

    # Pages ------------------------------------------------------------------------------------
    @staticmethod
    def _shows_forecasts(url: str) -> bool:
        try:
            host = (urlsplit(url).hostname or "").lower()
        except ValueError:
            return False
        return any(host == site or host.endswith("." + site) for site in FORECAST_SITES)

    def _read_page(self, url: str, focus: str = "") -> ToolResult:
        if not isinstance(url, str):
            raise ToolError("url must be a text")
        if self._shows_forecasts(url):
            raise ToolError("not allowed: that site shows other forecasts of this question")
        note = ""
        try:
            page = self.web.fetch(url)
            if len(page.text.strip()) < 80:
                raise FetchFailed("the page has almost no text without a browser")
        except FetchFailed as problem:
            page, note = self._archived(url, problem)
        text = self._around(page.text, focus if isinstance(focus, str) else "")
        return ToolResult(f"{note}{page.title}\n{text}".strip(), [Source(url, page.title)])

    def _archived(self, url: str, problem: FetchFailed):
        """The Internet Archive's latest copy, for pages that refuse automated readers."""
        copy = (
            (self._ask("wayback", params={"url": url}).get("archived_snapshots") or {}).get("closest")
        ) or {}
        if not copy.get("available"):
            raise problem
        stamp = copy.get("timestamp", "")
        page = self.web.fetch(copy["url"])
        return (
            page,
            f"[archived copy from {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}; the live page could not be read: {problem}]\n",
        )

    @staticmethod
    def _around(text: str, focus: str, limit: int = 6500) -> str:
        """The whole text if short; otherwise its start plus the passages richest in focus words."""
        text = re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()
        if len(text) <= limit:
            return text
        words = {w.lower() for w in keywords(focus, 8)}
        start, size = 1500, 700
        if not words:
            return text[:limit] + "\n[cut]"
        low = text.lower()
        blocks = [
            (sum(low.count(w, i, i + size) > 0 for w in words), -i) for i in range(start, len(text), size)
        ]
        best = sorted(-i for score, i in sorted(blocks, reverse=True)[: (limit - start) // size] if score)
        return text[:start] + "".join(f"\n[...]\n{text[i : i + size]}" for i in best)

    # Markets ----------------------------------------------------------------------------------
    def _markets(self, query: str) -> ToolResult:
        query, lines, sources, problems = self._query(query), [], [], []
        for venue in (self._polymarket, self._manifold):
            try:
                for attempt in self._ladder(query):
                    found = venue(attempt)
                    if found:
                        lines += [line for line, _ in found]
                        sources += [s for _, s in found]
                        break
            except ToolError as e:
                problems.append(str(e))
        if len(problems) == 2:
            raise ToolError("; ".join(problems))
        if not lines:
            return ToolResult("No matching open markets.")
        return ToolResult(
            "Check that a market asks the same thing before using its price.\n" + "\n".join(lines), sources
        )

    def _polymarket(self, query: str) -> list[tuple[str, Source]]:
        data = self._ask("polymarket", params={"q": query, "limit_per_type": "5", "events_status": "active"})
        found = []
        for event in (data.get("events") or [])[:4]:
            markets = [m for m in event.get("markets") or [] if not m.get("closed")]
            markets.sort(key=lambda m: float(m.get("volumeNum") or 0), reverse=True)
            for m in markets[:4]:
                try:
                    price = float(json.loads(m["outcomePrices"])[0])
                    outcome = json.loads(m.get("outcomes") or '["Yes"]')[0]
                except (KeyError, ValueError, IndexError, TypeError):
                    continue
                volume = float(m.get("volumeNum") or 0)
                if volume == 0:
                    continue  # nobody has traded: the shown price is a placeholder
                weight = " THIN market, weak evidence" if volume < THIN_USD else ""
                ends = (m.get("endDate") or event.get("endDate") or "")[:10]
                line = f"- Polymarket: {m.get('question')} {outcome} {price:.1%} (traded {_money(volume)}, ends {ends}){weight}"
                found.append(
                    (
                        line,
                        Source(
                            f"https://polymarket.com/event/{event.get('slug', '')}", event.get("title") or ""
                        ),
                    )
                )
        return found

    def _manifold(self, query: str) -> list[tuple[str, Source]]:
        data = self._ask("manifold", params={"term": query, "limit": "5", "filter": "open", "sort": "score"})
        found = []
        for m in data if isinstance(data, list) else []:
            if m.get("outcomeType") != "BINARY" or m.get("isResolved") or m.get("probability") is None:
                continue
            closes = datetime.fromtimestamp((m.get("closeTime") or 0) / 1000, UTC).strftime("%Y-%m-%d")
            line = f"- Manifold (play money, weak evidence): {m.get('question')} Yes {m['probability']:.1%} ({m.get('uniqueBettorCount', '?')} traders, closes {closes})"
            found.append((line, Source(m.get("url") or "https://manifold.markets", m.get("question") or "")))
        return found

    # Numbers ----------------------------------------------------------------------------------
    def _data_series(self, id: str, horizon_days: int = 30) -> ToolResult:  # noqa: A002 - the model's argument name
        kind, _, name = str(id).partition(":")
        horizon = min(max(int(horizon_days), 1), 1500)
        since = (self.clock.now() - timedelta(days=max(3 * 365, 6 * horizon))).date()
        column = ""
        if kind == "fred" and re.fullmatch(r"[A-Za-z0-9_]+", name):
            url, params = self.endpoints["fred"], {"id": name.upper(), "cosd": since.isoformat()}
            shown = f"https://fred.stlouisfed.org/series/{name.upper()}"
        elif kind == "stooq" and re.fullmatch(r"[\w.^=-]+", name):
            url, params, shown = (
                self.endpoints["stooq"],
                {"s": name.lower(), "i": "d"},
                f"https://stooq.com/q/?s={name.lower()}",
            )
        elif kind == "csv" and name:
            url, _, column = name.partition("#")
            params, shown = None, url
        else:
            raise ToolError('id must look like "fred:DGS10", "stooq:aapl.us" or "csv:https://...#column"')
        _, body, _ = self.web.request("GET", url, params=params)
        points = [p for p in _read_series(body.decode(errors="replace"), column) if p[0] >= since]
        if not points:
            raise ToolError("the series has no recent values")
        dates, values = [d for d, _ in points], [v for _, v in points]
        recent = ", ".join(f"{d}: {v:g}" for d, v in points[-8:])
        lines = [
            f"{id}: {len(points)} values from {dates[0]} to {dates[-1]}. Latest: {values[-1]:g} on {dates[-1]}.",
            f"Most recent: {recent}",
        ]
        if len(points) > 2:
            gaps = sorted((b - a).days for a, b in zip(dates, dates[1:], strict=False))
            spacing = max((dates[-1] - dates[0]).days / (len(dates) - 1), gaps[0], 0.5)
            steps = max(1, round(horizon / spacing))
            if outlook := series_outlook(values, steps):
                table = ", ".join(f"{p:.1%} {v:.6g}" for p, v in outlook.quantiles.items()).replace(
                    ".0%", "%"
                )
                lines.append(
                    f"If the next {horizon} days behave like past windows of that length ({outlook.windows} overlapping windows), "
                    f"the value would end at these percentiles: {table}. This ignores any known upcoming event."
                )
            else:
                lines.append(f"Too little history to say how much it moves in {horizon} days.")
        return ToolResult("\n".join(lines), [Source(shown, str(id))])

    def _calculate(self, expression: str) -> ToolResult:
        return ToolResult(f"{str(expression)[:300]} = {calculate(expression):.8g}")
