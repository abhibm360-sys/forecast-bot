"""Research tools: free sources only, bounded, cached, and safe to point at the open web."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from conftest import MARKETS
from fakes import FakeService

from forecast_bot.cache import Cache
from forecast_bot.tools import Toolbox, ToolError, calculate, series_outlook
from forecast_bot.web import Blocked, FetchFailed, Web


class Site(FakeService):
    """Serves whatever a test registers: path -> (status, body, headers)."""

    def __init__(self):
        self.pages = {}
        super().__init__()

    def handle(self, req):
        for path, page in self.pages.items():
            if req["path"].startswith(path):
                page = page(req) if callable(page) else page
                status, body, *headers = page
                body = body.encode() if isinstance(body, str) else body
                return status, body, (headers[0] if headers else {})
        return 404, b"nope", {}


@pytest.fixture
def site():
    s = Site()
    yield s
    s.close()


@pytest.fixture
def web(clock):
    return Web(clock=clock, allow_private=True)


@pytest.fixture
def new_box(site, web, clock, tmp_path, question):
    names = (
        "asknews",
        "wikipedia",
        "gdelt",
        "keenable",
        "manifold",
        "polymarket",
        "fred",
        "stooq",
        "wayback",
    )
    endpoints = {k: f"{site.url}/{k}" for k in names}

    def make(**kw):
        return Toolbox(
            question("binary"),
            web,
            llm=None,
            cache=Cache(tmp_path / "cache", clock),
            clock=clock,
            endpoints=endpoints,
            **kw,
        )

    return make


@pytest.fixture
def box(new_box):
    return new_box()


HTML = {"Content-Type": "text/html; charset=utf-8"}


# Fetching -----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/x", "http://localhost/x", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.4/", "http://[::1]/",
        "http://192.168.1.1/admin", "file:///etc/passwd", "ftp://example.com/x", "http://0.0.0.0/", "http://2130706433/", "https://user:pw@example.com/",
        "http://example.com:8080/", "not a url",
    ],
)  # fmt: skip
def test_private_and_odd_addresses_are_blocked(url, clock):
    with pytest.raises(Blocked):
        Web(clock=clock).fetch(url)


def test_a_redirect_to_a_private_address_is_blocked(site, clock):
    site.pages["/go"] = (302, "", {"Location": "http://169.254.169.254/secret"})
    web = Web(clock=clock, allow_private={"127.0.0.1"})
    with pytest.raises(Blocked):
        web.fetch(site.url + "/go")


def test_html_is_reduced_to_its_text(site, web):
    paragraphs = "".join(
        f"<p>The reservoir stood at {480 + i} metres on day {i} of the survey period.</p>" for i in range(12)
    )
    site.pages["/a"] = (
        200,
        f"<html><head><title>Lake level</title><script>evil()</script></head><body><article>{paragraphs}</article></body></html>",
        HTML,
    )
    page = web.fetch(site.url + "/a")
    assert "485 metres" in page.text and "evil" not in page.text and page.title == "Lake level"


def test_json_and_csv_pass_through(site, web):
    site.pages["/j"] = (200, '{"value": 3}', {"Content-Type": "application/json"})
    site.pages["/c"] = (200, "date,value\n2026-12-01,5\n", {"Content-Type": "text/csv"})
    assert '"value": 3' in web.fetch(site.url + "/j").text
    assert "2026-12-01,5" in web.fetch(site.url + "/c").text


def test_downloads_are_capped(site, clock):
    site.pages["/big"] = (200, "x" * 3_000_000, {"Content-Type": "text/plain"})
    page = Web(clock=clock, allow_private=True, max_bytes=100_000).fetch(site.url + "/big")
    assert len(page.text) <= 100_000 and page.truncated


def test_temporary_errors_are_retried_and_permanent_ones_are_not(site, web, clock):
    answers = iter(
        [(503, "", {}), (429, "", {"Retry-After": "4"}), (200, "fine", {"Content-Type": "text/plain"})]
    )
    site.pages["/flaky"] = lambda req: next(answers)
    assert web.fetch(site.url + "/flaky").text == "fine" and sum(clock.slept) >= 4
    site.pages["/gone"] = (404, "no", {})
    before = len(site.requests)
    with pytest.raises(FetchFailed, match="404"):
        web.fetch(site.url + "/gone")
    assert len(site.requests) == before + 1


def test_the_client_identifies_itself_without_personal_details(site, web):
    site.pages["/ua"] = (200, "ok", {"Content-Type": "text/plain"})
    web.fetch(site.url + "/ua")
    ua = site.requests[-1]["headers"]["user-agent"]
    assert "forecast-bot" in ua and "@" not in ua


# Individual tools ----------------------------------------------------------------------------------
def test_wikipedia(box, site):
    pages = {
        "1": {"index": 2, "title": "B", "extract": "second"},
        "2": {"index": 1, "title": "Mike Johnson", "extract": "Speaker since 2023."},
    }
    site.pages["/wikipedia"] = (200, json.dumps({"query": {"pages": pages}}))
    result = box.call("wikipedia", {"query": "speaker of the house"})
    assert result.ok and result.text.index("Mike Johnson") < result.text.index("second")
    assert result.sources[0].url.startswith("https://en.wikipedia.org/wiki/Mike_Johnson")


def test_news_search_reads_gdelt_and_labels_dates(box, site):
    articles = [
        {
            "url": "https://n.example/1",
            "title": "Vote scheduled",
            "seendate": "20261224T193000Z",
            "domain": "n.example",
        }
    ]
    site.pages["/gdelt"] = (200, json.dumps({"articles": articles}))
    result = box.call("news", {"query": "house speaker vote", "days": 14})
    assert "2026-12-24" in result.text and "Vote scheduled" in result.text


def test_gdelt_plain_text_error_is_a_tool_error_not_a_crash(box, site):
    site.pages["/gdelt"] = (200, "The specified phrase is too short.")
    assert box.call("news", {"query": "x"}).ok is False


def test_web_search_uses_grounded_search_first_then_keyless_search(site, web, clock, tmp_path, question):
    class FakeSearch:
        calls = 0

        def search(self, query):
            FakeSearch.calls += 1
            if FakeSearch.calls > 1:
                raise RuntimeError("quota")
            return type("R", (), {"text": "- grounded fact", "sources": [("https://s.example/1", "S one")]})

    box = Toolbox(
        question("binary"),
        web,
        llm=FakeSearch(),
        cache=Cache(tmp_path, clock),
        clock=clock,
        endpoints={"keenable": site.url + "/keenable"},
    )
    assert "grounded fact" in box.call("web_search", {"query": "first"}).text
    site.pages["/keenable"] = (
        200,
        json.dumps({"results": [{"title": "T", "url": "https://k.example", "description": "snippet"}]}),
    )
    assert "snippet" in box.call("web_search", {"query": "second"}).text


def test_search_redirects_are_resolved_to_the_real_address(site, web, clock, tmp_path, question, monkeypatch):
    """Google hands out long redirect links; the researcher and the comment need the real ones."""
    monkeypatch.setattr("forecast_bot.tools.REDIRECT", site.url + "/grounding-api-redirect/")
    site.pages["/grounding-api-redirect/good"] = (302, "", {"Location": "https://news.example/story"})
    site.pages["/grounding-api-redirect/bad"] = (500, "")
    links = [
        (site.url + "/grounding-api-redirect/good", "news.example"),
        (site.url + "/grounding-api-redirect/bad", "other.example"),
    ]
    llm = type("L", (), {"search": lambda self, q: type("R", (), {"text": "fact", "sources": links})})()
    box = Toolbox(question("binary"), web, llm=llm, clock=clock)
    sources = box.call("web_search", {"query": "q"}).sources
    assert [s.url for s in sources] == ["https://news.example/story", "other.example"], (
        "without an address the site name has to do"
    )


def test_grounded_results_are_not_written_to_disk(web, clock, tmp_path, question):
    llm = type(
        "L",
        (),
        {
            "search": lambda self, q: type(
                "R", (), {"text": "grounded secret sauce", "sources": [("https://s", "s")]}
            )
        },
    )()
    box = Toolbox(question("binary"), web, llm=llm, cache=Cache(tmp_path / "c", clock), clock=clock)
    box.call("web_search", {"query": "q"})
    assert not any("grounded secret sauce" in p.read_text() for p in tmp_path.rglob("*.json"))


def test_markets_from_real_recorded_payloads(box, site):
    site.pages["/polymarket"] = (200, json.dumps(MARKETS["polymarket_search"]))
    site.pages["/manifold"] = (200, json.dumps(MARKETS["manifold_search"]))
    text = box.call("markets", {"query": "fed rate cut"}).text
    assert "Will no Fed rate cuts happen in 2026?" in text and "88.8%" in text
    assert "play money" in text, "Manifold is not real money and must be labelled"


def test_thin_markets_are_flagged(box, site):
    thin = {
        "events": [
            {
                "title": "E",
                "slug": "e",
                "endDate": "2027-01-01T00:00:00Z",
                "markets": [
                    {
                        "question": "Thin?",
                        "outcomePrices": '["0.31", "0.69"]',
                        "outcomes": '["Yes", "No"]',
                        "volumeNum": 812.0,
                    }
                ],
            }
        ]
    }
    site.pages["/polymarket"] = (200, json.dumps(thin))
    site.pages["/manifold"] = (200, "[]")
    assert "THIN" in box.call("markets", {"query": "x"}).text


def test_data_series_gives_an_empirical_outlook(box, site, clock):
    day = clock.now().date()
    rows = [f"{day - timedelta(days=400 - i)},{100 + (i % 7)}" for i in range(400)]
    site.pages["/fred"] = (200, "observation_date,TEST\n" + "\n".join(rows) + "\n")
    text = box.call("data_series", {"id": "fred:TEST", "horizon_days": 20}).text
    assert "latest" in text.lower() and "5%" in text and "95%" in text


def test_series_outlook_matches_a_hand_calculation():
    values = [float(v) for v in range(1, 201)]  # rises by exactly 1 per step, never proportional
    out = series_outlook(values, steps=10, relative=False)
    assert (
        out.latest == 200
        and out.quantiles[0.5] == pytest.approx(210)
        and out.quantiles[0.05] == pytest.approx(210)
    )
    assert series_outlook([1.0, 2.0], steps=5) is None, "too little history to say anything"


def test_missing_values_in_a_series_are_ignored(box, site):
    site.pages["/fred"] = (
        200,
        "observation_date,T\n"
        + "\n".join(
            f"2026-{1 + i // 28:02d}-{1 + i % 28:02d},{'.' if i % 5 == 0 else i}" for i in range(200)
        ),
    )
    assert box.call("data_series", {"id": "fred:T", "horizon_days": 7}).ok


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        ("2+3*4", 14),
        ("(1-0.02)**12", 0.98**12),
        ("poisson_at_least(1, 0.5)", 0.393469),
        ("mean(1,2,6)", 3),
        ("normal_cdf(0,0,1)", 0.5),
        ("binomial_at_least(1,10,0.1)", 0.651322),
    ],
)
def test_calculator(expr, value):
    assert calculate(expr) == pytest.approx(value, rel=1e-4)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('id')",
        "open('/etc/passwd')",
        "(1).__class__",
        "9**9**9",
        "[x for x in (1,)]",
        "a+1",
        "lambda: 1",
        "'a'*10",
        "1/0",
        "",
        "poisson_at_least(1e9, 5)",
        "10**400",
    ],
)
def test_calculator_refuses_everything_else(expr):
    with pytest.raises(ToolError):
        calculate(expr)


# Behaviour shared by all tools ----------------------------------------------------------------------
def test_results_are_reused_by_later_runs_until_they_expire(new_box, site, clock):
    site.pages["/wikipedia"] = (
        200,
        json.dumps({"query": {"pages": {"1": {"index": 1, "title": "T", "extract": "e"}}}}),
    )
    first = new_box().call("wikipedia", {"query": "q"})
    again = new_box().call("wikipedia", {"query": "q"})
    assert again == first and len(site.requests) == 1
    clock.t += 7 * 3600
    new_box().call("wikipedia", {"query": "q"})
    assert len(site.requests) == 2


def test_asknews_is_used_when_there_is_a_key_and_gdelt_when_it_fails(new_box, site):
    article = {
        "article_url": "https://a.example/1",
        "eng_title": "Board meets",
        "pub_date": "2026-12-20T10:00:00Z",
        "key_points": ["Vote on Friday"],
        "source_id": "wire",
    }
    site.pages["/asknews"] = (200, json.dumps({"as_dicts": [article]}))
    box = new_box(keys={"asknews": "ak-123"})
    result = box.call("news", {"query": "board vote"})
    assert "2026-12-20 Board meets" in result.text and "Vote on Friday" in result.text
    assert site.requests[0]["headers"]["authorization"] == "Bearer ak-123"
    site.pages["/asknews"] = (401, "{}")
    site.pages["/gdelt"] = (
        200,
        json.dumps({"articles": [{"url": "https://g", "title": "Backup", "seendate": "20261221T000000Z"}]}),
    )
    assert "Backup" in box.call("news", {"query": "another topic"}).text


def test_keys_are_not_carried_to_another_address_on_a_redirect(web, site):
    site.pages["/start"] = (302, "", {"Location": "/end"})
    site.pages["/end"] = (200, "{}")
    web.json(site.url + "/start", headers={"Authorization": "Bearer secret"})
    assert "authorization" not in site.requests[-1]["headers"]


def test_failures_are_returned_as_text_and_not_cached(box, site):
    site.pages["/wikipedia"] = (404, "x")
    assert not box.call("wikipedia", {"query": "q"}).ok
    site.pages["/wikipedia"] = (
        200,
        json.dumps({"query": {"pages": {"1": {"index": 1, "title": "T", "extract": "e"}}}}),
    )
    assert box.call("wikipedia", {"query": "q"}).ok


def test_a_source_that_keeps_failing_is_skipped_for_the_rest_of_the_run(box, site):
    site.pages["/gdelt"] = (404, "x")
    for i in range(6):
        box.call("news", {"query": f"query {i}"})
    assert len([r for r in site.requests if r["path"].startswith("/gdelt")]) == 3


def test_unknown_tools_and_bad_arguments_are_explained(box):
    assert "unknown tool" in box.call("rm_rf", {}).text
    assert not box.call("wikipedia", {}).ok
    assert not box.call("wikipedia", {"query": ["a"]}).ok
    assert not box.call("read_page", {"url": 5}).ok


def test_read_page_focus_and_length_limit(box, site):
    body = "intro " + "filler text. " * 2000 + "The final count was 4,213 permits. " + "more filler. " * 2000
    site.pages["/report"] = (200, body, {"Content-Type": "text/plain"})
    result = box.call("read_page", {"url": site.url + "/report", "focus": "final count permits"})
    assert "4,213 permits" in result.text and len(result.text) < 9000


def test_blocked_page_falls_back_to_the_archive(box, site):
    site.pages["/paywall"] = (403, "forbidden")
    site.pages["/wayback"] = (
        200,
        json.dumps(
            {
                "archived_snapshots": {
                    "closest": {"available": True, "url": site.url + "/copy", "timestamp": "20261220101500"}
                }
            }
        ),
    )
    site.pages["/copy"] = (200, "archived words", {"Content-Type": "text/plain"})
    text = box.call("read_page", {"url": site.url + "/paywall"}).text
    assert "archived words" in text and "2026-12-20" in text


def test_the_question_page_itself_is_off_limits(box):
    """No looking up the crowd forecast for the question being answered."""
    for url in ("https://www.metaculus.com/questions/34277/", "https://metaculus.com/api/posts/34277/"):
        result = box.call("read_page", {"url": url})
        assert not result.ok and "not allowed" in result.text
