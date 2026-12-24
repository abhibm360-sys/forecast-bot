"""Reading questions and submitting exactly one forecast with exactly one comment."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from conftest import recorded_post
from fakes import DropConnection, FakeMetaculus

from forecast_bot.metaculus import (
    AuthError,
    CommentMissing,
    Metaculus,
    NotOpen,
    ReadOnly,
    Rejected,
    Unavailable,
    UnknownTournament,
)

YES_30 = {"probability_yes": 0.3}


@pytest.fixture
def api(metaculus, clock):
    clock.t = datetime.now(UTC).timestamp()
    return Metaculus(FakeMetaculus.TOKEN, base_url=metaculus.url + "/api", clock=clock)


@pytest.fixture
def binary(api):
    return next(q for q in api.open_questions("test-cup")[0] if q.type == "binary")


def test_lists_open_questions_without_the_community_prediction(api, metaculus):
    questions, skipped = api.open_questions("test-cup")
    assert sorted(q.type for q in questions) == ["binary", "date", "discrete", "multiple_choice", "numeric"]
    assert skipped == []
    query = metaculus.requests[0]["query"]
    assert query["statuses"] == ["open"] and query["with_cp"] == ["false"]
    assert metaculus.requests[0]["headers"]["authorization"] == f"Token {FakeMetaculus.TOKEN}"


def test_listing_follows_every_page(api, metaculus):
    posts = []
    for i in range(230):
        post = recorded_post("binary")
        post["id"] = 1000 + i
        post["question"]["id"] = 5000 + i
        posts.append(post)
    metaculus.tournaments["big"] = posts
    questions, _ = api.open_questions("big")
    assert len({q.question_id for q in questions}) == 230


def test_unreadable_posts_do_not_hide_the_others(api, metaculus):
    broken = recorded_post("binary")
    broken["id"] = 1
    broken["question"]["type"] = "essay"
    metaculus.tournaments["test-cup"].insert(0, broken)
    metaculus.tournaments["test-cup"].insert(0, {"id": 2, "question": {"type": "binary", "status": "open"}})
    questions, skipped = api.open_questions("test-cup")
    assert len(questions) == 5 and len(skipped) == 2


def test_requests_to_the_site_are_spaced(api, clock):
    api.open_questions("test-cup")
    api.open_questions("test-cup")
    assert sum(clock.slept) >= 3


@pytest.mark.parametrize("status", [401, 403])
def test_bad_token_and_unknown_tournament_are_named(metaculus, clock, api, status):
    metaculus.refusal = status
    with pytest.raises(AuthError):
        Metaculus("wrong", base_url=metaculus.url + "/api", clock=clock).open_questions("test-cup")
    with pytest.raises(UnknownTournament):
        api.open_questions("not-published-yet")


def test_submit_sends_forecast_and_private_comment_together(api, metaculus, binary):
    assert api.submit(binary, YES_30, "because") == "atomic"
    assert metaculus.accepted == [{"question": binary.question_id, **YES_30}]
    assert metaculus.comments == [
        {"on_post": binary.post_id, "text": "because", "is_private": True, "included_forecast": True}
    ]
    assert metaculus.count("POST", "/") == 1


def test_an_existing_forecast_is_never_repeated(api, metaculus, binary):
    api.submit(binary, YES_30, "x")
    assert api.submit(binary, {"probability_yes": 0.9}, "y") == "already"
    assert len(metaculus.accepted) == 1 and len(metaculus.comments) == 1


def test_a_lost_answer_is_checked_not_resent(api, metaculus, binary):
    """The server stored it, but the reply never arrived."""
    metaculus.fault("bulk-forecast-comment", "store-then-drop")
    assert api.submit(binary, YES_30, "x") == "already"
    assert len(metaculus.accepted) == 1 and len(metaculus.comments) == 1


def test_a_request_that_never_arrived_is_sent_again(api, metaculus, binary):
    metaculus.fault("bulk-forecast-comment", DropConnection, (502, {}), (429, {}, {"Retry-After": "7"}))
    assert api.submit(binary, YES_30, "x") == "atomic"
    assert len(metaculus.accepted) == 1


def test_gives_up_after_a_bounded_number_of_attempts(api, metaculus, binary):
    metaculus.fault("bulk-forecast-comment", *[(503, {})] * 50)
    with pytest.raises(Unavailable):
        api.submit(binary, YES_30, "x")
    assert metaculus.count("POST", "bulk-forecast-comment") <= 5 and metaculus.accepted == []


def test_a_rejected_forecast_is_not_repeated(api, metaculus, binary):
    with pytest.raises(Rejected, match="0.001"):
        api.submit(binary, {"probability_yes": 1.0}, "x")
    assert metaculus.count("POST", "bulk-forecast-comment") == 1


def test_falls_back_to_two_calls_when_the_combined_endpoint_is_missing(api, metaculus, binary):
    metaculus.atomic_endpoint = False
    assert api.submit(binary, YES_30, "why") == "two-step"
    assert len(metaculus.accepted) == 1 and metaculus.comments[0]["is_private"] is True


def test_two_call_path_survives_a_lost_answer_on_each_call(api, metaculus, binary):
    metaculus.atomic_endpoint = False
    metaculus.fault("/questions/forecast/", "store-then-drop")
    metaculus.fault("/comments/create/", "store-then-drop")
    api.submit(binary, YES_30, "why")
    assert len(metaculus.accepted) == 1 and len(metaculus.comments) == 1


def test_a_comment_that_cannot_be_posted_is_reported_so_it_can_be_added_later(api, metaculus, binary):
    metaculus.atomic_endpoint = False
    metaculus.fault("/comments/create/", *[(500, {})] * 20)
    with pytest.raises(CommentMissing):
        api.submit(binary, YES_30, "why")
    assert len(metaculus.accepted) == 1
    metaculus.faults.clear()
    api.add_comment(binary, "why")
    api.add_comment(binary, "why")
    assert len(metaculus.comments) == 1


def test_comments_are_looked_up_with_the_own_author_id(api, metaculus, binary):
    """The gateway answers 403 to a comment search that does not name its own author."""
    metaculus.atomic_endpoint = False
    api.submit(binary, YES_30, "why")
    lookups = [r["query"] for r in metaculus.requests if r["path"].endswith("/comments/")]
    assert lookups and all(q["author"] == ["7"] and q["is_private"] == ["true"] for q in lookups)


@pytest.mark.parametrize("hidden", ["account", "lookup"])
def test_a_refused_lookup_does_not_cost_the_comment(api, metaculus, binary, hidden):
    """Prizes need a comment on every forecast, so not being able to look is no reason to stay silent."""
    metaculus.atomic_endpoint = False
    if hidden == "account":
        metaculus.fault("/users/me/", *[(403, {"detail": "not available"})] * 20)
    else:
        metaculus.comment_lookup = False
    assert api.submit(binary, YES_30, "why") == "two-step"
    assert [c["text"] for c in metaculus.comments] == ["why"]


def test_an_unclear_comment_is_not_repeated_blindly(api, metaculus, binary):
    metaculus.atomic_endpoint = metaculus.comment_lookup = False
    metaculus.fault("/comments/create/", "store-then-drop")
    with pytest.raises(CommentMissing):
        api.submit(binary, YES_30, "why")
    assert len(metaculus.comments) == 1 and len(metaculus.accepted) == 1


def test_a_page_from_a_bot_wall_is_a_passing_problem(api, metaculus, binary):
    wall = (
        403,
        b"<html><title>Just a moment...</title></html>",
        {"Content-Type": "text/html; charset=UTF-8"},
    )
    metaculus.fault("bulk-forecast-comment", wall)
    assert api.submit(binary, YES_30, "x") == "atomic"
    metaculus.fault("/users/me/", *[wall] * 20)
    with pytest.raises(Unavailable):
        api.me()


@pytest.mark.parametrize(
    "status, body",
    [
        (400, ["Question 1 is already closed to forecasting."]),
        (400, ["Question 1 is not open for forecasting yet."]),
    ],
)
def test_the_combined_endpoint_says_that_a_question_is_not_open(api, metaculus, binary, status, body):
    metaculus.fault("bulk-forecast-comment", (status, body))
    with pytest.raises(NotOpen):
        api.submit(binary, YES_30, "x")
    assert metaculus.accepted == []


@pytest.mark.parametrize(
    "reason",
    [
        "is already closed to forecasting !",
        "is not scheduled for forecasting yet !",
        "in any new wording",  # by its documentation, status 405 alone says it
    ],
)
def test_the_forecast_endpoint_says_that_a_question_is_not_open(api, metaculus, binary, reason):
    metaculus.atomic_endpoint = False
    metaculus.fault("/questions/forecast/", (405, {"error": f"Question 1 {reason}"}))
    with pytest.raises(NotOpen):
        api.submit(binary, YES_30, "x")
    assert metaculus.accepted == [] and metaculus.comments == []


def test_a_question_that_closed_meanwhile_is_left_alone(api, metaculus, binary):
    _, raw = metaculus.find(binary.question_id)
    raw["status"] = "closed"
    with pytest.raises(NotOpen):
        api.submit(binary, YES_30, "x")
    assert metaculus.count("POST", "/") == 0


def test_a_question_about_to_close_is_left_alone(api, metaculus, binary, clock):
    clock.t = (binary.close_time - timedelta(seconds=20)).timestamp()
    with pytest.raises(NotOpen):
        api.submit(binary, YES_30, "x")
    assert metaculus.count("POST", "/") == 0


def test_read_only_client_cannot_post(metaculus, clock, binary):
    api = Metaculus(FakeMetaculus.TOKEN, base_url=metaculus.url + "/api", clock=clock, read_only=True)
    with pytest.raises(ReadOnly):
        api.submit(binary, YES_30, "x")
    with pytest.raises(ReadOnly):
        api.add_comment(binary, "x")
    assert metaculus.count("POST", "/") == 0


def test_every_recorded_type_is_accepted_through_the_real_request_path(api, metaculus):
    from forecast_bot.distributions import cdf_from_percentiles

    for q in api.open_questions("test-cup")[0]:
        if q.type == "binary":
            payload = YES_30
        elif q.type == "multiple_choice":
            payload = {"probability_yes_per_category": dict(zip(q.options, (0.2, 0.5, 0.3), strict=True))}
        else:
            span = q.range_max - q.range_min
            payload = {
                "continuous_cdf": cdf_from_percentiles(
                    {p: q.range_min + p * span for p in (0.1, 0.5, 0.9)}, q
                )
            }
        api.submit(q, payload, "x")
    assert len(metaculus.accepted) == 5


def test_group_members_share_a_post_but_are_tracked_separately(api, metaculus):
    base = recorded_post("binary")
    base["id"] = 900
    sub = base.pop("question")
    base["group_of_questions"] = {
        "questions": [{**sub, "id": 901, "label": "A"}, {**sub, "id": 902, "label": "B"}]
    }
    metaculus.tournaments["group"] = [base]
    a, b = api.open_questions("group")[0]
    api.submit(a, YES_30, "a")
    assert api.submit(b, YES_30, "b") == "atomic"
    assert [f["question"] for f in metaculus.accepted] == [901, 902]


def test_the_token_never_shows_up_in_errors(metaculus, clock, binary):
    api = Metaculus(FakeMetaculus.TOKEN, base_url=metaculus.url + "/api", clock=clock)
    metaculus.fault("bulk-forecast-comment", (400, {"detail": f"bad {FakeMetaculus.TOKEN}"}))
    with pytest.raises(Rejected) as e:
        api.submit(replace(binary), YES_30, "x")
    assert FakeMetaculus.TOKEN not in str(e.value)
