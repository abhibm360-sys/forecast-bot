"""Cross-check against Metaculus's own Python package. Skipped when it is not installed.

Run with:  pip install forecasting-tools==0.3.8 && pytest tests/test_official_validators.py
"""

from __future__ import annotations

import pytest
from conftest import RECORDED, recorded_post

ft = pytest.importorskip("forecasting_tools")

from forecasting_tools.data_models.data_organizer import DataOrganizer  # noqa: E402
from forecasting_tools.data_models.multiple_choice_report import PredictedOption, PredictedOptionList  # noqa: E402
from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile  # noqa: E402

from forecast_bot.aggregation import Limits, pool_options  # noqa: E402
from forecast_bot.distributions import cdf_from_percentiles, pool_cdfs  # noqa: E402
from forecast_bot.questions import parse_post  # noqa: E402


@pytest.mark.parametrize("kind", ["binary", "multiple_choice", "numeric", "date", "discrete"])
def test_both_parsers_read_the_same_question(kind):
    theirs = DataOrganizer.get_question_from_post_json(RECORDED[kind])
    ours = parse_post(RECORDED[kind], "cup")[0]
    assert (theirs.id_of_post, theirs.id_of_question, theirs.question_text) == (
        ours.post_id,
        ours.question_id,
        ours.title,
    )
    assert theirs.already_forecasted == ours.already_forecast
    if ours.bins:
        assert theirs.cdf_size == ours.bins + 1
        assert (theirs.open_lower_bound, theirs.open_upper_bound) == (ours.open_lower, ours.open_upper)


@pytest.mark.parametrize("kind", ["numeric", "date", "discrete"])
@pytest.mark.parametrize("shape", ["narrow", "wide", "high", "outside"])
def test_our_distributions_pass_the_official_checks(kind, shape):
    raw = recorded_post(kind)
    theirs, ours = DataOrganizer.get_question_from_post_json(raw), parse_post(raw, "cup")[0]
    span = ours.range_max - ours.range_min
    centre, width = {"narrow": (0.5, 0.004), "wide": (0.5, 0.5), "high": (0.93, 0.1), "outside": (1.2, 0.05)}[
        shape
    ]
    members = []
    for shift in (-0.01, 0.0, 0.02):
        pts = {
            p: ours.range_min + span * (centre + shift + width * (p - 0.5))
            for p in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
        }
        members.append(cdf_from_percentiles(pts, ours))
    cdf = pool_cdfs(members, ours)
    points = [Percentile(value=v, percentile=p) for v, p in zip(ours.grid(), cdf, strict=True)]
    official = NumericDistribution.from_question(points, theirs, standardize_cdf=False)
    official._check_distribution_too_tall(points)
    assert [x.percentile for x in official.get_cdf()] == pytest.approx(cdf, abs=1e-6)


def test_our_option_forecasts_pass_the_official_checks():
    options = RECORDED["multiple_choice"]["question"]["options"]
    pooled = pool_options([dict(zip(options, (0.999, 0.001, 0.0), strict=True))], options, Limits())
    checked = PredictedOptionList(
        predicted_options=[PredictedOption(option_name=k, probability=v) for k, v in pooled.items()]
    )
    assert checked.to_dict() == pytest.approx(pooled, abs=1e-6)
