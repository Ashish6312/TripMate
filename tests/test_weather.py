"""Weather tool tests. HTTP is faked via the fake_http fixture in conftest.py."""

from datetime import date

import pytest
import requests

from app.tools import weather
from app.tools.weather import WeatherToolError, get_weather_forecast, parse_period, summarise_daily
from tests.conftest import DAILY_COLD

TODAY = date(2026, 12, 16)


def test_month_name_uses_most_recent_past_month():
    assert parse_period("January", TODAY) == (date(2026, 1, 1), date(2026, 1, 31), "historical_average")


def test_current_month_falls_back_to_last_year():
    start, _, kind = parse_period("December", TODAY)
    assert start == date(2025, 12, 1) and kind == "historical_average"


def test_abbreviation_and_phrase():
    assert parse_period("mid Jan", TODAY)[0] == date(2026, 1, 1)


def test_near_date_is_real_forecast():
    assert parse_period("2026-12-20", TODAY) == (date(2026, 12, 20), date(2026, 12, 20), "forecast")


def test_far_date_becomes_historical():
    assert parse_period("2027-03-10", TODAY)[2] == "historical_average"


def test_past_date_rejected():
    with pytest.raises(WeatherToolError) as e:
        parse_period("2025-05-01", TODAY)
    assert e.value.error_type == "past_date"


def test_gibberish_rejected():
    with pytest.raises(WeatherToolError) as e:
        parse_period("someday soon", TODAY)
    assert e.value.error_type == "unparseable_date"


def test_summary_values():
    s = summarise_daily(DAILY_COLD["daily"])
    assert s["temp_range_c"] == [-2, 10]
    assert s["rainy_days_pct"] == 25
    assert "snow" in s["conditions"]


def test_summary_missing_data():
    with pytest.raises(WeatherToolError) as e:
        summarise_daily({"temperature_2m_max": [], "temperature_2m_min": []})
    assert e.value.error_type == "missing_data"


def test_tool_month_uses_archive(fake_http):
    _, calls = fake_http
    out = get_weather_forecast("Tokyo", "January", today=TODAY)
    assert out["city"] == "Tokyo" and out["source"] == "historical_average"
    assert "note" in out
    assert calls[-1][0] == weather.ARCHIVE_URL


def test_tool_near_date_uses_forecast(fake_http):
    _, calls = fake_http
    out = get_weather_forecast("Tokyo", "2026-12-18", today=TODAY)
    assert out["source"] == "forecast" and "note" not in out
    assert calls[-1][0] == weather.FORECAST_URL


def test_unknown_city(fake_http):
    routes, _ = fake_http
    routes[weather.GEOCODE_URL] = {"results": []}
    assert get_weather_forecast("Atlantis", "May", today=TODAY)["error_type"] == "unknown_city"


def test_timeout_returns_error_not_exception(fake_http):
    routes, _ = fake_http
    routes[weather.ARCHIVE_URL] = requests.Timeout()
    out = get_weather_forecast("Tokyo", "January", today=TODAY)
    assert out["error_type"] == "timeout"
    assert "temp_range_c" not in out  # nothing fabricated


def test_http_failure(fake_http):
    routes, _ = fake_http
    routes[weather.GEOCODE_URL] = requests.ConnectionError()
    assert get_weather_forecast("Tokyo", "May", today=TODAY)["error_type"] == "service_unavailable"


@pytest.mark.parametrize("city,when", [("", "May"), ("   ", "May"), ("Tokyo", "")])
def test_invalid_input(city, when):
    assert get_weather_forecast(city, when, today=TODAY)["error_type"] == "invalid_input"
