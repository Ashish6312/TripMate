"""Shared fixtures. Open-Meteo is never hit from the test suite."""

import pytest
import requests

from app.tools import weather

GEO_TOKYO = {"results": [{"name": "Tokyo", "country": "Japan", "latitude": 35.69, "longitude": 139.69}]}
DAILY_COLD = {
    "daily": {
        "temperature_2m_max": [8, 10, 9, 7],
        "temperature_2m_min": [-2, 1, 0, -1],
        "precipitation_sum": [0, 0, 2.5, 0],
        "snowfall_sum": [0, 0, 1.2, 0],
    }
}


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))

    def json(self):
        return self.payload


@pytest.fixture
def fake_http(monkeypatch):
    """Routes requests.get by URL to canned payloads. Set a route to an exception to simulate failure."""
    calls = []
    routes = {
        weather.GEOCODE_URL: GEO_TOKYO,
        weather.ARCHIVE_URL: DAILY_COLD,
        weather.FORECAST_URL: DAILY_COLD,
    }

    def fake_get(url, params=None, timeout=None):
        calls.append((url, params))
        value = routes[url]
        if isinstance(value, Exception):
            raise value
        return FakeResponse(value)

    monkeypatch.setattr(weather.requests, "get", fake_get)
    return routes, calls
