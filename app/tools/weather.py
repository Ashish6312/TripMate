"""Weather tool backed by Open-Meteo (free, keyless).

- Date within the next 16 days -> real daily forecast.
- Month name / later date      -> same month last year from the historical archive,
                                  clearly labelled source="historical_average".
Errors are returned as {"error": ..., "error_type": ...} so the LLM can explain them
instead of inventing weather.
"""

import calendar
from datetime import date, datetime, timedelta

import requests
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.config.logging_setup import log_event
from app.config.settings import settings

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_HORIZON_DAYS = 16
DAILY_VARS = "temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum"

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})


class WeatherToolError(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


class WeatherInput(BaseModel):
    city: str = Field(min_length=2, max_length=80)
    date_or_month: str = Field(min_length=3, max_length=40)

    @field_validator("city", "date_or_month")
    @classmethod
    def strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v


def _parse_date(text: str, fmt: str) -> date | None:
    try:
        return datetime.strptime(text, fmt).date()
    except ValueError:
        return None


def _find_month_name(text: str) -> int | None:
    # Accepts phrases like "mid january" or "late Dec".
    for word in text.replace(",", " ").split():
        if word in _MONTHS:
            return _MONTHS[word]
    return None


def parse_period(text: str, today: date) -> tuple[date, date, str]:
    """Turn 'January', 'Jan', '2027-01' or '2027-01-15' into (start, end, source).

    A date inside the forecast window gives source="forecast". Anything else maps to the
    most recent fully-past occurrence of that month, source="historical_average".
    """
    t = text.strip().lower()

    exact = _parse_date(t, "%Y-%m-%d")
    if exact:
        if exact < today:
            raise WeatherToolError(
                "past_date", f"{exact} is in the past; ask about an upcoming date or month."
            )
        if exact < today + timedelta(days=FORECAST_HORIZON_DAYS):
            return exact, exact, "forecast"
        month = exact.month
    else:
        year_month = _parse_date(t, "%Y-%m")
        month = year_month.month if year_month else _find_month_name(t)

    if month is None:
        raise WeatherToolError(
            "unparseable_date",
            f"Could not understand '{text}'. Use a month name (e.g. 'January') or a date (YYYY-MM-DD).",
        )

    # The current month isn't over yet, so the archive can't give a full month for it.
    year = today.year if month < today.month else today.year - 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day), "historical_average"


def describe(t_min: float, t_max: float, wet_day_ratio: float, snow_cm: float) -> str:
    mean = (t_min + t_max) / 2
    if mean < 0:
        feel = "freezing"
    elif mean < 8:
        feel = "cold"
    elif mean < 16:
        feel = "cool"
    elif mean < 24:
        feel = "mild to warm"
    else:
        feel = "hot"
    parts = [feel]
    if snow_cm > 0:
        parts.append("some snow")
    if wet_day_ratio >= 0.5:
        parts.append("frequent rain")
    elif wet_day_ratio >= 0.2:
        parts.append("occasional rain")
    else:
        parts.append("mostly dry")
    return ", ".join(parts)


def summarise_daily(daily: dict) -> dict:
    t_max = [v for v in daily.get("temperature_2m_max", []) if v is not None]
    t_min = [v for v in daily.get("temperature_2m_min", []) if v is not None]
    rain = [v for v in daily.get("precipitation_sum", []) if v is not None]
    snow = [v for v in daily.get("snowfall_sum", []) if v is not None]
    if not t_max or not t_min:
        raise WeatherToolError(
            "missing_data", "Weather service returned no temperature data for that period."
        )

    lo, hi = round(min(t_min)), round(max(t_max))
    wet_ratio = sum(1 for r in rain if r >= 1.0) / len(rain) if rain else 0.0
    snow_total = round(sum(snow), 1)
    return {
        "conditions": describe(sum(t_min) / len(t_min), sum(t_max) / len(t_max), wet_ratio, snow_total),
        "temp_range_c": [lo, hi],
        "avg_high_c": round(sum(t_max) / len(t_max), 1),
        "avg_low_c": round(sum(t_min) / len(t_min), 1),
        "rainy_days_pct": round(wet_ratio * 100),
        "snowfall_cm_total": snow_total,
    }


def _get(url: str, params: dict) -> dict:
    try:
        resp = requests.get(url, params=params, timeout=settings.weather_timeout_s)
        resp.raise_for_status()
        return resp.json()
    except requests.Timeout as e:
        raise WeatherToolError("timeout", "The weather service timed out. Please try again shortly.") from e
    except requests.RequestException as e:
        raise WeatherToolError(
            "service_unavailable", f"The weather service is unavailable ({type(e).__name__})."
        ) from e


def geocode(city: str) -> dict:
    data = _get(GEOCODE_URL, {"name": city, "count": 1, "language": "en", "format": "json"})
    results = data.get("results") or []
    if not results:
        raise WeatherToolError("unknown_city", f"Could not find a city called '{city}'.")
    r = results[0]
    return {"name": r["name"], "country": r.get("country", ""), "lat": r["latitude"], "lon": r["longitude"]}


def get_weather_forecast(city: str, date_or_month: str, today: date | None = None) -> dict:
    """Return weather for a city and a date or month. Never raises; errors come back as a dict."""
    today = today or date.today()
    try:
        inp = WeatherInput(city=city, date_or_month=date_or_month)
        start, end, kind = parse_period(inp.date_or_month, today)
        place = geocode(inp.city)
        url = FORECAST_URL if kind == "forecast" else ARCHIVE_URL
        data = _get(
            url,
            {
                "latitude": place["lat"],
                "longitude": place["lon"],
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "daily": DAILY_VARS,
                "timezone": "auto",
            },
        )
        result = {
            "city": place["name"],
            "country": place["country"],
            "period": f"{start.isoformat()} to {end.isoformat()}",
            "source": kind,
            **summarise_daily(data.get("daily") or {}),
        }
        if kind == "historical_average":
            result["note"] = (
                f"Too far ahead for a real forecast; based on observed weather for "
                f"{calendar.month_name[start.month]} {start.year}. Treat as typical conditions."
            )
        log_event("weather_ok", city=place["name"], source=kind, conditions=result["conditions"])
        return result
    except ValidationError as e:
        err = {
            "error": f"Invalid input: {e.errors()[0]['loc'][0]} {e.errors()[0]['msg']}",
            "error_type": "invalid_input",
        }
    except WeatherToolError as e:
        err = {"error": str(e), "error_type": e.error_type}
    except Exception as e:  # last-resort guard: a tool must never crash the agent
        err = {
            "error": f"Unexpected weather tool failure ({type(e).__name__}).",
            "error_type": "internal_error",
        }
    log_event("weather_error", city=city, date_or_month=date_or_month, **err)
    return err
