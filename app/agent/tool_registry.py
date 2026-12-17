"""LLM-facing tool definitions. The docstrings and arg descriptions here ARE the schema the LLM sees.

Business logic lives in app/tools/*; this file only adapts it for tool calling.
"""

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.tools.destination_rag import search_destination_guide as _search
from app.tools.weather import get_weather_forecast as _weather


class GuideArgs(BaseModel):
    query: str = Field(
        description="Natural-language question or topic, including the destination, "
        "e.g. 'visa requirements for Japan' or 'packing tips Reykjavik winter'."
    )


class WeatherArgs(BaseModel):
    city: str = Field(description="City name, e.g. 'Tokyo'.")
    date_or_month: str = Field(description="A month name (e.g. 'January') or a date in YYYY-MM-DD format.")


@tool("search_destination_guide", args_schema=GuideArgs)
def search_destination_guide(query: str) -> list[str]:
    """Search the curated destination guide for visa/entry rules, best time to visit, local customs,
    packing tips, and safety & health notes. Returns the most relevant text passages, each labelled
    with its city and section."""
    return _search(query)


@tool("get_weather_forecast", args_schema=WeatherArgs)
def get_weather_forecast(city: str, date_or_month: str) -> dict:
    """Get weather for a city for a specific date or a month: conditions, temperature range in C,
    rainy-day percentage and snowfall. Dates within 16 days use a live forecast; months or later
    dates return typical conditions from the same month last year (source='historical_average')."""
    return _weather(city, date_or_month)


TOOLS = [search_destination_guide, get_weather_forecast]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
