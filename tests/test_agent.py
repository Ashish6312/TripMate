"""Orchestrator tests.

Part 1 (always runs): a scripted LLM drives the graph, so we test the plumbing deterministically:
tool execution order, no-tool path, loop cap, error handling, input validation.

Part 2 (opt-in, `TRIPMATE_LIVE=1`): the real Groq model must pick the right tools for sample
queries. This is the true test of dynamic tool selection; it costs a few API calls.
"""

import os

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import orchestrator
from app.agent.orchestrator import LLM_FAILURE_MESSAGE, TripMateAgent
from app.config.settings import settings
from tests.fakes import FailingLLM, ScriptedLLM, tool_call

CITIES = ["Tokyo, Japan"]


@pytest.fixture
def stub_tools(monkeypatch):
    """Replace the real tools' business logic with canned results and record calls."""
    calls = []

    def fake_search(query):
        calls.append(("search_destination_guide", {"query": query}))
        return ["[Tokyo, Japan | Packing Tips] Layered clothing works well."]

    def fake_weather(city, date_or_month):
        calls.append(("get_weather_forecast", {"city": city, "date_or_month": date_or_month}))
        return {"city": city, "conditions": "cold", "temp_range_c": [-2, 10], "source": "historical_average"}

    monkeypatch.setattr("app.agent.tool_registry._search", fake_search)
    monkeypatch.setattr("app.agent.tool_registry._weather", fake_weather)
    return calls


def test_single_tool_flow(stub_tools):
    llm = ScriptedLLM(
        [
            AIMessage("", tool_calls=[tool_call("search_destination_guide", query="visa for Japan")]),
            AIMessage("Most visitors can enter Japan visa-free for 90 days."),
        ]
    )
    result = TripMateAgent(llm=llm, cities=CITIES).run("Do I need a visa for Japan?")
    assert result.tools_called == ["search_destination_guide"]
    assert stub_tools == [("search_destination_guide", {"query": "visa for Japan"})]
    assert "visa-free" in result.answer
    assert llm.bound_tools == ["search_destination_guide", "get_weather_forecast"]


def test_multi_tool_flow_runs_in_llm_order_and_feeds_results_back(stub_tools):
    llm = ScriptedLLM(
        [
            AIMessage(
                "I need the guide and the weather.",
                tool_calls=[
                    tool_call("search_destination_guide", "c1", query="packing Tokyo"),
                    tool_call("get_weather_forecast", "c2", city="Tokyo", date_or_month="January"),
                ],
            ),
            AIMessage("Pack layers; expect -2 to 10 C."),
        ]
    )
    result = TripMateAgent(llm=llm, cities=CITIES).run("Packing for Tokyo in January?")

    assert [c[0] for c in stub_tools] == ["search_destination_guide", "get_weather_forecast"]
    assert result.tools_called == ["search_destination_guide", "get_weather_forecast"]
    # The second LLM call (synthesis) must have received both tool results.
    tool_msgs = [m for m in llm.calls[1] if isinstance(m, ToolMessage)]
    assert {m.name for m in tool_msgs} == {"search_destination_guide", "get_weather_forecast"}
    assert "Layered clothing" in tool_msgs[0].content and "temp_range_c" in tool_msgs[1].content
    decision = result.trace[0]
    assert decision["type"] == "decision" and decision["explanation"] == "I need the guide and the weather."


def test_no_tool_flow(stub_tools):
    llm = ScriptedLLM([AIMessage("Hi! Where are you headed?")])
    result = TripMateAgent(llm=llm, cities=CITIES).run("Hello!")
    assert result.tools_called == [] and stub_tools == []
    assert len(llm.calls) == 1


def test_out_of_scope_answer_has_no_tool_calls(stub_tools):
    llm = ScriptedLLM([AIMessage("I can't book flights, but I can help with visas and weather.")])
    result = TripMateAgent(llm=llm, cities=CITIES).run("Book my flight to Tokyo")
    assert result.tools_called == []
    assert "can't book" in result.answer


def test_explanation_fallback_when_model_gives_none(stub_tools):
    llm = ScriptedLLM(
        [
            AIMessage("", tool_calls=[tool_call("get_weather_forecast", city="Tokyo", date_or_month="May")]),
            AIMessage("Mild."),
        ]
    )
    result = TripMateAgent(llm=llm, cities=CITIES).run("Weather Tokyo May")
    assert result.trace[0]["explanation"].startswith("LLM selected: get_weather_forecast")


def test_loop_is_capped(stub_tools, monkeypatch):
    """A model that keeps asking for tools is stopped; the last step runs without tools."""
    looping = [
        AIMessage("", tool_calls=[tool_call("search_destination_guide", f"c{i}", query="x y z")])
        for i in range(settings.max_agent_steps - 1)
    ]
    llm = ScriptedLLM(looping + [AIMessage("Final answer after cap.")])
    result = TripMateAgent(llm=llm, cities=CITIES).run("loop forever")
    assert len(llm.calls) == settings.max_agent_steps
    assert result.answer == "Final answer after cap."


def test_unknown_tool_requested(stub_tools):
    llm = ScriptedLLM(
        [
            AIMessage("", tool_calls=[tool_call("book_flight", destination="Tokyo")]),
            AIMessage("I can't book flights."),
        ]
    )
    result = TripMateAgent(llm=llm, cities=CITIES).run("book it")
    assert result.trace[1]["status"] == "error" and "Unknown tool" in result.trace[1]["result_summary"]


def test_bad_tool_args_become_error_not_crash(stub_tools):
    llm = ScriptedLLM(
        [
            AIMessage("", tool_calls=[tool_call("get_weather_forecast", city="Tokyo")]),  # missing arg
            AIMessage("I need a month to check the weather."),
        ]
    )
    result = TripMateAgent(llm=llm, cities=CITIES).run("weather tokyo")
    assert result.trace[1]["status"] == "error"
    assert result.answer == "I need a month to check the weather."


def test_tool_error_is_marked_in_trace(monkeypatch):
    monkeypatch.setattr(
        "app.agent.tool_registry._weather",
        lambda city, date_or_month: {"error": "timed out", "error_type": "timeout"},
    )
    llm = ScriptedLLM(
        [
            AIMessage("", tool_calls=[tool_call("get_weather_forecast", city="Tokyo", date_or_month="May")]),
            AIMessage("The weather service timed out."),
        ]
    )
    result = TripMateAgent(llm=llm, cities=CITIES).run("weather tokyo may")
    assert result.trace[1]["status"] == "error"


def test_llm_failure_returns_friendly_message():
    result = TripMateAgent(llm=FailingLLM(), cities=CITIES).run("visa Japan?")
    assert result.answer == LLM_FAILURE_MESSAGE
    assert result.trace[0]["type"] == "error"


@pytest.mark.parametrize("bad", ["", "   ", None, "x" * (orchestrator.MAX_QUERY_CHARS + 1)])
def test_invalid_input_rejected_before_llm(bad):
    llm = ScriptedLLM([])
    result = TripMateAgent(llm=llm, cities=CITIES).run(bad)
    assert result.trace[0]["type"] == "rejected"
    assert llm.calls == []


live = pytest.mark.skipif(
    os.getenv("TRIPMATE_LIVE") != "1" or not settings.groq_api_key,
    reason="set TRIPMATE_LIVE=1 and GROQ_API_KEY to run live LLM tool-selection tests",
)


@pytest.fixture(scope="module")
def live_agent():
    return TripMateAgent()


@live
@pytest.mark.parametrize(
    "query,expected",
    [
        ("What are the visa requirements for Japan?", {"search_destination_guide"}),
        ("Is it safe to drink tap water in Bangkok?", {"search_destination_guide"}),
        ("What's the weather in Tokyo in January?", {"get_weather_forecast"}),
        ("How cold is Reykjavik in February?", {"get_weather_forecast"}),
        (
            "I'm travelling to Tokyo in January. What should I pack?",
            {"search_destination_guide", "get_weather_forecast"},
        ),
        ("What should I wear in Barcelona in October?", {"search_destination_guide", "get_weather_forecast"}),
        ("Hello!", set()),
        ("Can you book my flight to Tokyo?", set()),
    ],
)
def test_live_tool_selection(live_agent, query, expected):
    result = live_agent.run(query)
    assert set(result.tools_called) == expected, result.trace
