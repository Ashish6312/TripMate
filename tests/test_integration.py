"""End-to-end test with the real graph, RAG index and weather tool. The model and HTTP are faked."""

import json

from langchain_core.messages import AIMessage, ToolMessage

from app.agent.orchestrator import TripMateAgent
from app.config.settings import settings
from tests.fakes import ScriptedLLM, tool_call


def test_packing_question_end_to_end(fake_http):
    llm = ScriptedLLM(
        [
            AIMessage(
                "Packing needs the guide's tips and the weather.",
                tool_calls=[
                    tool_call("search_destination_guide", "c1", query="packing tips Tokyo winter"),
                    tool_call("get_weather_forecast", "c2", city="Tokyo", date_or_month="January"),
                ],
            ),
            AIMessage("Bring warm layers and walking shoes; expect about -2 to 10 C."),
        ]
    )

    result = TripMateAgent(llm=llm).run("I'm travelling to Tokyo in January. What should I pack?")

    calls = [e for e in result.trace if e["type"] == "tool_call"]
    assert [c["tool"] for c in calls] == ["search_destination_guide", "get_weather_forecast"]
    assert all(c["status"] == "ok" for c in calls)

    synthesis_input = {m.name: m.content for m in llm.calls[1] if isinstance(m, ToolMessage)}
    rag = json.loads(synthesis_input["search_destination_guide"])
    assert rag[0].startswith("[Tokyo, Japan | Packing Tips]")
    wx = json.loads(synthesis_input["get_weather_forecast"])
    assert wx["temp_range_c"] == [-2, 10] and wx["source"] == "historical_average"

    assert "Reykjavik, Iceland" in llm.calls[0][0].content

    assert result.answer.startswith("Bring warm layers")
    records = [json.loads(line) for line in settings.log_file.read_text(encoding="utf-8").splitlines()]
    mine = {r["event"] for r in records if r["request_id"] == result.request_id}
    assert {"request_received", "agent_decision", "tool_call", "request_completed"} <= mine
