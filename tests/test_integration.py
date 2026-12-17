"""End-to-end multi-tool flow: graph + real RAG (FAISS + embeddings) + real weather tool code.

Only the two external dependencies are faked: the LLM (scripted) and Open-Meteo HTTP (canned).
"""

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

    # 1. Both tools ran successfully, in order.
    calls = [e for e in result.trace if e["type"] == "tool_call"]
    assert [c["tool"] for c in calls] == ["search_destination_guide", "get_weather_forecast"]
    assert all(c["status"] == "ok" for c in calls)

    # 2. Real RAG retrieved the Tokyo packing chunk; real weather code summarised the mocked data.
    synthesis_input = {m.name: m.content for m in llm.calls[1] if isinstance(m, ToolMessage)}
    rag = json.loads(synthesis_input["search_destination_guide"])
    assert rag[0].startswith("[Tokyo, Japan | Packing Tips]")
    wx = json.loads(synthesis_input["get_weather_forecast"])
    assert wx["temp_range_c"] == [-2, 10] and wx["source"] == "historical_average"

    # 3. System prompt listed the real covered cities from the index.
    assert "Reykjavik, Iceland" in llm.calls[0][0].content

    # 4. One coherent final answer, and the trace was written to the JSON log.
    assert result.answer.startswith("Bring warm layers")
    records = [json.loads(line) for line in settings.log_file.read_text(encoding="utf-8").splitlines()]
    mine = {r["event"] for r in records if r["request_id"] == result.request_id}
    assert {"request_received", "agent_decision", "tool_call", "request_completed"} <= mine
