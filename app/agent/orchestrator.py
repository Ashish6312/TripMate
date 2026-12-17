"""LangGraph orchestrator: LLM decides which tools to call; graph executes them and loops back.

START -> agent --(tool_calls & under step cap)--> tools -> agent ... -> END
"""

import json
import time
import uuid
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from app.agent.prompts import build_system_prompt
from app.agent.state import AgentState
from app.agent.tool_registry import TOOLS, TOOLS_BY_NAME
from app.config.logging_setup import log_event, request_id_var
from app.config.settings import settings

MAX_QUERY_CHARS = 1000
TOOL_PURPOSE = {
    "search_destination_guide": "needs destination guide facts",
    "get_weather_forecast": "needs weather for a place and time",
}
LLM_FAILURE_MESSAGE = (
    "Sorry, I couldn't reach the language model service just now, so I can't answer "
    "reliably. Please try again in a moment."
)


@dataclass
class AgentResult:
    request_id: str
    answer: str
    trace: list[dict] = field(default_factory=list)

    @property
    def tools_called(self) -> list[str]:
        return [e["tool"] for e in self.trace if e["type"] == "tool_call"]


def _summary(value, limit: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


def _is_error(result) -> bool:
    if isinstance(result, dict):
        return "error" in result
    if isinstance(result, list) and result and isinstance(result[0], str):
        return result[0].startswith(("ERROR:", "NO_RESULTS:"))
    return False


def default_llm() -> BaseChatModel:
    from langchain_groq import ChatGroq

    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatGroq(
        model=settings.groq_model, api_key=settings.groq_api_key, temperature=0, timeout=30, max_retries=2
    )


def build_graph(llm: BaseChatModel):
    llm_with_tools = llm.bind_tools(TOOLS)

    def agent_node(state: AgentState) -> dict:
        step = state["steps"] + 1
        # On the last allowed step, call the LLM without tools so it must produce an answer.
        model = llm if step >= settings.max_agent_steps else llm_with_tools
        response: AIMessage = model.invoke(state["messages"])

        events = []
        if response.tool_calls:
            # Prefer the model's own one-line note; reasoning models often leave content empty, so fall
            # back to a description of the observable decision (never the hidden reasoning tokens).
            note = (response.content or "").strip() or "LLM selected: " + "; ".join(
                f"{tc['name']} ({TOOL_PURPOSE.get(tc['name'], 'unknown tool')})" for tc in response.tool_calls
            )
            event = {
                "type": "decision",
                "step": step,
                "explanation": _summary(note),
                "tools": [{"tool": tc["name"], "args": tc["args"]} for tc in response.tool_calls],
            }
        else:
            event = {
                "type": "decision",
                "step": step,
                "explanation": "No (further) tools needed; answering.",
                "tools": [],
            }
        events.append(event)
        log_event("agent_decision", **{k: v for k, v in event.items() if k != "type"})
        return {"messages": [response], "steps": step, "trace": events}

    def tools_node(state: AgentState) -> dict:
        last: AIMessage = state["messages"][-1]
        messages, events = [], []
        for tc in last.tool_calls:  # executed in the order the LLM listed them
            name, args = tc["name"], tc["args"]
            started = time.perf_counter()
            tool = TOOLS_BY_NAME.get(name)
            try:
                if tool is None:
                    result = {"error": f"Unknown tool '{name}'.", "error_type": "unknown_tool"}
                else:
                    result = tool.invoke(args)
            except Exception as e:  # e.g. LLM sent args that fail the schema
                result = {
                    "error": f"Tool call failed: {type(e).__name__}: {_summary(str(e), 150)}",
                    "error_type": "tool_exception",
                }
            status = "error" if _is_error(result) else "ok"
            event = {
                "type": "tool_call",
                "tool": name,
                "args": args,
                "status": status,
                "duration_ms": round((time.perf_counter() - started) * 1000),
                "result_summary": _summary(result),
            }
            events.append(event)
            log_event("tool_call", **{k: v for k, v in event.items() if k != "type"})
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False, default=str),
                    tool_call_id=tc["id"],
                    name=name,
                )
            )
        return {"messages": messages, "trace": events}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state["steps"] < settings.max_agent_steps:
            return "tools"
        return END

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


class TripMateAgent:
    def __init__(self, llm: BaseChatModel | None = None, cities: list[str] | None = None):
        self._llm = llm
        self._cities = cities
        self._graph = None

    def _ensure_ready(self):
        if self._graph is None:
            if self._cities is None:
                from app.tools.destination_rag import covered_destinations

                self._cities = covered_destinations()
            self._graph = build_graph(self._llm or default_llm())

    def run(self, query: str) -> AgentResult:
        request_id = uuid.uuid4().hex[:8]
        request_id_var.set(request_id)
        log_event("request_received", query=query if isinstance(query, str) else repr(query))

        # Input validation happens before spending an LLM call.
        if not isinstance(query, str) or not query.strip():
            answer = "Please type a travel question, e.g. 'What's the weather in Tokyo in January?'"
            log_event("request_rejected", reason="empty_input")
            return AgentResult(request_id, answer, [{"type": "rejected", "reason": "empty_input"}])
        query = query.strip()
        if len(query) > MAX_QUERY_CHARS:
            answer = (
                f"Your message is too long ({len(query)} characters). Please keep it under {MAX_QUERY_CHARS}."
            )
            log_event("request_rejected", reason="too_long", length=len(query))
            return AgentResult(request_id, answer, [{"type": "rejected", "reason": "too_long"}])

        try:
            self._ensure_ready()
            state = self._graph.invoke(
                {
                    "messages": [SystemMessage(build_system_prompt(self._cities)), HumanMessage(query)],
                    "steps": 0,
                    "trace": [],
                }
            )
        except Exception as e:
            log_event(
                "agent_error",
                error_type=type(e).__name__,
                error=_summary(str(e), 200),
                fallback="llm_failure_message",
            )
            return AgentResult(
                request_id, LLM_FAILURE_MESSAGE, [{"type": "error", "error_type": type(e).__name__}]
            )

        answer = (state["messages"][-1].content or "").strip() or "Sorry, I couldn't produce an answer."
        log_event("request_completed", steps=state["steps"], answer_chars=len(answer))
        return AgentResult(request_id, answer, state["trace"])
