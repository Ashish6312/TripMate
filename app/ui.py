"""Minimal demo UI. Run with: streamlit run app/ui.py"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit runs this file as a script
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st  # noqa: E402

from app.agent.orchestrator import TripMateAgent  # noqa: E402

EXAMPLES = [
    "What are the visa requirements for Japan?",
    "What's the weather in Reykjavik in February?",
    "I'm travelling to Tokyo in January. What should I pack?",
    "Can you book my flight to Tokyo?",
    "Do I need a visa for Paris?",
]


@st.cache_resource(show_spinner="Loading embedding model and index...")
def get_agent() -> TripMateAgent:
    agent = TripMateAgent()
    agent._ensure_ready()  # load the model up front so the first question isn't slow
    return agent


def show_trace(result) -> None:
    tools = result.tools_called
    label = f"Trace · {', '.join(tools) if tools else 'no tools'} · request {result.request_id}"
    with st.expander(label):
        for e in result.trace:
            if e["type"] == "decision":
                st.markdown(f"**Step {e['step']}** · {e['explanation']}")
                for t in e["tools"]:
                    st.code(f"{t['tool']}({json.dumps(t['args'], ensure_ascii=False)})", language="python")
            elif e["type"] == "tool_call":
                icon = "✅" if e["status"] == "ok" else "⚠️"
                st.markdown(f"{icon} `{e['tool']}` returned in {e['duration_ms']} ms")
                st.caption(e["result_summary"])
            else:
                st.write(e)


st.set_page_config(page_title="TripMate", page_icon="✈️")
st.title("TripMate")
st.caption("Travel questions for Tokyo, Reykjavik, Bangkok and Barcelona. Weather works for any city.")

agent = get_agent()
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("Try an example")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state.pending = q
    if st.button("Clear chat"):
        st.session_state.history = []

for question, result in st.session_state.history:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.markdown(result.answer)
        show_trace(result)

typed = st.chat_input("Ask about visas, weather, packing, customs...")
question = typed or st.session_state.pop("pending", None)
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        result = agent.run(question)
        st.markdown(result.answer)
        show_trace(result)
    st.session_state.history.append((question, result))
