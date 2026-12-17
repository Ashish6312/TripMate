"""LangGraph state for one agent run."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # add_messages appends instead of overwriting
    steps: int  # LLM calls made so far (loop guard)
    trace: Annotated[list[dict], operator.add]  # observable events returned to the caller
