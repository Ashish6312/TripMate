"""Scripted stand-in for the chat model, so orchestration tests need no API key or credits."""

from langchain_core.messages import AIMessage


def tool_call(name: str, call_id: str = "c1", **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


class ScriptedLLM:
    """Returns pre-written AIMessages in order and records the messages it was given."""

    def __init__(self, responses: list[AIMessage]):
        self.responses = list(responses)
        self.calls: list[list] = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("LLM called more times than scripted")
        return self.responses.pop(0)


class FailingLLM(ScriptedLLM):
    def __init__(self):
        super().__init__([])

    def invoke(self, messages):
        raise ConnectionError("Groq unreachable")
