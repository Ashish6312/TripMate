"""CLI entry point.

python -m app.main "What should I pack for Tokyo in January?"   # one query
python -m app.main                                            # interactive
add --trace to print the tool-call trace for each answer
"""

import argparse
import json
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def print_trace(result) -> None:
    print(f"\n--- trace (request {result.request_id}) ---")
    for e in result.trace:
        if e["type"] == "decision":
            tools = (
                ", ".join(f"{t['tool']}({json.dumps(t['args'], ensure_ascii=False)})" for t in e["tools"])
                or "none"
            )
            print(f"[step {e['step']}] decide: {e['explanation']}\n          tools: {tools}")
        elif e["type"] == "tool_call":
            print(f"  -> {e['tool']} [{e['status']}, {e['duration_ms']} ms]: {e['result_summary']}")
        else:
            print(f"  {e}")
    print("---")


def main() -> None:
    parser = argparse.ArgumentParser(description="TripMate travel agent")
    parser.add_argument("query", nargs="*", help="question to ask (omit for interactive mode)")
    parser.add_argument("--trace", action="store_true", help="print the tool-call trace")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from app.agent.orchestrator import TripMateAgent

    agent = TripMateAgent()

    def ask(q: str) -> None:
        result = agent.run(q)
        if args.trace:
            print_trace(result)
        print(f"\nTripMate: {result.answer}\n")

    if args.query:
        ask(" ".join(args.query))
        return

    print("TripMate - ask a travel question (Ctrl+C or 'exit' to quit)")
    while True:
        try:
            q = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        if q.strip().lower() in {"exit", "quit"}:
            break
        ask(q)


if __name__ == "__main__":
    main()
