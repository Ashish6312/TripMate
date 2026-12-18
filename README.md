# TripMate

The agent core of a travel assistant. You ask a question in plain English; an LLM decides which
tools it needs (a RAG search over four destination guides, a weather lookup, both, or neither),
calls them, and writes one answer from the results. Every decision and tool call is logged as JSON.

There is no keyword routing. The graph only checks whether the model asked for a tool; which tool,
and with what arguments, is the model's choice based on the tool schemas below.

## Setup

Requires Python 3.10+ (developed on 3.13). A free Groq API key is needed for the LLM; weather uses
Open-Meteo, which needs no key.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then put your GROQ_API_KEY in .env
python -m app.rag.ingestion       # builds the FAISS index in data/index/ (also built lazily on first use)
```

The first run downloads the embedding model (~420 MB).

## Running

```bash
python -m app.main --trace "I'm travelling to Tokyo in January. What should I pack?"
python -m app.main --trace        # interactive
```

For a demo there is also a small Streamlit chat page. Each answer has an expandable trace showing
which tools ran, with what arguments, and what they returned:

```bash
streamlit run app/ui.py           # opens http://localhost:8501
```

Walkthrough / demo video: https://drive.google.com/file/d/1tcJY09LYUnAkliFyihCEgRKroaH2YyIi/view?usp=sharing

`--trace` prints each decision and tool call. Every run also appends JSON lines to `logs/trace.jsonl`,
all tagged with a request ID.

## Tests

```bash
pytest                            # 49 offline tests, no API key or network needed
TRIPMATE_LIVE=1 pytest -k live    # 8 tool-selection tests against the real Groq model
```

| File | What it covers |
|---|---|
| `tests/test_weather.py` | date parsing, summarising, unknown city, timeout, HTTP failure, bad input (HTTP faked) |
| `tests/test_rag.py` | chunking, correct top hit for 5 queries, off-topic queries rejected, failures reported |
| `tests/test_agent.py` | graph behaviour with a scripted LLM: single/multi/no-tool, step cap, bad tool args, LLM outage, input validation. Plus the opt-in live selection tests |
| `tests/test_integration.py` | packing question end to end: real graph, real FAISS retrieval, real weather code; only the LLM and HTTP are faked |

The scripted LLM tests check the plumbing. They can't tell you whether the real model picks the right
tools, which is why the live tests exist. Last run: 8/8 passed with `openai/gpt-oss-120b`.

## Architecture

```mermaid
flowchart LR
    U([User]) --> CLI[main.py]
    CLI --> RUN[TripMateAgent.run<br/>validate input, set request id]
    RUN --> A

    subgraph Graph [LangGraph]
        A[agent node] -- tool_calls and steps < 6 --> T[tools node]
        T -- ToolMessages --> A
    end

    A <--> LLM[(Groq<br/>gpt-oss-120b)]
    T --> RAG[search_destination_guide]
    T --> WX[get_weather_forecast]

    subgraph RAGsub [RAG]
        RAG --> EMB[all-mpnet-base-v2<br/>embeddings]
        EMB --> FAISS[(FAISS IndexFlatIP<br/>20 chunks)]
    end

    WX --> OM[(Open-Meteo<br/>geocoding, forecast, archive)]
    A -- no tool_calls --> ANS([Final answer + trace])
    T -. JSON events .-> LOG[(logs/trace.jsonl)]
    A -. JSON events .-> LOG
```

A request goes through these steps:

1. `run()` rejects empty or over-long input before any LLM call.
2. The **agent node** sends the system prompt, the question and any earlier tool results to the LLM,
   with both tools bound.
3. If the reply contains tool calls, the **tools node** runs them in the order given and appends each
   result as a `ToolMessage`. Control goes back to step 2.
4. When the reply has no tool calls, that reply is the answer. On step 6 the model is called without
   tools, so the loop always ends.

```
app/
  agent/       orchestrator.py (graph), prompts.py, state.py, tool_registry.py (LLM-facing schemas)
  tools/       destination_rag.py, weather.py   business logic, validation, never raise
  rag/         ingestion.py (chunking), embeddings.py, vector_store.py (FAISS + persistence)
  config/      settings.py (env vars), logging_setup.py (JSON logs)
  main.py      CLI
data/destination_guides/   the provided data pack (4 cities)
examples/      recorded runs and their JSON log
```

`app/tools` knows nothing about LangChain, and `app/rag` knows nothing about tools or LLMs.
`tool_registry.py` is the only place where the two meet.

## Tool schemas (as sent to the LLM)

Generated from `app/agent/tool_registry.py` with `convert_to_openai_tool`:

```json
{
  "name": "search_destination_guide",
  "description": "Search the curated destination guide for visa/entry rules, best time to visit, local customs, packing tips, and safety & health notes. Returns the most relevant text passages, each labelled with its city and section.",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "Natural-language question or topic, including the destination, e.g. 'visa requirements for Japan' or 'packing tips Reykjavik winter'."
      }
    },
    "required": ["query"]
  }
}
```

```json
{
  "name": "get_weather_forecast",
  "description": "Get weather for a city for a specific date or a month: conditions, temperature range in C, rainy-day percentage and snowfall. Dates within 16 days use a live forecast; months or later dates return typical conditions from the same month last year (source='historical_average').",
  "parameters": {
    "type": "object",
    "properties": {
      "city": { "type": "string", "description": "City name, e.g. 'Tokyo'." },
      "date_or_month": { "type": "string", "description": "A month name (e.g. 'January') or a date in YYYY-MM-DD format." }
    },
    "required": ["city", "date_or_month"]
  }
}
```

**Return values.** `search_destination_guide` returns `List[str]`, each string prefixed with its
source, e.g. `[Tokyo, Japan | Packing Tips] ...`. If nothing scores above the threshold it returns
a single `NO_RESULTS: ... It only covers: <cities>` string. On failure it returns a single `ERROR: ...`
string. `get_weather_forecast` returns:

```json
{"city": "Tokyo", "country": "Japan", "period": "2026-01-01 to 2026-01-31",
 "source": "historical_average", "conditions": "cold, some snow, mostly dry",
 "temp_range_c": [-4, 17], "avg_high_c": 10.0, "avg_low_c": 0.7,
 "rainy_days_pct": 3, "snowfall_cm_total": 1.0, "note": "..."}
```
On failure it returns `{"error": "...", "error_type": "timeout" | "unknown_city" | "unparseable_date" | "past_date" | "missing_data" | "service_unavailable" | "invalid_input"}`.

## Example runs

These are copied from real runs. The full output is in [examples/runs.txt](examples/runs.txt) and the
matching JSON log is in [examples/trace.jsonl](examples/trace.jsonl). Long answers are shortened here.

**1. Single tool (RAG)**
```
$ python -m app.main --trace "What are the visa requirements for Japan?"
[step 1] decide: LLM selected: search_destination_guide (needs destination guide facts)
          tools: search_destination_guide({"query": "visa requirements for Japan"})
  -> search_destination_guide [ok, 9087 ms]: ["[Tokyo, Japan | Visa & Entry] Many nationalities — including most EU countries, ...
[step 2] decide: No (further) tools needed; answering.

TripMate: Most EU nationals, the UK, the United States, Canada, Australia ... can enter Japan
visa-free for short tourist stays (usually up to 90 days) ... Always double-check the latest
requirements with the official Japanese embassy or consulate before you travel.
```

**2. Multi-tool (packing)**
```
$ python -m app.main --trace "I'm travelling to Tokyo in January. What should I pack?"
[step 1] decide: LLM selected: search_destination_guide (needs destination guide facts)
          tools: search_destination_guide({"query": "packing tips Tokyo winter"})
  -> search_destination_guide [ok, 8783 ms]: ["[Tokyo, Japan | Packing Tips] Layered clothing works well ...
[step 2] decide: LLM selected: get_weather_forecast (needs weather for a place and time)
          tools: get_weather_forecast({"city": "Tokyo", "date_or_month": "January"})
  -> get_weather_forecast [ok, 1984 ms]: {"city": "Tokyo", ..., "source": "historical_average",
     "conditions": "cold, some snow, mostly dry", "temp_range_c": [-4, 17], ...}
[step 3] decide: No (further) tools needed; answering.

TripMate: Packing checklist for Tokyo – January
  Warm layers: insulated coat, sweaters/fleece, thermal base layers
  Accessories: hat, scarf, gloves
  Footwear: comfortable walking shoes ...
Why: the guide recommends layered clothing and comfortable walking shoes; historical-average
weather for January is -4 °C to 17 °C, cold with occasional snow and very little rain.
```

**3. Out of scope**
```
$ python -m app.main --trace "Can you book my flight to Tokyo?"
[step 1] decide: No (further) tools needed; answering.

TripMate: I'm sorry, but I can't book flights or make any reservations. However, I can help you
with ... visa requirements, the best time to visit, packing tips, safety advice, or typical
weather for Tokyo.
```

**4. Destination not in the guide**
```
$ python -m app.main --trace "Do I need a visa for Paris?"
[step 1] decide: No (further) tools needed; answering.

TripMate: I'm sorry—I don't have visa information for Paris. My guide currently covers Bangkok
(Thailand), Barcelona (Spain), Reykjavik (Iceland), and Tokyo (Japan).
```

A log line from run 2:
```json
{"ts": "...", "level": "INFO", "request_id": "fc03943b", "event": "tool_call", "tool": "get_weather_forecast",
 "args": {"city": "Tokyo", "date_or_month": "January"}, "status": "ok", "duration_ms": 1984, "result_summary": "..."}
```

## Design decisions

**LangGraph + Groq.** The flow is a loop with one branch, and LangGraph expresses that in about
twenty lines with an explicit step cap. Groq is free and fast. I listed the models on the account,
then tested tool calling on two candidates (`gpt-oss-120b`, `qwen3.8-27b`). Both worked, and I kept
the larger one. The model name comes from `.env`. The first model I had planned to use
(`llama-3.3-70b-versatile`) turned out to be unavailable, which is why the name isn't hardcoded.

**One chunk per section (20 chunks).** Every guide has the same five headed sections, and each one
is short and about a single topic. Fixed-size chunks would cut sentences in half, and a whole file
per chunk would mix visa and packing text in one vector. Each chunk is embedded with a
`City, Country | Section:` prefix, so that "visa for Thailand" finds Bangkok even though the body
text never says "Bangkok".

**Embedding model chosen by measurement.** I ran 8 queries with a known correct chunk and 3
off-topic queries against three models:

| Model | Correct top hit | Lowest correct score | Highest off-topic score |
|---|---|---|---|
| all-MiniLM-L6-v2 | 7/8 | 0.469 | 0.351 |
| bge-small-en-v1.5 | 7/8 | 0.738 | 0.685 |
| all-mpnet-base-v2 | 8/8 | 0.514 | 0.271 |

MiniLM returned Tokyo's customs chunk for "tipping customs in Spain", because the Tokyo text
literally says "Tipping is not customary". mpnet got all eight right and left a clear gap between
correct and off-topic scores. The `MIN_SCORE = 0.40` threshold sits inside that gap.

**FAISS `IndexFlatIP`.** Exact search over 20 normalised vectors takes microseconds, so an
approximate index would only add tuning for no benefit. The index is saved to disk so it isn't
rebuilt on every run.

**Open-Meteo, real data rather than a mock.** Forecasts only go 16 days ahead, but people ask about
"January". So a date inside that window gets the real forecast, and a month or a later date gets
last year's observed weather for that month from the archive API, labelled
`source: "historical_average"`. The system prompt tells the model to say so, and in run 2 it does.

**Tools never raise.** Each tool returns either data or an error value. That way an outage turns
into "the weather service timed out" in the answer, and there are no numbers in the result for the
model to repeat. The tools node also catches exceptions from bad arguments or unknown tool names.

**Decision explanations.** The prompt asks the model for a one-line note before tool calls.
gpt-oss usually leaves `content` empty and keeps its reasoning in a separate field. I don't log that
reasoning; the trace shows the model's note if it gave one, and otherwise the observable decision
(which tool, which arguments).

## Assumptions

- Single-turn questions; there is no conversation memory between queries.
- "Typical weather for a month" means one past year of observations, not a multi-year climate normal.
- The four guides are the whole knowledge base. Weather works for any city, but guide questions
  about other cities get an "I don't have that" answer.

## Known limitations

- **The model sometimes adds facts that aren't in the tool results.** In run 1 it says passports
  need "typically at least six months" of validity, while the source only says "sufficient
  remaining validity". The prompt reduces this but doesn't remove it. A check that compares claims in
  the answer against the retrieved text would be the next step.
- **"Typical" weather is a single year.** Tokyo's January range of -4 to 17 °C is last January's
  extremes. Averaging five years would be more representative.
- **Multi-tool calls happen one after another.** For packing questions the model usually asks for
  the guide first and the weather in a second round, which costs one more LLM call than asking for
  both at once.
- **The first RAG call takes about 9 s** because the embedding model loads then. In interactive mode
  this happens only once.
- **The off-topic threshold is tuned on 11 queries.** It will misjudge some edge cases. The prompt
  rule (check the city label on each chunk) is the second line of defence.
- **Month parsing is English only**, and "next week" style phrases depend on the LLM converting
  them to a date.

## Future improvements

- Multi-year climate averages for month-level weather.
- Conversation memory, using LangGraph's checkpointer, for follow-ups like "and in July?".
- A metadata filter on city in the RAG tool (an optional `city` argument), so retrieval doesn't rely
  on the embedding alone.
- A small evaluation set run in CI that checks tool selection and answer faithfulness, rather than
  only the 8 live tests.
- Asking the model to emit parallel tool calls, or a short planning step, for packing-type questions.

## Scalability

**RAG from 4 cities to several hundred.** Chunk count grows to a few thousand, which flat FAISS
still handles. The real problem is precision: "visa" would match hundreds of visa chunks. I'd store
city and country as metadata and filter on them before similarity search, either through a `city`
argument on the tool or a vector database with filters (Qdrant, pgvector). Past roughly 100k chunks
I'd switch to an approximate index (HNSW or IVF). Ingestion would become an incremental job keyed by
document hash, so only changed guides get re-embedded.

**Avoiding redundant tool and LLM calls.** Tool results can be cached with a TTL: guide results by
normalised query (static content, so a long TTL), weather by `(city, month)` (hours for forecasts, a
day or more for historical data). Whole answers can be cached by embedding the question and reusing
the answer when a previous question is very close. Within a single request, identical tool calls can
be deduplicated.

**Lowering LLM cost.** Route simple turns (greetings, refusals) to a small cheap model and send only
tool-using questions to the large one. Keep the system prompt short and stable so provider prompt
caching applies. Send only the top-k chunks, trimmed. Cap output tokens. Fix the "two rounds for
packing" issue so those questions take two LLM calls instead of three.

**Tool-selection latency with many tools.** Sending 50 tool schemas on every call costs tokens and
lowers accuracy. Instead, retrieve the few relevant tools per query (embed the tool descriptions and
pick the top 5), or group tools into domains behind a cheap classifier step. Independent tool calls
should run concurrently, and each tool should have its own timeout, as the weather tool already does.
