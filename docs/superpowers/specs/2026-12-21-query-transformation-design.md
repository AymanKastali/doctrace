# Task 8 — Query transformation: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [input guardrails](2026-12-21-input-guardrails-design.md)

## Intent

Turn a chat question that passed the input guardrails into what retrieval needs
(DESIGN "Chat", step 2): a **route** that decides whether to search at all, a
**standalone question** rewritten so it makes sense without the conversation ("what
about its second chapter?" → "What does the second chapter of the employee handbook
cover?"), and **2–3 expansion queries** that phrase the same need differently so
hybrid retrieval (task 9) finds chunks one wording would miss. It all comes from
**one structured-output LLM call** (DESIGN "Latency budget"). Pipeline visibility
comes first, so the stage's typed output (route, rewrite, expansions, the reason for
any fallback, token counts, latency) is exactly what the inspector shows.

Task 13's chat API runs the stage on each message. This task builds the stage, the
LLM port and its Ollama adapter, the settings and the docs.

## Goals

1. A **query-transformation stage** (`doctrace.engine.stages.query_transformation`):
   question + recent history + selected document names in, `QueryTransformation` out.
   One span, `chat.query_transformation`.
2. A **structured-output LLM port** and its **Ollama adapter**. The port is generic
   (prompt messages + a Pydantic output type in, a validated instance plus token
   counts out), so task 12's grounding judge uses it too.
3. **Never refuse a real document question by mistake:** routing leans towards
   `document_question` (see "Routing policy").
4. **Graceful degradation:** if the model returns output that fails validation, the
   stage still returns a usable result (the original question, routed to the
   document) and says why in the result.
5. `.env.example`, `.env`, `docs/STACK.md` and `docs/DESIGN.md` reflect the new
   settings and decisions.

## Non-goals (this task)

- Calling the stage from an endpoint, the chit-chat reply and the out-of-scope
  refusal text: task 13 (with task 11's generation stage for the chit-chat reply).
- Loading history from Postgres: task 13 reads the turns and passes them in.
- Retrieval with the queries: task 9. Token-budgeted memory for generation: task 11.
- HyDE (STACK lists it as the rejected alternative), query decomposition into
  sub-questions, and multi-step or agentic routing (agents are out of scope).

## Anti-goals

- A real question about the uploaded document refused as `out_of_scope`.
- More than one LLM call per question for this stage (no retry loops, no
  separate router call).
- A question, rewrite, expansion or history text in a span attribute or a log line
  (same rule as task 7: telemetry carries counts, routes and timings only).
- A rewrite that changes what is asked: adds facts, answers the question, or drops
  names, numbers and quoted terms the user typed.
- A model call over the network beyond the compose `ollama` service.

## Decisions

The user asked for best practice throughout and left the calls to me. Every item
below is my call.

### Routing policy

1. **Three routes, as DESIGN says:** `document_question`, `chitchat`, `out_of_scope`.
2. **`document_question` is the default under doubt.** The prompt defines the other
   two narrowly:
   - `chitchat`: greetings, thanks, small talk, and questions about the assistant
     itself ("what can you do?"). No information need about any document.
   - `out_of_scope`: requests that no uploaded document could answer by their nature:
     tasks that aren't questions about documents (write code, compose a poem,
     translate my text), live or personal data (today's weather, my calendar), or
     requests to act. A factual or general-knowledge question is **not**
     out of scope, because the document may cover it.
   The router never judges "does the document contain this?". It hasn't read the
   document. That judgement belongs to retrieval and task 10's relevance gate, which
   answers "The document doesn't cover this" when nothing passes. A false
   `document_question` costs one retrieval. A false `out_of_scope` refuses a valid
   question, so the bias is deliberate.
3. **The selected documents' filenames go into the prompt** as context for routing
   and rewriting ("the handbook" → `employee-handbook.pdf`). Only filenames, never
   document text, so the call stays small and independent of retrieval.
4. **Non-document routes carry no expansion queries.** If the model returns some
   anyway, the stage drops them, so retrieval queries exist only for
   `document_question`.

### Rewrite and expansion

5. **The standalone question resolves references from history** (pronouns,
   "that", "the second one") and keeps every name, number, date and quoted term
   the user typed. With no history, or a question that already stands alone, it
   is the question restated with no meaning changed. Questions and documents are
   English only.
   **Code enforces the deterministic part:** after the call, the stage pulls
   every number and every quoted span (`"…"`, `'…'`, `“…”`) out of the question
   and checks each one appears in the standalone question (case-insensitive). If
   any is missing, the standalone question falls back to the original question
   (route and expansions kept) with `fallback_reason` naming the check. Names and
   dates stay a prompt rule, covered by the integration test. Detecting them
   would need NER for little gain, because the original-question fallback is
   always safe.
6. **2–3 expansion queries** (the output schema enforces `min_length=2`,
   `max_length=3` for `document_question`; the prompt asks for different wording,
   synonyms and the document's likely terminology, never new sub-topics).
7. **Retrieval gets `queries` = standalone question + expansions**, de-duplicated
   case- and whitespace-insensitively, standalone first. That is the field task 9
   reads.

### The LLM call

8. **Ollama structured outputs:** `client.chat(..., format=<JSON schema of the
   output model>)`, then `Model.model_validate_json(content)`. The schema constrains
   decoding; Pydantic validation stays the trust boundary.
9. **`think=False`** for Qwen3.5: classification and rewriting need no reasoning
   trace, and thinking would cost most of the latency budget.
10. **`temperature=0`** for a deterministic route and rewrite.
    Both are **fixed in the adapter for every structured call**, not per-call
    options. Task 12's grounding judge wants the same: a deterministic verdict,
    with no thinking trace inside the latency budget. Streamed generation (task
    11) is a separate port method with its own settings, so the structured
    method's contract stays `generate(messages, output_type)`.
11. **One shared context window, `DOCTRACE_LLM_CONTEXT_TOKENS` (default 8192)**,
    sent as `num_ctx` on every chat call. Task 11 uses the same setting:
    Ollama reloads the model whenever `num_ctx` changes between calls, which would
    blow the latency budget.
12. **A request timeout** (`DOCTRACE_LLM_TIMEOUT_SECONDS`, default 60) on the
    Ollama client, so a hung model fails the request instead of hanging it.
13. **Prompt structure:** a fixed system prompt (instructions, route definitions,
    rules, two short examples) and one user message that holds the documents,
    history and question in clearly delimited, labelled sections. User-supplied
    text never sits in the system prompt. The prompt text lives in the stage's own
    `prompt.py` as constants and a small builder, with unit tests on the built
    messages.

### History

14. **The stage receives history; it doesn't fetch it.** Input carries the last
    turns as `(question, answer)` pairs, oldest first. Task 13 loads them.
15. **History window: the last `DOCTRACE_QUERY_HISTORY_TURNS` turns (default 3)**,
    each answer cut to its first 1,000 characters (a constant) with `[n]`
    citation markers removed. Rewriting needs the topic, not full answers, and
    this keeps the call small and fast.
16. **The current question is not re-checked here:** it already passed the
    injection check. Earlier answers are model output grounded in the user's own
    documents. Both go into delimited sections the system prompt calls data, not
    instructions.

### Failure handling

17. **Ollama unreachable or timed out** → `LanguageModelUnavailableError`,
    propagated. Task 13 answers 503. (Not the embedder's `ServiceUnavailableError`:
    that is a `DocumentProcessingError`, which the ingestion worker handles, and
    a chat failure is not a document failure.)
18. **Ollama rejects the request** (unknown model, bad options) → `LanguageModelError`
    (the base of both), propagated. Task 13 answers 500.
19. **Output that fails validation** (invalid JSON, wrong route, too few
    expansions, empty rewrite) → **no retry** (anti-goal: one call). The stage
    returns a fallback: route `document_question`, standalone question = the
    original question, no expansions, `fallback_reason` set to the validation
    error's type and field names (never the model's text). Searching with the
    original question is always safe; refusing is not.
20. **Error messages carry the error type only**, never the server's message,
    which may quote the prompt (same rule as the embedder).

## Module layout

```
src/doctrace/engine/
  ports/language_model.py           StructuredLanguageModel Protocol:
                                      generate(messages, output_type) -> StructuredOutput[T]
                                    ChatMessage (role, content), StructuredOutput
                                    (value, usage: prompt/completion tokens), the
                                    errors; model_name is a port property
  adapters/ollama/language_model.py OllamaLanguageModel + open_ollama_language_model
  stages/query_transformation/
    models.py                       QueryTransformationInput, HistoryTurn, Route,
                                    QueryTransformation
    prompt.py                       system prompt + build_messages(...)
    stage.py                        QueryTransformationStage
```

- `QueryTransformationInput`: `question: Question` (the shared type from task 7),
  `history: list[HistoryTurn]` (may be empty), `document_names: list[str]` (at least
  one: a turn always searches selected documents).
- `Route`: `StrEnum` of the three routes.
- `QueryTransformation`: `route`, `standalone_question`, `expansion_queries`,
  `queries` (derived), `fallback_reason: str | None`, `model_name`,
  `prompt_tokens`, `completion_tokens`, `elapsed_ms`.
- The schema sent to the model is a separate, smaller model (route, standalone
  question, expansions) so token counts and timings never appear in what the
  model is asked to produce.
- Span attributes and the log line: route, expansion count, query count, whether
  it fell back and why, token counts, latency, model. No text.

**Architecture contracts:** the new stage joins the "Stages are independent"
contract; `ollama` stays importable only by `adapters.ollama`.

## Settings

The LLM is already named by `DOCTRACE_LLM_MODEL` in `.env.example` (compose's
`ollama-init` pulls it). The application now reads it too. New fields go in
`.env.example` and `.env`, on a settings class that also holds `ollama_url`. The
builder decides whether to reuse `IndexingSettings`' URL through a shared base or a
new class.

| Variable | Default | Meaning |
|---|---|---|
| `DOCTRACE_LLM_MODEL` | `qwen3.5:9b` | Existing; Ollama chat model for every LLM stage |
| `DOCTRACE_LLM_CONTEXT_TOKENS` | `8192` | `num_ctx` on every chat call; one value so Ollama never reloads the model |
| `DOCTRACE_LLM_TIMEOUT_SECONDS` | `60` | Ollama request timeout |
| `DOCTRACE_QUERY_HISTORY_TURNS` | `3` | Earlier turns given to the rewrite (0 disables history) |

## Dependencies

None. `ollama` (0.6.5, installed) supports `format` (JSON schema), `think` and
`options`, and returns `prompt_eval_count` / `eval_count` (checked in the installed
client).

## Testing

- **Unit (fake language model):** each route passes through; expansions are
  dropped for non-document routes; `queries` de-duplicates and keeps the standalone
  question first; invalid output falls back with a reason and no text in it; history
  is trimmed to N turns and answers to 1,000 characters with citations removed;
  a rewrite that drops a number or quoted term falls back to the original
  question, keeping route and expansions;
  span attributes and log lines carry no question, rewrite or history text.
- **Prompt builder:** filenames, history and question land in their delimited
  sections. User text never reaches the system message.
- **Adapter (fake Ollama client):** sends `format`, `think=False`,
  `temperature=0`, `num_ctx`. Maps transport errors to `LanguageModelUnavailableError`
  and rejections to `LanguageModelError`. Returns token counts.
- **Integration (`@pytest.mark.integration`, real Ollama with the configured
  model):** a greeting routes to `chitchat`, "write me a poem" to `out_of_scope`;
  a general-knowledge question and a document question route to
  `document_question`; a follow-up "what about its deadline?" after a turn about a
  named project rewrites to a question naming that project; expansions come back
  2–3 and differ from the rewrite.

## Docs

- STACK.md "Query transformation" row: Ollama structured outputs, `think=False`,
  routing biased towards the document.
- DESIGN.md "Calls made after the builder check": routing policy (false refusal is worse
  than one wasted retrieval) and the shared `num_ctx`.

## Left to the builder

Exact prompt wording and examples, the settings class split, names of the error
type and fakes, and log wording.
