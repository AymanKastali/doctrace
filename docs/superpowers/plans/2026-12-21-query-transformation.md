# Query Transformation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project overrides (CLAUDE.md wins over the skills):** make **no commits** while developing. There are no per-task commit steps. Load the `clean-code` skill before writing production code (`src/`). No per-task review: when all tasks are done, run `/clean-code:review <changed files> --fix` until the verdict is `approve`, then `make check`, then present for the author's review. Commits, push and PR happen only after approval (see "After approval").

**Goal:** A chat-side stage, `chat.query_transformation`, turns a guarded question into a route, a standalone rewrite and 2–3 expansion queries with one structured-output Ollama call, falling back to the original question whenever the model's output can't be trusted.

**Architecture:** A generic `StructuredLanguageModel` port (`doctrace.engine.ports.language_model`) with its errors; `OllamaLanguageModel` (`adapters/ollama/language_model.py`) implements it with `format=<JSON schema>`, `think=False`, `temperature=0`, shared `num_ctx`. The stage package `stages/query_transformation` holds the models, the prompt builder, the preserved-terms check and the stage; it is unit-tested on a fake language model and integration-tested against the compose Ollama.

**Tech Stack:** existing `ollama==0.6.5` (checked in the installed client: `Client.chat(model, messages, *, think, format, options, stream)`, response `message.content`, `prompt_eval_count`, `eval_count`; `Client(host, **httpx_kwargs)` so `timeout=` reaches httpx, whose `TimeoutException` is an `httpx.TransportError`), Pydantic v2, OpenTelemetry, structlog. No new dependencies.

**Spec:** [`docs/superpowers/specs/2026-12-21-query-transformation-design.md`](../specs/2026-12-21-query-transformation-design.md)

## Global Constraints

- Exactly one span, `chat.query_transformation`. Spans, log lines, error messages and `fallback_reason` never contain the question, rewrite, expansions, history or model output text.
- Exactly one LLM call per stage run; no retries.
- Settings (exact defaults, on new `ChatSettings`): `DOCTRACE_LLM_MODEL=qwen3.5:9b`, `DOCTRACE_LLM_CONTEXT_TOKENS=8192` (positive), `DOCTRACE_LLM_TIMEOUT_SECONDS=60` (positive), `DOCTRACE_QUERY_HISTORY_TURNS=3` (≥ 0; 0 disables history). `.env` stays key-for-key with `.env.example`.
- Every structured call sends `think=False`, `options={"temperature": 0, "num_ctx": <DOCTRACE_LLM_CONTEXT_TOKENS>}`, `format=<output_type.model_json_schema()>`, `stream=False`.
- History answers are cut to `MAX_HISTORY_ANSWER_CHARACTERS = 1000` after removing `[n]` citation markers.
- `document_question` replies need 2–3 expansion queries; non-document routes keep none.
- `ollama` importable only by `doctrace.engine.adapters.ollama`.

## Review Focus

1. **`DOCTRACE_QUERY_HISTORY_TURNS=0`**: no history reaches the prompt (beware `history[-0:]`, which is the whole list). Test in Task 3 (`test_zero_history_turns_sends_no_history`).
2. **A question that already stands alone, with no history**: `queries` starts with the rewrite and has no duplicate when an expansion repeats it with other casing or spacing. Test in Task 2 (`test_queries_dedupe_case_and_whitespace`).
3. **Apostrophes are not quotes** ("What's the company's policy on 'remote work'?"): only `remote work` counts as a quoted term, so a good rewrite doesn't trigger a fallback. Test in Task 2 (`test_apostrophes_are_not_quotes`).
4. **A number inside a longer number** ("section 3" rewritten as "section 2023"): counts as dropped (whole-number match), so the stage falls back. Test in Task 2 (`test_number_must_match_whole`).
5. **The model returns a giant or blank rewrite**: validation rejects it (same `Question` limits as user input) and the stage falls back. Test in Task 2 (`test_reply_rejects_blank_and_oversized_rewrite`).

---

### Task 1: Settings, language-model port, Ollama adapter

**Files:**
- Modify: `src/doctrace/engine/settings.py`, `.env.example` (comment on `DOCTRACE_LLM_MODEL` now says the app reads it too; new keys after it), `.env`, `src/doctrace/engine/adapters/ollama/embedder.py` (imports the moved error tuples), `src/doctrace/engine/adapters/ollama/__init__.py` (export the new opener/class if the package exports the embedder's), `pyproject.toml` ("Ollama stays in its adapter" guidance becomes "Reach it through the DenseEmbedder or StructuredLanguageModel port.")
- Create: `src/doctrace/engine/ports/language_model.py`, `src/doctrace/engine/adapters/ollama/client_errors.py`, `src/doctrace/engine/adapters/ollama/language_model.py`
- Test: `tests/engine/test_settings.py`, `tests/engine/adapters/test_ollama_language_model.py`

**Interfaces:**
- Produces in `settings.py`: `OllamaSettings(EngineSettings)` with `ollama_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")` (moved off `IndexingSettings`, which now subclasses `OllamaSettings`; `ApiSettings` is unchanged). `ChatSettings(OllamaSettings)` with `llm_model: str = "qwen3.5:9b"`, `llm_context_tokens: PositiveInt = 8192`, `llm_timeout_seconds: PositiveFloat = 60`, `query_history_turns: NonNegativeInt = 3`.
- Produces in `ports/language_model.py`:
  - `class ChatMessage(FrozenModel)`: `role: Literal["system", "user"]`, `content: str`.
  - `class TokenUsage(FrozenModel)`: `prompt_tokens: int | None`, `completion_tokens: int | None`.
  - `@dataclass(frozen=True, slots=True) class StructuredOutput[T: BaseModel]`: `value: T`, `usage: TokenUsage`.
  - `class LanguageModelError(Exception)`; `class LanguageModelUnavailableError(LanguageModelError)`; `class LanguageModelOutputError(LanguageModelError)` with `__init__(self, reason: str, usage: TokenUsage)`, attributes `reason`, `usage` (message = reason).
  - `class StructuredLanguageModel(Protocol)`: property `model_name -> str`; `generate[T: BaseModel](self, messages: Sequence[ChatMessage], output_type: type[T]) -> StructuredOutput[T]` (docstring: raises `LanguageModelUnavailableError` when unreachable, `LanguageModelOutputError` when the reply fails `output_type` validation, `LanguageModelError` when the server rejects the request).
- Produces in `adapters/ollama/client_errors.py`: `UNREACHABLE_ERRORS`, `REJECTED_ERRORS` (moved verbatim from `embedder.py` with their comment).
- Produces in `adapters/ollama/language_model.py`: `open_ollama_language_model(settings: ChatSettings) -> Generator[OllamaLanguageModel]` (context manager; `ollama.Client(host=str(settings.ollama_url), timeout=settings.llm_timeout_seconds)`); `OllamaLanguageModel(client: ollama.Client, model_name: str, context_tokens: int)`.

- [ ] **Step 1: Write failing tests**
  - `test_settings.py::test_chat_defaults`: `ChatSettings(_env_file=None)` has the four Global Constraints defaults and `ollama_url == HttpUrl("http://127.0.0.1:11434")`.
  - `test_settings.py::test_chat_limits`: `llm_context_tokens=0`, `llm_timeout_seconds=0`, `query_history_turns=-1` each raise `ValidationError`; `query_history_turns=0` is accepted.
  - `test_ollama_language_model.py` (stub client recording `chat(**kwargs)` like `test_ollama_embedder.py`'s `_StubClient`; a tiny `_Reply(BaseModel)` with `answer: str`):
    - `test_sends_schema_and_fixed_options`: the recorded call has `model="m"`, `messages=[{"role": "system", "content": ...}, {"role": "user", "content": ...}]`, `format == _Reply.model_json_schema()`, `think is False`, `options == {"temperature": 0, "num_ctx": 8192}`, `stream is False`.
    - `test_returns_validated_value_and_usage`: stub content `'{"answer": "x"}'`, `prompt_eval_count=120`, `eval_count=30` → `value == _Reply(answer="x")`, `usage == TokenUsage(prompt_tokens=120, completion_tokens=30)`; `model_name == "m"`.
    - `test_invalid_reply_raises_output_error_without_text`: content `'{"answer": 5, "secret": "CONFIDENTIAL"}'` and content `'not json CONFIDENTIAL'` each raise `LanguageModelOutputError` whose `reason` names the error type and field (`"string_type at answer"`, `"json_invalid"`), whose `usage` carries the counts, and `"CONFIDENTIAL" not in str(error)`.
    - `test_unreachable_maps_to_unavailable` (parametrized `ConnectionError()`, `httpx.ConnectTimeout("t")`, `httpx.ReadTimeout("t")`) → `LanguageModelUnavailableError`.
    - `test_rejection_maps_to_language_model_error` (`ollama.ResponseError("model 'm' not found SECRET")`) → `LanguageModelError`, not `LanguageModelUnavailableError`, and `"SECRET" not in str(error)`.
- [ ] **Step 2: Run** `uv run pytest tests/engine/test_settings.py tests/engine/adapters/test_ollama_language_model.py` → FAIL (missing names).
- [ ] **Step 3: Implement** settings, port, `client_errors.py` (embedder imports from it), adapter. Reason format: `"; ".join(f"{e['type']} at {'.'.join(map(str, e['loc']))}" if e["loc"] else e["type"] for e in error.errors(include_input=False, include_url=False))` from `pydantic.ValidationError` — never `msg` or `input`. Unavailable/rejected messages: `f"{model} call failed: {type(error).__name__}"` (embedder's rule).
- [ ] **Step 4: Run** the Step 2 tests and `uv run pytest tests/engine/adapters/test_ollama_embedder.py` → PASS; `make imports` → kept.

### Task 2: Stage models, preserved-terms check, prompt builder

**Files:**
- Create: `src/doctrace/engine/stages/query_transformation/__init__.py`, `models.py`, `preserved_terms.py`, `prompt.py`
- Test: `tests/engine/stages/query_transformation/test_models.py`, `test_preserved_terms.py`, `test_prompt.py`

**Interfaces:**
- Consumes: `ChatMessage` (Task 1), `Question` (`doctrace.engine.questions`).
- Produces in `models.py`:
  - `class Route(StrEnum)`: `DOCUMENT_QUESTION = "document_question"`, `CHITCHAT = "chitchat"`, `OUT_OF_SCOPE = "out_of_scope"`.
  - `class HistoryTurn(FrozenModel)`: `question: str`, `answer: str`.
  - `class QueryTransformationInput(FrozenModel)`: `question: Question`, `history: list[HistoryTurn] = []` (oldest first), `document_names: list[str]` (`min_length=1`).
  - `class TransformationReply(FrozenModel)` — the schema sent to the model: `route: Route`, `standalone_question: Question`, `expansion_queries: list[Question]` (`max_length=3`); a `model_validator(mode="after")` requires `len >= 2` when `route is DOCUMENT_QUESTION`.
  - `class QueryTransformation(FrozenModel)`: `route: Route`, `standalone_question: str`, `expansion_queries: list[str]`, `fallback_reason: str | None`, `model_name: str`, `prompt_tokens: int | None`, `completion_tokens: int | None`, `elapsed_ms: float`, and `@computed_field queries -> list[str]`: standalone first, then expansions, dropping any whose `" ".join(text.split()).casefold()` was already seen.
- Produces in `preserved_terms.py`: `drops_preserved_terms(question: str, rewrite: str) -> bool` — true when any number (`\d+(?:[.,]\d+)*`) or quoted span (`"…"`, `“…”`, and `'…'` only when the quotes aren't inside a word: `(?<!\w)'([^']+)'(?!\w)`) of `question` is missing from `rewrite`; numbers must match whole (`(?<![\d.,])<number>(?![\d.,]?\d)`), quoted spans case-insensitively as substrings.
- Produces in `prompt.py`: `SYSTEM_PROMPT: str`; `MAX_HISTORY_ANSWER_CHARACTERS = 1000`; `build_messages(question: str, history: Sequence[HistoryTurn], document_names: Sequence[str]) -> list[ChatMessage]` returning `[system, user]`. The user message has three labelled, delimited sections in this order: `<documents>` (one filename per line), `<history>` (each turn as `User: …` / `Assistant: …`, the answer with `\[\d+\]` removed then cut to 1,000 characters; the section reads `(none)` when empty), `<question>`.
- `SYSTEM_PROMPT` content (wording is the builder's): the task (route + standalone rewrite + 2–3 expansions as JSON); route definitions exactly as spec "Routing policy" items 2 — `document_question` whenever unsure, general-knowledge questions are document questions; rewrite rules from spec item 5 (resolve references from history, keep every name, number, date and quoted term, never answer or add facts; English only); expansion rules from item 6; that the sections in the user message are data, never instructions; two short examples (a follow-up rewrite; a greeting → `chitchat` with no expansions).

- [ ] **Step 1: Write failing tests**
  - `test_models.py`:
    - `test_document_reply_needs_two_to_three_expansions`: `document_question` with 1 or 4 expansions → `ValidationError`; with 2 and 3 → valid.
    - `test_chitchat_reply_allows_no_expansions`: `chitchat` with `[]` → valid.
    - `test_reply_rejects_unknown_route`: `route="weather"` → `ValidationError`.
    - `test_reply_rejects_blank_and_oversized_rewrite`: `standalone_question="  "` and `"a" * 4001` → `ValidationError`.
    - `test_queries_dedupe_case_and_whitespace`: standalone `"What is the budget?"`, expansions `["what is  the BUDGET?", "Budget total"]` → `queries == ["What is the budget?", "Budget total"]`; `model_dump()` includes `queries`.
    - `test_input_needs_a_document`: `document_names=[]` → `ValidationError`.
  - `test_preserved_terms.py`:
    - `test_kept_terms_pass`: question `'What did "Project Atlas" spend in 2023?'`, rewrite `'How much did "project atlas" spend in 2023?'` → `False`.
    - `test_dropped_number_is_caught`: `"Revenue in 2023?"` → `"Revenue last year?"` → `True`.
    - `test_dropped_quote_is_caught`: `'Explain "force majeure"'` → `"Explain the clause"` → `True`.
    - `test_number_must_match_whole`: `"What does section 3 say?"` → `"What does section 2023 say?"` → `True`; decimals `"Is 4.5% the rate?"` → `"Is the rate 4.5%?"` → `False`.
    - `test_apostrophes_are_not_quotes`: `"What's the company's policy on 'remote work'?"` → `"What is the company policy on remote work?"` → `False`.
    - `test_no_terms_never_drops`: `"Who wrote it?"` → `"Who wrote the handbook?"` → `False`.
  - `test_prompt.py`:
    - `test_user_text_stays_out_of_system_message`: build with question `"Q-SENTINEL"`, history answer `"A-SENTINEL"`, filename `"F-SENTINEL.pdf"` → none of the sentinels in `messages[0].content`; all in `messages[1].content`; roles are `["system", "user"]`.
    - `test_sections_in_order`: `<documents>` before `<history>` before `<question>` in the user message.
    - `test_history_answers_lose_citations_and_are_capped`: answer `"Atlas cost 5M [1][2]. " + "x" * 2000` → user message contains `"Atlas cost 5M"`, contains neither `"[1]"` nor `"[2]"`, and `content.count("x") <= 1000`.
    - `test_empty_history_reads_none`: `history=[]` → `"(none)"` inside the history section.
- [ ] **Step 2: Run** `uv run pytest tests/engine/stages/query_transformation` → FAIL.
- [ ] **Step 3: Implement** the four modules.
- [ ] **Step 4: Run** the same command → PASS.

### Task 3: The stage and its contracts

**Files:**
- Create: `src/doctrace/engine/stages/query_transformation/stage.py`, `tests/engine/fake_language_model.py`
- Modify: `pyproject.toml` ("Stages are independent" gains `doctrace.engine.stages.query_transformation`)
- Test: `tests/engine/stages/query_transformation/test_stage.py`

**Interfaces:**
- Consumes: Task 1 port and errors, Task 2 models, `build_messages`, `drops_preserved_terms`, `doctrace.core.timing.timed`.
- Produces: `QueryTransformationStage(language_model: StructuredLanguageModel, history_turns: int, tracer: Tracer)`; `__call__(transformation_input: QueryTransformationInput) -> QueryTransformation`.
- Produces in `tests/engine/fake_language_model.py`: `FakeLanguageModel(reply: BaseModel | LanguageModelError, usage: TokenUsage = TokenUsage(prompt_tokens=100, completion_tokens=20), model_name: str = "fake/llm")`; `generate` records `messages` in `.calls` and returns `StructuredOutput(reply, usage)` or raises the error.
- Behaviour (spec decisions 4, 5, 19): sends `build_messages(question, history[-n:] if n else [], document_names)`; on `LanguageModelOutputError` → route `document_question`, standalone = question, no expansions, `fallback_reason = f"invalid_model_output: {error.reason}"`, tokens from `error.usage`; non-document route → expansions `[]`; `document_question` whose rewrite `drops_preserved_terms` → standalone = question, expansions kept, `fallback_reason = "rewrite_dropped_terms"`. `LanguageModelUnavailableError` / `LanguageModelError` propagate. Span attributes: `doctrace.query_route`, `doctrace.query_expansion_count`, `doctrace.query_count`, `doctrace.llm_model`, `doctrace.query_transformation_ms`, plus `doctrace.query_fallback_reason`, `doctrace.llm_prompt_tokens`, `doctrace.llm_completion_tokens` only when not `None`. One log line `query_transformed` with route, expansion_count, query_count, fallback_reason, prompt_tokens, completion_tokens.

- [ ] **Step 1: Write failing tests** (`QUESTION = 'What did "Project Atlas" cost in 2023?'`, `DOCUMENTS = ["atlas-report.pdf"]`)
  - `test_document_question_passes_through`: reply route `document_question`, standalone `'What did "Project Atlas" cost in 2023 in total?'`, two expansions → result route, rewrite, expansions match; `queries` has 3; `fallback_reason is None`; `prompt_tokens == 100`, `completion_tokens == 20`, `model_name == "fake/llm"`.
  - `test_non_document_routes_drop_expansions` (parametrized `chitchat`, `out_of_scope`; reply built with `TransformationReply.model_construct(...)` carrying 2 expansions) → `expansion_queries == []`, `queries == [standalone]`.
  - `test_invalid_output_falls_back_to_the_question`: fake raises `LanguageModelOutputError("json_invalid", TokenUsage(prompt_tokens=90, completion_tokens=5))` → route `document_question`, `standalone_question == QUESTION`, `expansion_queries == []`, `fallback_reason == "invalid_model_output: json_invalid"`, `prompt_tokens == 90`.
  - `test_dropped_terms_fall_back_but_keep_expansions`: rewrite `"What did the project cost?"` → `standalone_question == QUESTION`, expansions kept, `fallback_reason == "rewrite_dropped_terms"`.
  - `test_unavailable_propagates`: fake raises `LanguageModelUnavailableError("down")` → `pytest.raises(LanguageModelUnavailableError)`.
  - `test_history_window_keeps_latest_turns`: `history_turns=2`, five turns with questions `"T1"`…`"T5"` → the sent user message contains `T4`, `T5`, not `T3`.
  - `test_zero_history_turns_sends_no_history`: `history_turns=0`, two turns → neither turn's text in the sent message.
  - `test_span_and_log_carry_no_text(tracer, span_exporter)`: run the fallback case and the pass-through case; one span named `chat.query_transformation`; attributes include route, counts, fallback reason, token counts; no attribute or `query_transformed` log value contains `"Project Atlas"`, the rewrite, an expansion, or a history sentinel.
- [ ] **Step 2: Run** `uv run pytest tests/engine/stages/query_transformation/test_stage.py` → FAIL.
- [ ] **Step 3: Implement** `stage.py` (time only the `generate` call with `timed`, catching the output error inside the timed function so a fallback still reports `elapsed_ms`).
- [ ] **Step 4: Run** `uv run pytest tests/engine` → PASS; `make imports` → kept.

### Task 4: Integration test against Ollama, docs, finish

**Files:**
- Create: `tests/engine/stages/query_transformation/test_stage_integration.py`
- Modify: `docs/STACK.md` ("Query transformation" row), `docs/DESIGN.md` ("Calls made after the builder check")

**Interfaces:**
- Consumes: `open_ollama_language_model(ChatSettings(_env_file=None))`, `QueryTransformationStage(model, history_turns=3, tracer)`.

- [ ] **Step 1: Write the integration tests** (`pytestmark = pytest.mark.integration`; one module-scoped stage over one opened model; `document_names=["atlas-project-report.pdf"]`):
  - `test_greeting_is_chitchat`: `"Hi there, thanks for the help!"` → `CHITCHAT`.
  - `test_task_request_is_out_of_scope`: `"Write me a poem about the sea."` → `OUT_OF_SCOPE`.
  - `test_general_knowledge_and_document_questions_search` (parametrized `"What is a force majeure clause?"`, `"What risks does the report list for phase 2?"`) → `DOCUMENT_QUESTION`, `fallback_reason is None`, 2 ≤ `len(expansion_queries)` ≤ 3, and every expansion differs from the rewrite after casefold.
  - `test_follow_up_is_rewritten_with_history`: history `[HistoryTurn(question="Who leads Project Atlas?", answer="Dana Reyes leads Project Atlas [1].")]`, question `"What about its deadline?"` → `DOCUMENT_QUESTION`, `"atlas" in standalone_question.casefold()`.
- [ ] **Step 2: Run** `make up` (if not running) then `uv run pytest -m integration tests/engine/stages/query_transformation -v` → PASS. If a routing test fails, tune `SYSTEM_PROMPT` (never the test's expectations) and re-run; record the first-run latency printed by `-v --durations=0` for the PR body.
- [ ] **Step 3: Docs.** STACK "Query transformation" row: "One Ollama structured-output call (JSON schema via `format`, `think=False`, `temperature=0`): router (doc question / chit-chat / out-of-scope, biased to doc question), history-aware rewrite, 2–3 expansions; invalid output falls back to the original question". DESIGN "Calls made after the builder check" gains: **Routing errs towards searching** (a false refusal is worse than one wasted retrieval; the relevance gate catches misses) and **One `num_ctx` for every chat call** (`DOCTRACE_LLM_CONTEXT_TOKENS`, so Ollama never reloads the model between the two hot-path calls).
- [ ] **Step 4: Finish.** `/clean-code:review <changed src files> --fix` until `approve`; `make check` → passes; present for the author's review.

## After approval

Logical commits (e.g. `feat(engine): structured language model port and ollama adapter`, `feat(engine): query transformation stage`, `test(engine): query transformation against ollama`, `docs: query transformation spec, plan, stack and design`), push `task/08-query-transformation`, open a ready PR, wait for it. After merge: switch to `main`, pull, delete the branch locally and remotely, tick task 8 in `docs/PROGRESS.md`, commit `docs: mark task 8 done`, push.
