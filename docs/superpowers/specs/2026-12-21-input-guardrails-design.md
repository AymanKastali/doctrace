# Task 7 — Input guardrails: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [ingestion API](2026-12-21-ingestion-api-design.md)

## Intent

Check every chat question before it reaches retrieval or the LLM (DESIGN "Chat",
step 1): a prompt-injection classifier decides whether to block it, and Presidio
reports the PII it contains. Pipeline visibility is the top priority, so both checks
are stages whose typed output (score, threshold, verdict, detected entities) the
inspector shows. Task 13's chat API runs them on each message; this task builds the
stages, the model download and the docs.

## Goals

1. An **injection-check stage** (`doctrace.engine.stages.injection_check`): question
   in, verdict out (`blocked`, highest injection score, threshold, model, window
   count). One span, `chat.injection_check`.
2. A **PII-detection stage** (`doctrace.engine.stages.pii_detection`): question in,
   detected entities out (type, start, end, score). Nothing is redacted: the question
   continues exactly as typed (DESIGN "PII policy"). One span, `chat.pii_detection`.
3. **Zero-setup, offline models:** `make models` (and compose's `models-init`)
   downloads the classifier once with no account or token. Containers never reach
   the network.
4. **Swappable classifier:** repo, revision, label and threshold come from settings,
   so Prompt Guard 2 is a configuration change, not a code change.
5. `docs/STACK.md` and `docs/DESIGN.md` reflect the new default and why.

## Non-goals (this task)

- Calling the stages from an endpoint, the refusal message shown to the user, and
  persisting the verdict: task 13.
- Redacting telemetry (Langfuse traces, logs): task 16 uses the PII stage's output.
- Scanning retrieved chunks for **indirect** injection (instructions hidden inside
  an uploaded PDF). Recorded as a follow-up in "Open follow-ups"; not in this task.
- Output guardrails: task 12.

## Anti-goals

- A question's text, or any detected PII value, in a span attribute or a log line.
- A long question escaping the classifier because it was truncated to the model's
  first 512 tokens.
- Any model download at request time, or a setup step that needs an account.
- Redacting or rewriting the question ("What did John Smith decide?" must work).

## Decisions (user's)

- **Default injection model: `protectai/deberta-v3-base-prompt-injection-v2`**
  (public, Apache-2.0, no account needed). Llama Prompt Guard 2 is gated behind
  Meta's licence form, which every person cloning the project would also have to
  complete; it stays available as a configuration switch. STACK.md "Guardrails,
  input", DESIGN.md step 1 and the DESIGN call "Injection model is configurable" are
  updated in this task.
- **Follow best practice throughout** (pinning, safe weight formats, offline, no
  sensitive data in telemetry).

## Decisions (my calls, following best practice)

1. **Only the question is scanned** in this task (see "Open follow-ups").
2. **Pinned, safe weights.** The classifier is pinned to commit
   `90c9989b1a342275dd0d1a95aad283c04e075671` and downloaded with an allow-list:
   `config.json`, `model.safetensors` and the tokenizer files. `training_args.bin`
   (a pickle) and the `onnx/` folder are never downloaded. Loading uses
   `use_safetensors=True`, `local_files_only=True` and never `trust_remote_code`.
3. **Default threshold 0.92**, the default LLM Guard (Protect AI's own scanner) uses
   for this model. The model card reports 91.6 % precision on unseen data, so the
   bar sits high to keep false refusals rare. Configurable; the verdict records it.
4. **Sliding windows, never truncation.** The question is tokenized once and split
   into windows of the model's maximum length (512, minus special tokens) with an
   overlap of 64 tokens; every window is scored in one batch and the highest score
   wins. Padding a question with filler cannot push an injection past the cut-off.
   A typical question is one window.
5. **Score = softmax probability of the configured injection label**
   (`INJECTION` for the default model), read from the model's `id2label`; startup
   fails with a clear error if the label isn't in the model's config (catches a
   swapped model with a forgotten label setting).
6. **Presidio with spaCy `en_core_web_sm` 3.8.0, installed as a pinned package
   dependency** (the wheel from spaCy's GitHub release, its hash in `uv.lock`), so
   Presidio finds it installed and never downloads it. `sm`, not Presidio's default
   `lg`: only pattern-based entities are requested, so `lg`'s ~400 MB of word
   vectors would buy nothing.
7. **Entities detected:** `EMAIL_ADDRESS`, `PHONE_NUMBER`, `CREDIT_CARD`,
   `IBAN_CODE`, `IP_ADDRESS` and the national ids Presidio's default English
   registry loads: `US_SSN`, `US_ITIN`, `US_PASSPORT`, `UK_NHS` (`US_DRIVER_LICENSE`
   is left out: its pattern matches almost any short alphanumeric word). `PERSON`
   is not requested (names are never redacted). The list is a constant in the
   adapter, matching DESIGN's PII policy; it is not configurable.
8. **PII score threshold is a setting** (`DOCTRACE_PII_SCORE_THRESHOLD`, default
   0.4): measured at planning, a bare phone number scores 0.4 (emails, IBANs and
   credit cards 1.0, IP addresses 0.6–0.95), so 0.4 reports every listed type.
9. **The two stages are independent.** Each takes the question, neither needs the
   other's output; task 13 decides the order (both run, so the inspector always has
   both).
10. **Questions are capped at 4,000 characters** (a constant on the shared
    `Question` type both stage inputs use; a longer one fails validation, which task
    13 turns into a 422, never a verdict). That bounds the classifier to a few
    windows (~90 ms each on CPU, measured), so "one batch" holds and nobody can
    send a megabyte of text through a CPU model.
11. **Presidio stays offline.** Its email recognizer calls `tldextract`, which
    fetches the Public Suffix List over HTTP on first use. The Presidio adapter sets
    `TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS` to empty (tldextract's documented switch;
    `setdefault`, so an explicit value wins) before Presidio is imported, so the
    bundled snapshot is used. A test blocks sockets and still detects an email.
12. **Window size comes from the model's `max_position_embeddings`** (512), minus
    the special tokens the tokenizer adds; the tokenizer's own `model_max_length`
    is a placeholder in this repo. The tokenizer loads from `tokenizer.json` alone
    (checked: no `sentencepiece` needed).
13. **Gated models work in compose too.** `models-init` receives `HF_TOKEN` passed
    through from the shell (`HF_TOKEN=hf_… make up`), empty by default and never
    read from `.env`; the API never gets it. Without access, the download fails with
    Hugging Face's gated-repo error and `models-init` exits non-zero, so the stack
    doesn't start.
14. **Models load once.** Adapters load the classifier and the spaCy pipeline in
    their constructors (at API startup in task 13), never per question. The
    classifier runs on CPU under `torch.inference_mode()` (STACK "VRAM budget").

## Module layout

```
src/doctrace/engine/
  ports/injection_classifier.py   InjectionClassifier Protocol: score_windows(text) -> list[float]
                                  (+ model name, for the verdict)
  ports/pii_detector.py           PiiDetector Protocol: detect(text) -> list[PiiEntity]
  stages/injection_check/         models.py (InjectionCheckInput, InjectionVerdict) + stage.py
  stages/pii_detection/           models.py (PiiDetectionInput, PiiDetectionResult) + stage.py
  adapters/huggingface/           HuggingFaceInjectionClassifier (tokenize, windows, score)
                                  + the classifier download
  adapters/presidio/              PresidioPiiDetector (AnalyzerEngine on en_core_web_sm)
```

- `InjectionCheckInput` / `PiiDetectionInput`: `question: str` (non-empty).
- `InjectionVerdict`: `blocked`, `score` (highest window), `threshold`, `model`,
  `window_count`, `elapsed_ms`.
- `PiiDetectionResult`: `entities: list[PiiEntity]` (`entity_type`, `start`, `end`,
  `score`), `elapsed_ms`. The inspector reads the matched text from the question it
  already holds; the result never copies it.
- Spans carry the same numbers and the entity types/counts, never text. One
  structlog line per stage with the same fields.

**Download entry point.** `make models` and `models-init` keep one command that
downloads everything (Docling models, tokenizer, classifier). Its home moves out of
the Docling adapter into a neutral module that calls each adapter's download (my
call; the builder names it). Makefile, compose and their help text follow.

**Architecture contracts:** `transformers` and `huggingface_hub` become importable by
`adapters.huggingface` as well as `adapters.docling`; `presidio_analyzer` and `spacy`
are protected, importable only by `adapters.presidio`. Both new stages join the
"Stages are independent" contract.

## Settings

New fields on `EngineSettings` (the download reads it), in `.env.example` and `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `DOCTRACE_INJECTION_MODEL_REPO` | `protectai/deberta-v3-base-prompt-injection-v2` | Hugging Face repo of the injection classifier |
| `DOCTRACE_INJECTION_MODEL_REVISION` | `90c9989b1a342275dd0d1a95aad283c04e075671` | Pinned commit of that repo |
| `DOCTRACE_INJECTION_LABEL` | `INJECTION` | The classifier's label for an injection |
| `DOCTRACE_INJECTION_THRESHOLD` | `0.92` | Score at or above which a question is blocked (0–1) |
| `DOCTRACE_PII_SCORE_THRESHOLD` | set at planning | Minimum Presidio confidence for an entity to be reported (0–1) |

The `.env.example` comments say how to switch to Prompt Guard 2 (gated: accept
Meta's licence, run `make models` once with `HF_TOKEN` in the shell, never in
`.env`). The classifier lives under `DOCTRACE_MODELS_DIR`.

## Dependencies

Added to the `engine` extra, exact pins confirmed at planning (both have Python
3.14 wheels today): `presidio-analyzer` (2.2.366), `spacy` (3.8.x, matching the
model), `en_core_web_sm` 3.8.0 from its release URL. `transformers` and `torch`
(CPU) are already there. Planning checks whether the DeBERTa-v3 tokenizer loads
from `tokenizer.json` alone or needs `sentencepiece`.

## Known limits (documented in STACK.md)

The default model is English-only and, per its card, targets prompt injection, not
jailbreaks. It is one layer: numbered, delimited sources and "answer only from
sources" (task 11) and the citation and grounding checks (task 12) are the others.
Prompt Guard 2 covers multilingual input and jailbreaks for anyone with access.

## Failure handling

- Missing model files at startup → a clear error naming `make models`, like the
  Docling adapter's `require_downloaded`.
- Configured label not in the model's labels → a clear startup error naming both.
- A classifier or Presidio error during a check propagates unchanged; task 13
  decides how a failed guardrail answers (my recommendation for then: fail closed,
  refusing the question).
- A question over 4,000 characters or empty fails the stage input's validation.

## Testing

- **Unit (fakes):** blocked at and above the threshold, allowed below; the highest
  window decides; verdict fields; PII entities pass through with offsets; empty
  question rejected; span attributes and log lines carry no question text or PII.
  Window splitting is unit-tested on the adapter with a tiny fake tokenizer.
- **Model tests (`@pytest.mark.models`, real classifier and spaCy):** a known
  injection is blocked; ordinary document questions pass, including ones that
  mention "ignore" or "instructions" innocently; an injection placed after 600
  tokens of filler is still blocked; Presidio reports an email, a phone number and
  an IBAN, and not a person's name.
- **Download:** downloads only the allow-listed files at the pinned revision.

## Open follow-ups (not this task)

- **Indirect injection:** scan retrieved chunks with the same classifier before they
  enter the prompt (task 10 or 12). The model card warns of false positives on
  instruction-like text, so this needs its own threshold and evaluation.

## Left to the builder

Window overlap tuning, the fakes, log wording and the classifier's CPU thread count.
