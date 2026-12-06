# CLAUDE.md

LLMFacade is a Python library providing a unified interface to multiple LLM providers (Anthropic, OpenAI, Google Gemini, llama.cpp via `llama-server`) plus local image generation (`localimage`). Zero required runtime dependencies - provider SDKs are lazy-loaded only when used. Python 3.10+.

## Board and branches

- Trello board **LLMFacade** (https://trello.com/b/WIanVfPx), id `69f86428`, remote `trello` backend. Lists: To Do / Doing / Done. Atomic pickup: `trello --board 69f86428 grab --from "To Do" --to "Doing"`.
- Default branch: `main`.
- `plans/*.md` files are the long-form source of truth for open work; each has a Trello card whose description points back to it. A card with no `plans/` file behind it is either already done or hasn't been spec'd yet.

## Worktrees and environment

- Worktrees live in `.trees/<branch>` (branch-named folders, gitignored).
- There is no venv: the machine's global Python has an editable install (`pip install -e`) of the root checkout. Don't run `pip install -e` inside a worktree: it repoints the global install at a folder that gets deleted. `pytest` in a worktree tests the worktree's code (`pythonpath = ["src"]` in `pyproject.toml`), but a bare `python -c "import llmfacade"` imports the root checkout's code unless you prefix `PYTHONPATH=src`.
- `.env` at the repo root holds the provider API keys (names in `.env.example`); only `tests/integration/` and `testapp/` read it. A fresh worktree lacks it; copy it from the root checkout only for a live run the user asked for.
- `.llmfacade/` is the llamacpp managed-mode runtime dir (`swap.yaml`, `swap.pid`, logs). The provider creates it under the current directory, so there is nothing to recreate.

## Commands

```bash
# Install for development (all providers + tooling); add ",tokenizers" for exact OpenAI/Gemini token counts
pip install -e ".[dev,all]"

# Install with specific provider(s)
pip install -e ".[anthropic,openai]"

# Lint
ruff check src/ tests/
ruff format src/ tests/

# Test
pytest
pytest tests/test_conversation.py::test_send_appends_user_and_assistant   # single test
```

## Verification gate

Matches CI (`.github/workflows/ci.yml`, Python 3.10 to 3.13): `ruff check src/ tests/` and `ruff format --check src/ tests/` clean; smoke `PYTHONPATH=src python -c "import llmfacade"`; `pytest` passes (default markers, no integration; about two minutes).

## Cost gates

- Integration tests cost money. `tests/integration/` hits real provider APIs (Anthropic, OpenAI, Google) and burns credits on every run. They are gated behind `-m integration` and skipped by default; keep it that way. Never invoke `pytest -m integration`, `pytest -m "integration or not integration"`, `pytest tests/integration/`, or any variant that includes them, unless the user has explicitly asked for that specific run in the current turn. Past authorization in earlier turns does not carry over. The llamacpp integration tests are local and free, but still require explicit permission so the rule stays simple: never auto-run anything under `tests/integration/`.
- `testapp/` holds manual smoke scripts against real backends (`dnd_gift.py` calls Anthropic, `probe_swap_introspection.py` drives a local llama-swap). Same rule: run them only when the user asks.

## Rules

- There are no release tags: downstream projects install this library from `main` (`how-to-link.txt` pins `@main`, or a commit SHA for a fixed version), and MTGAI imports the root checkout directly through an editable install, so every merge to `main` is a release that reaches them at once. Treat a change to the public API accordingly.
- Keep `dependencies = []` in `pyproject.toml`. Provider SDKs are optional extras imported inside the provider code, never at module top level, so `import llmfacade` works with no extras installed.
- Configuration is constructor-only: identity and generation knobs are supplied at construction and immutable afterwards (per-call overrides go through `send` / `stream` kwargs). There is no `Start()` step; don't add setters. See `docs/ARCHITECTURE.md`.
- Query capabilities with `is_available(...)` / `get_capabilities()`; never catch `UnsupportedFeature` to branch.
- All wire-format models use `@dataclass(frozen=True, slots=True)`.
- Full type annotations throughout.

## Docs

- `README.md` and `EXAMPLES.md`: public API usage for library callers.
- `docs/ARCHITECTURE.md`: the LLM > Provider > Model > Conversation hierarchy, key files, settings cascade, conversation lifecycle, capability gating (vision, tool-result images, thinking modes), streaming, token counting. Read before changing a core module.
- `docs/providers.md`: Anthropic, OpenAI, Google and localimage quirks, and the steps for adding a new provider.
- `docs/llamacpp.md`: the llama.cpp provider: external vs managed mode, launch knobs, autofit, thinking control, DRY sampler, reasoning capture, introspection routing, slot save/restore, instant abort.
- `docs/image-generation.md`: the `generate_image` surface, reference images, the image audit ledger.
- `docs/logging.md`: the conversation JSONL/HTML logs, reasoning summary, `cache_summary`.
- `docs/response-cache.md`: the deterministic-replay response cache.
- `docs/repetition-detection.md`: the repetition-loop detector and its auto-retry.
- `docs/future-work.md`: deferred designs and deliberate omissions; read before adding something that looks missing.
- `docs/learnings/`: durable, persistent knowledge: external quirks, upstream bugs, non-obvious gotchas that cost real debugging time (index in `docs/learnings/README.md`). Add an entry (and link it from the README) whenever a debugging or research session ends in an insight worth not rediscovering. These are never deleted.
