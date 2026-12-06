# llama.cpp provider (`llamacpp`)

Talks to a `llama-server` (or `llama-swap`) over its OpenAI-compat HTTP endpoint. No auth. Two modes, decided by the presence of `base_url` at provider construction: external (`base_url=...`) and managed (no `base_url`).

- [External vs managed mode](#external-vs-managed-mode)
- [Launch knobs (managed mode)](#launch-knobs-managed-mode)
- [Autofit](#autofit-fit--fit_target--fit_ctx)
- [Thinking control](#thinking-control)
- [Chat transport and samplers](#chat-transport-and-samplers-both-modes)
- [DRY sampler](#dry-sampler-dry-both-modes)
- [Reasoning capture](#reasoning-capture-both-modes)
- [Introspection and routing](#introspection-and-routing)
- [Conversation slot save/restore](#conversation-slot-saverestore-external-mode-only)
- [Instant abort](#instant-abort-interrupt-managed-mode-only)

## External vs managed mode

### External mode

`base_url` points at the OpenAI-compat root, e.g. `http://localhost:8080/v1`; the introspection side channel strips a trailing `/v1` to derive the bare server URL. Server-launch knobs (KV cache quantization via `--cache-type-k/v`, slot persistence via `--slot-save-path`, context size via `--ctx-size`, GPU offload) are CLI flags on `llama-server`, not facade settings — to vary them, run multiple servers (or put llama-swap in front). Passing any `LAUNCH_KNOBS` value (or `name=`) here raises `UnsupportedFeature`.

### Managed mode

The provider owns a `llama-swap` subprocess (lazily spawned on first `send`) and the YAML it consumes. `new_model(gguf=..., name=...)` registers a launch entry; per-model launch knobs cascade `provider < model`. Provider-level constructor accepts `llmfacade_dir=` (default `./.llmfacade/`) and any launch knob as a provider-level default (e.g. `ttl=`). Model id is `<gguf-stem>-<hash8>` (canonical-JSON of the launch config) or the explicit `name=`.

Adds llama-swap-native methods (sync + async): `running()`, `unload(model_id)`, `unload_all()`, plus `shutdown()` for explicit teardown and `interrupt()` for instant cross-thread abort (see [Instant abort](#instant-abort-interrupt-managed-mode-only)).

Shutdown defense in depth: OS kill-on-parent-death (Win32 Job Object / Linux `prctl(PR_SET_PDEATHSIG)`), `atexit`+signal handlers, and a PID-file sweep on the next start.

The `<llmfacade_dir>` layout is `swap.yaml` (regenerated when entries change), `swap.pid` (PID + port + session UUID + `owner=<Python PID>`; the startup sweep only reaps a swap whose owner process is dead — a live sibling session's swap is skipped with a warning, never killed), `logs/llamacpp-swap.log`.

## Launch knobs (managed mode)

`LAUNCH_KNOBS` (defined in `settings.py` alongside `RUNTIME_KNOBS`): `gguf`, `context_size`, `cache_type_k`, `cache_type_v`, `n_gpu_layers`, `n_cpu_moe`, `parallel`, `slot_save_path`, `ttl`, `extra_args`, `fit`, `fit_target`, `fit_ctx`, `flash_attn`, `mmproj_path`, `jinja`, `no_mmap`, `mlock`.

Provider-level defaults come from `_launch.default_provider_launch_defaults`. Two properties decide how a knob interacts with the rest of the provider. Hashed knobs are part of the `<gguf-stem>-<hash8>` model id derivation (`_launch.canonical_launch_json`), so toggling one yields a different `model_id`; the excluded ones (`_launch._HASH_EXCLUDED_KEYS`) can be flipped without shifting `model_id` or breaking slot-cache continuity. Knobs forwarded to `llama-fit-params` shape the VRAM estimate (see [Autofit](#autofit-fit--fit_target--fit_ctx)).

| Knob | Default | In model id hash | Forwarded to `llama-fit-params` |
|---|---|---|---|
| `gguf` | none (set per model or provider) | yes | yes |
| `context_size`, `cache_type_k`, `cache_type_v`, `n_gpu_layers`, `n_cpu_moe` | `None` (flag omitted) | yes | yes |
| `parallel` | `1` | yes | yes |
| `slot_save_path` | `<llmfacade_dir>/slots` | yes | no |
| `ttl` | `0` | yes | no |
| `extra_args` | `()` | yes | no (llama-server flags that fit-params would reject) |
| `flash_attn`, `mmproj_path` | `None` | yes | yes |
| `jinja` | `True` | yes | no |
| `fit` | `True` | no | probe runs only when `True` |
| `fit_target`, `fit_ctx` | `None` | no | yes |
| `no_mmap`, `mlock` | `False` | no | no |

### MoE-aware partial offload (`n_cpu_moe`)

Thin passthrough for llama-server's `--n-cpu-moe N` flag. Keeps the **expert weights** of the first N layers on CPU even when those layers' non-expert weights (router + attention + LayerNorms) are on GPU; combine with `n_gpu_layers=-1` to leave the per-token hot path on GPU while burying most expert weights in system RAM. Motivating case: a 22 GB sparse-MoE model (Qwen 3.6 35B-A3B, Gemma 4 26B-A4B) on a 12 GB card — plain `n_gpu_layers=25` puts ~70% of every token's compute on CPU regardless of which experts the router picks; `n_gpu_layers=-1` + `n_cpu_moe=N` keeps only the chosen experts moving across PCIe per token. Picking `N` is manual (depends on per-expert weight size, VRAM budget, active experts per token); facade-level auto-placement is future work. Forwarded to `llama-fit-params` so VRAM estimates account for the chosen split. IS in the `<gguf-stem>-<hash8>` derivation (toggling it yields a different model_id, like `cache_type_k`).

### Vision (`mmproj_path`)

Thin passthrough for llama-server's `--mmproj <path>` flag, which loads the multimodal projector alongside the main model. Required to make a vision-capable GGUF (LLaVA, MiniCPM-V, Qwen2-VL, Gemma 3, Qwen 3.6 VL, etc.) actually serve images — without `--mmproj` llama-server falls back to text-only even when the GGUF metadata advertises a multimodal architecture.

The wire-format side is already in place: `ImageBlock` content on a user message is emitted as the OpenAI-shaped `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,..."}}` block llama-server consumes (assistant-role images are dropped with a warning on the way out, matching the OpenAI provider — both route through the shared `_openai_chat.message_to_api`).

The `mmproj_path` file's existence is checked at `new_model()` time the same way `gguf` is. Forwarded to `llama-fit-params` so VRAM estimates account for the projector. IS in the `<gguf-stem>-<hash8>` derivation (toggling it yields a different model_id, like `cache_type_k`) — `mmproj_path` materially changes what the model can do (text-only vs vision).

The provider declares the generic `"vision"` capability flag (see **Vision** in [ARCHITECTURE.md](ARCHITECTURE.md)); a GGUF you register without an `mmproj_path` is still nominally `is_available("vision")` at the facade level, so narrow it with `capability_override=provider.SUPPORTS - {"vision"}` if you want the facade to reject image inputs before they reach a text-only server.

### Flash attention (`flash_attn`)

Thin passthrough for llama-server's `-fa, --flash-attn [on|off|auto]` flag. `None` (the default) omits the flag entirely so llama-server's `auto` heuristic decides; `"on"` / `"off"` / `"auto"` are validated up front and forwarded verbatim. Quantized V cache (`cache_type_v` of any quant type) hard-couples flash on inside llama-server — passing `flash_attn="off"` against a quantized V cache will cause the server to refuse to start. The motivating case is f16 KV on Gemma 4, where `auto` silently disables flash and costs ~2× wall time; explicit `"on"` reclaims it. Forwarded to `llama-fit-params` so VRAM estimates account for the chosen mode. IS in the `<gguf-stem>-<hash8>` derivation (toggling it yields a different model_id, like `cache_type_k`).

### Memory residency (`no_mmap` / `mlock`)

Two boolean launch flags (default `False`, like `jinja`) that tune *where the model's bytes live* without changing what it emits — the motivating case is a low-VRAM sparse MoE with expert weights spilled to system RAM (see [`learnings/llamacpp-low-vram-moe-flags.md`](learnings/llamacpp-low-vram-moe-flags.md)).

- `no_mmap=True` → `--no-mmap`: reads the whole model into RAM up front instead of mmap'ing it, so the default demand-paging of experts from disk mid-token disappears (measured +35% t/s in the source benchmark). It's **opt-in only** because it forces a full preload — the model must fit in RAM, or it backfires / fails to load on a tight-RAM box.
- `mlock=True` → `--mlock`: pins the (already-RAM-resident) pages so the kernel can't page them back to disk under memory pressure/idle — not a speed flag, it's the fix for the long-running-server "day-3 slowdown" (directly relevant since managed mode is a long-lived supervised backend). Under Docker `--mlock` silently no-ops unless the container raises the `memlock` ulimit **and** is granted the `IPC_LOCK` capability (no error is raised — it just leaks back to default paging).

**`no_mmap` + `mlock` together can CUDA-OOM at load on a heavy-spill model:** pinning the preloaded host pages of a model whose experts mostly live in system RAM (the low-VRAM MoE case) can exhaust CUDA's pinned-memory pool and fail the load with "CUDA error: out of memory" even when plain RAM is ample — `new_model()` emits a `warnings.warn` when both are set on the merged config; the fix is to drop `mlock` and keep `no_mmap`. The combo is fine when most of the model is GPU-resident (little spill to pin) — see the cross-rig results in [`learnings/llamacpp-low-vram-moe-flags.md`](learnings/llamacpp-low-vram-moe-flags.md).

Both are **excluded** from the `<gguf-stem>-<hash8>` derivation (memory residency ≠ generation behaviour, so toggling either mustn't shift `model_id` or break slot-cache continuity — same treatment as `fit`), and both are **NOT forwarded** to `llama-fit-params` (they don't affect the VRAM fit, and `--no-mmap` would force the probe to preload the whole model, blowing its sub-second/15s-capped budget).

## Autofit (`fit` / `fit_target` / `fit_ctx`)

Managed mode only. `fit` defaults to `True` and bakes `--fit on` into the rendered swap.yaml so newly registered models are OOM-safe by default — llama-server adjusts unset launch args to fit available VRAM at spawn time.

**`fit=True` owns GPU placement**: an explicit `n_gpu_layers >= 0` in the merged config is **dropped with a warning** (before model-id derivation, so the id matches a config that never set it), because since llama.cpp b10057 forwarding it makes `--fit` abort instead of adjust — the OOM-safety silently vanishes and an oversized model crashes at first completion (health check still passes). Callers wanting manual layer placement set `fit=False`, which forwards `n_gpu_layers` verbatim. `-1` ("runtime decides") passes through under either setting — it doesn't trip the abort and is part of the `n_cpu_moe` MoE-spill recipe. The caller-facing contract: "max GPU, spill to RAM" is the default and needs zero knobs. See [`learnings/llamacpp-fit-vs-explicit-ngl.md`](learnings/llamacpp-fit-vs-explicit-ngl.md).

`fit_target` is a tuple of per-device free-margin MiB targets (rendered as a comma-joined `--fit-target`); `fit_ctx` is the minimum context-size floor that `--fit` won't shrink past. The fit knobs are **excluded** from the `<gguf-stem>-<hash8>` derivation so flipping `--fit on/off` doesn't shift `model_id` and break slot-cache continuity.

### Fit estimate in the log

Each `new_model()` also runs `llama-fit-params` once (if the binary is on PATH and `fit=True`), parses the printed estimate, and stashes it on the provider keyed by `model_id`. The probe is synchronous — `new_model()` blocks for at most `_FIT_PARAMS_TIMEOUT_SECONDS` (15s; sub-second on a warm GPU) and `extra_args` are intentionally NOT forwarded (those are llama-server flags that fit-params would reject).

The conversation's JSONL settings header (and HTML log) then gains a top-level `fit_estimate` block of `{context_size, n_gpu_layers, parallel, est_vram_mib}` via the `Provider.log_metadata(model_id=...)` hook. The same hook also surfaces the registered entry's `gguf` path (plus `mmproj_path` when set) in the header — the `model` field alone is just the caller-chosen alias (e.g. `invoice-md`), so without it the log wouldn't record which model file actually ran. The block is labelled an *estimate*, not wire-truth — llama-server re-fits at spawn against current VRAM, which can drift between registration and first send. Subprocess failures (binary missing, non-zero exit, timeout, unparseable output) silently store `None` so logging never blocks `new_model()`.

## Thinking control

### `thinking` knob and `jinja`

The `thinking` runtime knob is in `SUPPORTS` and maps a `ThinkingMode` to llama.cpp's `chat_template_kwargs` via `extra_body` — `ADAPTIVE`/`ADAPTIVE_SUMMARIZED` → `{"enable_thinking": true}` (no "summarized" display mode exists locally, so both mean thinking-on), `DISABLED` → `{"enable_thinking": false}`. Mirrors Anthropic's `_thinking_to_api`: one uniform knob value, a provider-specific wire form. llamacpp declares `"thinking"` but **not** `"thinking_budget"`, so an int token budget fails fast through the value-level gate in `Conversation._build_request` (the same mechanism that rejects a budget on Opus 4.8) instead of being silently dropped.

The `enable_thinking` kwarg is only honored when the GGUF's embedded chat template gates reasoning that way (Gemma 4 / Qwen3) **and only under `--jinja`** — hence the managed-mode `jinja` launch knob (default `True`), which bakes `--jinja` into the rendered swap.yaml so llama-server renders the embedded template instead of its built-in format detection. `jinja` IS in the `<gguf-stem>-<hash8>` derivation (toggling it swaps the chat template, materially changing output, like `cache_type_k`); it is **not** forwarded to `llama-fit-params` (it doesn't affect VRAM and fit-params would reject the flag). `--jinja` is also a prerequisite for correct tool-calling on newer Gemma 4 / Qwen3 quants whose embedded template is the only correct one.

Do **not** force `tool_choice` with thinking on — llama.cpp misroutes the tool call into `reasoning_content` (ggml-org/llama.cpp#20809); use `tool_choice="auto"` plus a retry-if-no-toolcall guard. See [`learnings/llamacpp-reasoning-tool-calling.md`](learnings/llamacpp-reasoning-tool-calling.md).

### Thinking-style auto-detect (`thinking_style`, managed mode)

At `new_model()` the provider reads the GGUF's embedded `tokenizer.chat_template` (stdlib header parse, no weights — `providers/_gguf.py`) and classifies it into a `ThinkingStyle` (`TEMPLATE_KWARG` / `REASONING_BUDGET` / `THINK_TOKEN` / `DEFAULT` / `UNKNOWN`). An explicit `thinking_style=` (a `ThinkingStyle` or its validated string value) always wins; external mode has no local GGUF so the style is `UNKNOWN` unless set explicitly (then stored). The style is kept per `model_id` (like `_fit_estimates`) and surfaced in the conversation log header via `log_metadata`.

Its only behavioural effect: when `thinking` is set against a model whose style is a recognised non-kwarg style (anything but `TEMPLATE_KWARG`/`UNKNOWN`), `_build_kwargs` warns **once** per `(model_id, style)` that the knob likely has no effect — the kwarg is still emitted (harmless), never silently dropped. The `enable_thinking` translation itself is style-agnostic; detection only drives the warning and the log.

## Chat transport and samplers (both modes)

Uses the OpenAI Python SDK for chat transport (so `tool_choice` works the same as on OpenAI), routing the llama.cpp-specific samplers `top_k` / `min_p` / `repeat_penalty` through the SDK's `extra_body=` argument verbatim. Supports first-class `min_p`. The Chat Completions marshaling/parsing itself is shared with the OpenAI provider via `providers/_openai_chat.py`; only the llamacpp-specific parts (reasoning capture, `extra_body` routing, the legacy `max_tokens` wire param) live in this provider.

Does NOT advertise `context_size` or `keep_alive` as runtime knobs — both are server-launch concerns and live in `LAUNCH_KNOBS` (managed mode only).

## DRY sampler (`dry`, both modes)

llama.cpp's DRY ("Don't Repeat Yourself") sampler is an *n-gram-level* repetition penalty — the tool for paragraph/verbatim loops that token-level `repeat_penalty` can't break. Exposed as a single structured runtime knob `dry` whose value is a `DrySampler` frozen dataclass (`from llmfacade import DrySampler`): `multiplier` (required; the enabling param, `0.0` disables), `base=1.75`, `allowed_length=2`, `penalty_last_n=-1`, `sequence_breakers: tuple[str,...] | None = None`.

`LlamaCppServerProvider._dry_to_extra_body` unpacks it into the wire params `dry_multiplier` / `dry_base` / `dry_allowed_length` / `dry_penalty_last_n` / `dry_sequence_breakers` on `extra_body` (same channel as the samplers above), omitting any `None` field so the server keeps its own default (only `sequence_breakers` is omittable).

Only `llamacpp` declares `"dry"` in `SUPPORTS`; setting it on any other provider raises `UnsupportedFeature` (or is dropped-with-warning if it cascades down), exactly like `repeat_penalty`. The whole DRY config is a unit — a per-call `dry=` wholly replaces a higher-scope default (no per-field merge), which suits the "escalate to anti-loop sampling on a retry" use case. It lands in the response-cache fingerprint via the normal merged-settings path (`cache._normalize` and the log's `_logsafe` both unwrap the dataclass to a plain dict).

## Reasoning capture (both modes)

llama-server surfaces a reasoning model's extracted chain-of-thought as `reasoning_content` (DeepSeek convention; the default when `--reasoning-format` parsing is on) on the message (non-stream) and `delta.reasoning_content` (stream). `_parse_response` turns it into a leading `ThinkingBlock` (so reasoning shows in the log and round-trips in history); the stream path emits it as `thinking_delta`s and flushes one consolidated `ThinkingBlock` before the first text.

`reasoning_tokens` is read from `completion_tokens_details.reasoning_tokens` if the build reports it (most don't → `0`; the conversation log then counts the reasoning text locally via `/tokenize`). The module-level `_llama_reasoning` / `_llama_reasoning_tokens` helpers also tolerate the `reasoning` field some OpenAI-compat builds use.

Note the assistant-side `ThinkingBlock` is still dropped on the *outbound* wire (`_message_to_api`) — llama-server has no canonical thinking-block input format.

## Introspection and routing

Introspection methods (sync + async): `health()`, `slots()`, `save_slot(id_slot, filename)`, `restore_slot(id_slot, filename)`, `erase_slot(id_slot)`. `count_tokens()` calls `POST /tokenize` and falls back to `chars/4` on connection error.

In managed mode, llama-swap does not proxy llama-server-native paths via the bare URL, but it does expose `/upstream/<model_id>/<arbitrary-path>` (with on-demand model load), so we route through that. Every per-backend introspection method on the provider (`health`, `slots`, `save_slot`, `restore_slot`, `erase_slot`, plus `count_tokens` via its existing `model_id=`) takes an optional `model: str | None = None` kwarg. In managed mode: `model` is required when more than one entry is registered; with exactly one entry the resolver infers it; URL-quotes slashes (e.g. `Qwen/Qwen2.5-3B`) so llama-swap parses the model id correctly. In external mode the `model` kwarg is silently ignored — bare `llama-server` has no model routing.

`Model` exposes mirror methods (`model.health()`, `model.slots()`, `model.save_slot(...)`, etc., sync + async) that auto-bind `self._model_id` — same precedent as `Model.count_tokens()`.

Special case: `provider.health()` with no `model=` in managed mode hits the swap's own `/health` (which returns plain text `"OK"`) and normalises the result to `{"status": "ok"}`; pass `model=` (or use `Model.health()`) to get the per-backend JSON. `count_tokens` silently falls back to chars/4 if the routing helper raises (no models registered) so cache-summary logging never blocks. `running()` / `unload()` / `unload_all()` are llama-swap-native and don't take `model=`.

## Conversation slot save/restore (external mode only)

`Conversation.save_slot(filename)` / `restore_slot(filename)` / `erase_slot()` (sync + async) wrap the raw provider-level `/slots/{id}?action=...` calls so callers don't have to encode the five undocumented quirks of the endpoint. `warm_and_save(filename, *, max_warmup_tokens=1)` is the canonical "warm a static-prefix KV and persist it" recipe: it takes a snapshot, drives a one-token completion against the conversation's current system block (bypassing the response cache, so the warmup always reaches the server and the slot KV is actually warm), rolls history back, and saves slot 0. It requires an empty history (raises `ConversationStateError` otherwise), so call it right after `new_conversation()` or on a clone.

All four require `--slot-save-path` to be set on llama-server; if not, the wrapped `ProviderError` includes a hint pointing at the missing flag. Filenames are sanitised against `[a-zA-Z0-9._-]+` (no `..`, no separators, no leading dot) so server-side `fs_validate_filename` rejections are caught client-side. v1 is hardcoded to slot 0 — fine for the canonical `--parallel 1` deploy.

Managed mode raises `NotImplementedError`: slot semantics across llama-swap model loads are undefined (KV state is per-architecture and the swap may evict the model between calls); callers who really want this can still call `provider.save_slot(model=<id>, ...)` directly.

Atomicity: the conversation methods do not internally lock — wrap a `restore_slot` + `send` pair (or `save_slot` + `send` for warmup composition) with `with provider.slot_lock(): ...` (or `async with provider.aslot_lock(): ...`) when concurrent tasks may mutate slot state. `slot_lock()` / `aslot_lock()` return the bare `threading.Lock` / `asyncio.Lock` instances (per-provider, initialised in `_init_client`); the two locks do not synchronise across the sync/async boundary, so a process should pick one path.

The `?action=erase` endpoint clears slot 0's in-memory KV only — it does NOT delete files under `--slot-save-path`. Callers who need that do filesystem-level cleanup themselves; `--slot-save-path` accumulates `.bin` files indefinitely otherwise.

## Instant abort (`interrupt()`, managed mode only)

`LlamaCppServerProvider.interrupt() -> bool` hard-kills the running llama-swap backend process tree *immediately* so a thread parked inside a blocking `send()`/`stream()` (i.e. inside the OpenAI SDK's HTTP call) gets a transport error and unblocks — the cross-thread cancel hook a responsive consumer needs.

It is **not** a graceful drain: unlike `shutdown()` (which `terminate()`s and waits up to 10s) and unlike the HTTP `unload_all()` (a graceful llama-swap drain), `interrupt()` force-terminates via `_swap_lifecycle._hard_kill_tree` — `taskkill /PID <pid> /T /F` on Windows (whole tree), `proc.kill()` (SIGKILL) on POSIX. It never `killpg`s (the supervisor spawns llama-swap in the parent's process group, so a group kill would take the host down; POSIX orphaned-backend cleanup is a known gap, Windows tree-kill is clean). Thread-safe (takes the supervisor's RLock, which a blocked worker does not hold) and idempotent.

**Recoverable**: it resets the supervisor to the not-started state without consuming `_shutdown_done`, so the next `send()`/`stream()` lazily respawns llama-swap and reloads the model via `_ensure_supervised` (rebuilding the OpenAI/httpx clients against the freshly allocated port). Returns `True` if a backend was actually killed, `False` if nothing was running (idle / no model loaded yet) or in **external mode** (we don't own the process there) — never raises for the nothing-to-kill case. Consumer: MTGAI's `interrupt_local_inference()` calls this from an `ai_lock` cancel hook.

For the unblock to be *instant*, `_build_clients` constructs the managed-mode OpenAI/AsyncOpenAI clients with `max_retries=0` — otherwise the SDK default (`max_retries=2`) retries twice against the now-dead local port (backoff + connect timeout each) before raising, so the blocked `send()` takes seconds to return after the kill. Managed-mode retries add no value anyway (a localhost backend we deliberately killed won't recover on retry); external mode (a real remote server) keeps the SDK default.
