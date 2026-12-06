# Response cache (deterministic replay)

Off by default. Set `cache_dir=<path>` at any of provider, model, or conversation scope to enable a filesystem-backed cache of `Response` objects. On a hit, no provider call is made — the stored response is returned (or replayed as a stream). The hash key covers every input that affects output: provider name, the provider's `base_url` (`None` for the default endpoint — so two same-name providers at different endpoints sharing a `cache_dir` never replay each other's output), model id, system blocks (including `cache=True` markers — flipping caching gets fresh output, by design), the full message list (image bytes hashed via SHA-256), tool schemas in registration order, the merged effective settings (with `Enum`s normalised to `.value`), and the `stop` list. Storage layout: `<cache_dir>/<provider>/<model_id>/<sha256>.json`, where each file holds the canonical fingerprint (for inspection) plus the serialised response.

`cache_dir` cascades convo > model > provider exactly like `log_dir`. Pass `cache_dir=False` at any scope to disable for that scope; a lower scope can re-enable with its own `cache_dir`. `cache_mode` cascades the same way (default `"read_write"`):

- `"read_write"` — read on hit, call provider on miss and write the result.
- `"read_only"` — read on hit, call provider on miss but do not write.
- `"record_only"` — always call provider, write the result (overwrites any existing entry).
- `"replay_only"` — read on hit, raise `CacheMissError` on miss. No provider call. Use this in CI to guarantee no accidental API spend.

Streaming hits are reconstructed by `cache.replay_stream(resp)`: thinking blocks (and their deltas) come first, then a single `text_delta` carrying the full text, then one event per tool call, then a terminal `done` event with the cached `usage` and `finish_reason`. This is enough to drive any consumer that handles real streams; faithful chunk-timing replay is intentionally not attempted. Hits skip `_finalize_stream` entirely so the cached blocks land in history in their original order.
