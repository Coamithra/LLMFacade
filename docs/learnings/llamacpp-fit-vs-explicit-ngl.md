# llama.cpp b10057: `--fit on` aborts when `--n-gpu-layers` is explicitly set

**Date:** 2026-07-17. **Cost:** a crashed production-path smoke (502 from llama-swap, 36s in) after a routine llama.cpp update, plus the debugging session to trace it.

## The behavior change

Up to at least b9500 (2026-06-04), `--fit on` treated an explicit `--n-gpu-layers N` as an
input and adjusted the *other* launch params around it. Somewhere between b9500 and
b10057 (2026-07-17), upstream changed this: an explicit `--n-gpu-layers` now makes the
fit **abort entirely**, logged as a single easily-missed warning:

```
common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort
```

The server then proceeds with the raw user values. A model bigger than VRAM (the
17 GB Gemma 4 26B-A4B `UD-Q4_K_M` on a 12 GB RTX 4070 Ti) passes the health check,
then **crashes mid-first-completion** — surfacing as llama-swap `proxy error: wsarecv:
An existing connection was forcibly closed` → HTTP 502 → facade `ProviderError`.

## Why this bites llmfacade specifically

Managed mode bakes `--fit on` by default (`fit=True`) as its "OOM-safe by default"
promise, *and* forwards any `n_gpu_layers` launch knob verbatim. Before b10057 the
combo was fine; after, setting `n_gpu_layers` silently voids the fit. The classic
`n_gpu_layers=99` idiom ("offload everything" — a magic number from before `-1`/auto
existed) is exactly the value that triggers it, and it was sitting in consumer code
(LauraAdminHelper's `combine_invoices.py`).

Since 2026-07-17, `new_model()` warns when the merged config has `fit=True` plus an
explicit `n_gpu_layers >= 0` (a `-1` is the modern "runtime decides" spelling and
doesn't trip the abort). Fix on the caller side: **delete the `n_gpu_layers` knob**
and let `--fit` place layers — its default is "as much as fits", which is what
`99` always meant to say. Callers who genuinely want manual placement should set
`fit=False` to make that explicit.

## Symptom checklist (how this presents next time)

- llama-swap log: health check *passes*, then `proxy error ... forcibly closed` + 502
  on the first `/v1/chat/completions`.
- llama-server log (run the same cmd by hand to see it): the `common_fit_params ...
  abort` warning near the top, long before the crash.
- Only models larger than free VRAM crash; smaller models mask the regression —
  a smoke test with a small GGUF passes while the production model dies.

## Related

- The b10057 update also brought MTP speculative-decoding support (PR
  ggml-org/llama.cpp#23398) — the reason we updated past b9500 at all.
- [llamacpp-low-vram-moe-flags.md](llamacpp-low-vram-moe-flags.md) — the
  `n_gpu_layers=-1` + `n_cpu_moe` split for MoE spill (unaffected: `-1` doesn't
  abort the fit).
