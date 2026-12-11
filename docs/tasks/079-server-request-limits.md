# 079 — llama-server request limits, secure by default (planning-thread defaults after #64)

Serving · branch `task/079-server-request-limits` · follow-up of #64 (task 078). Decided by the planning thread (owner may override):

1. **Answer length:** the server's `-n` / `--n-predict` becomes a hard cap. A request's `max_tokens` / `n_predict` can only lower it
   (min of both); `-n -1` (unlimited) keeps today's behaviour. Applies to every completion path (OpenAI chat/completions, legacy
   `/completion`, infill, streamed and non-streamed, resumed `X-Conversation-Id` streams).
2. **`n_probs`:** capped by a new server flag `--n-probs-max N` (default 20); a request above it is clamped (or rejected with 400 —
   pick one, document it, test it). The flag raises the cap.
3. **`/slots`:** off by default (`--slots` enables it; keep upstream's `--no-slots` working). When enabled, the response must not
   contain prompt text or generated text (token counts, timings and state only).

Keep the changes minimal and upstream-friendly; list them in `UPSTREAM.md`. Update `kit/serve.sh` / `kit/README.md` defaults table and
the server README for the three settings.

## Oracle / proof
- Extend `scripts/server-lan-check.py` (gate step from #64) or the server unit tests: max_tokens above / below `-n`, `-n -1`, streamed and
  resumed paths; `n_probs` at / above the cap; `/slots` disabled by default (404/501), enabled without prompt text. Runs on loopback, high
  port, tiny models (`.dev/models/tiny/`), under SDE where the gate runs it.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
The three limits are on by default, documented, covered by gate tests.
