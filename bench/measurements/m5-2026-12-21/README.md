# Mistral benchmark records, 2026-12-21

These are the measurement summaries and timing exports linked from the [HTTP report](../../m5_e2e.md) and [kernel notes](../../m5_profiling.md). The files use UTF-8 and LF. Console summaries have a .txt extension.

The [combined run](codex-e2e-combined-20261221-174647.txt) and [exact-repeat run](codex-e2e-combinedcache-20261221-174420.txt) back the development table in the main README. An earlier run with incorrectly encoded Swedish inputs was excluded.

The historical lab scripts expect a separate GPU lock helper, local model files and prompt fixtures. Paths under bench/results in the notes refer to those runs. This snapshot omits model files, prompt and response bodies, browser profiles, executables and Nsight captures. The [streaming client](../../stream_suite.py) can be used independently with a running local server.
