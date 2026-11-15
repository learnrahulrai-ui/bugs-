# NVIDIA/warp #1714: Array frees from a garbage-collector thread can invalidate an in-progress graph capture

Original issue: https://github.com/NVIDIA/warp/issues/1714
Upstream state on 2026-11-15: OPEN; opened 2026-07-31; last upstream update 2026-08-03.

Problem in observable terms: Reported Stream is not capturing / CUDA error 906. On the reporter's setup 5 of 20 runs crashed.

What to examine, without applying the upstream fix first: Check which CPU thread frees GPU arrays while another is starting a graph capture.

Required environment: warp-lang, numpy, thread pool, CUDA graphs
Local suitability: Probabilistic; upstream workload is large and uses newer GPU

Entry: Use full repro_906.py linked in upstream issue (the issue includes only a trimmed, non-standalone excerpt).
Files provided here: Original issue attachment / instructions.

Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: concurrency, free, graph-capture, race
