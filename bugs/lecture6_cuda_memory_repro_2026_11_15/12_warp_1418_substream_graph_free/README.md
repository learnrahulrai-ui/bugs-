# NVIDIA/warp #1418: wp_free_device_async on a forked substream causes use-after-free during graph replay

Original issue: https://github.com/NVIDIA/warp/issues/1418
Upstream state on 2026-11-15: CLOSED; opened 2026-05-03; last upstream update 2026-05-20.

Problem in observable terms: Graph replay may show CUDA illegal address after memory is freed without depending on the substream kernel that used it.

What to examine, without applying the upstream fix first: Compare memory-free graph node dependencies with the last kernel using that allocation.

Required environment: warp-lang CUDA streams and graphs; earlier versions
Local suitability: CLOSED; use an affected older tag/commit

Entry: python repro.py on historical affected Warp version; old collection also contains investigation notes.
Files provided here: `repro.py`.
Previous investigation folder: https://github.com/learnrahulrai-ui/bugs-/tree/main/bugs/lecture6_cuda_stream_graph_bugs


Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: graph, use-after-free, stream
