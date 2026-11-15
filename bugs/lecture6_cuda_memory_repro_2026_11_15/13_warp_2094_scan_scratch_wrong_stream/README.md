# NVIDIA/warp #2094: `array_scan` frees its CUB scratch on the NULL stream, out of order with a borrowed non-blocking stream (compute-sanitizer use-after-free / free-before-alloc)

Original issue: https://github.com/NVIDIA/warp/issues/2094
Upstream state on 2026-11-15: CLOSED; opened 2026-10-15; last upstream update 2026-10-29.

Problem in observable terms: Compute Sanitizer reports free-before-alloc and use-after-free for a 1,023-byte scratch allocation on a borrowed non-blocking stream.

What to examine, without applying the upstream fix first: Determine which stream orders allocation, scan kernels, and memory release.

Required environment: warp-lang, torch, CUDA mempool, compute-sanitizer
Local suitability: CLOSED; requires torch + compute-sanitizer for diagnostic

Entry: Read the repro header for the run modes; execute with compute-sanitizer --tool memcheck; old collection has additional notes.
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

Tags: scan, async-free, stream, sanitizer
