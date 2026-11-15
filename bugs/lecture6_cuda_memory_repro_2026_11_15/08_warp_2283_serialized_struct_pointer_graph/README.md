# NVIDIA/warp #2283: Loaded APIC graph crashes when a kernel reads through a struct array's `wp.array` field

Original issue: https://github.com/NVIDIA/warp/issues/2283
Upstream state on 2026-11-15: OPEN; opened 2026-11-10; last upstream update 2026-11-10.

Problem in observable terms: Save-process output 5; load-process should output 5. Reported CUDA error 700 or CPU segmentation fault.

What to examine, without applying the upstream fix first: Check whether a saved graph containing a pointer in a struct refers to a valid allocation in a different process.

Required environment: warp-lang; CPU or CUDA
Local suitability: CPU and CUDA test; cross-process pair

Entry: python save_graph.py && python load_graph.py
Files provided here: `save_graph.py`, `load_graph.py`.

Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: graph-serialization, pointer-lifetime, process
