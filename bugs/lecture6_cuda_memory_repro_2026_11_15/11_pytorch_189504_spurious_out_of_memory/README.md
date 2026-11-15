# pytorch/pytorch #189504: CUDACachingAllocator can raise OOM while a fitting free block is in its pool

Original issue: https://github.com/pytorch/pytorch/issues/189504
Upstream state on 2026-11-15: OPEN; opened 2026-07-10; last upstream update 2026-07-28.

Problem in observable terms: Reported first 1,024 MiB allocation fails after waiting; immediate same-size retry succeeds because the pending free finished.

What to examine, without applying the upstream fix first: Trace whether allocator searches reusable blocks again after it waits for stream events and reclaims memory.

Required environment: PyTorch with CUDA caching allocator; original test on 16 GiB GPU
Local suitability: Fills GPU VRAM deliberately; close other GPU jobs first

Entry: Read repro.py first; it deliberately fills almost all device memory. Adapt sizes before attempting on 4 GiB card.
Files provided here: `repro.py`.

Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: allocator, memory-pressure, stream-events
