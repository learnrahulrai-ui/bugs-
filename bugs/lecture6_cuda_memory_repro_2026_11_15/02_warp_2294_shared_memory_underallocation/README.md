# NVIDIA/warp #2294: Kernel requests too little shared memory when it moves a tile returned by a `wp.func` to shared storage

Original issue: https://github.com/NVIDIA/warp/issues/2294
Upstream state on 2026-11-15: OPEN; opened 2026-11-11; last upstream update 2026-11-11.

Problem in observable terms: Reported dynamic shared-memory request is 4,224 bytes, but the kernel needs 4,288 bytes (64-byte shortfall); observed illegal memory access on affected versions.

What to examine, without applying the upstream fix first: Track where shared memory needed by a function-returned tile is counted, then compare with kernel launch request.

Required environment: warp-lang, numpy; CUDA tile support
Local suitability: CUDA tile support needs local verification

Entry: python repro.py
Files provided here: `repro.py`.

Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: shared-memory, allocation, tile
