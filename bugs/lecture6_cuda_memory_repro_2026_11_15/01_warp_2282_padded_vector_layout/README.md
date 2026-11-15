# NVIDIA/warp #2282: Register and indexed tile operations produce wrong results for padded vector and matrix arrays

Original issue: https://github.com/NVIDIA/warp/issues/2282
Upstream state on 2026-11-15: OPEN; opened 2026-11-10; last upstream update 2026-11-10.

Problem in observable terms: Padded rows [0,1,2,*], [4,5,6,*], [8,9,10,*] must produce [0,1,2], [4,5,6], [8,9,10]. Reported erroneous output starts next row at 3, then 6.

What to examine, without applying the upstream fix first: Check whether vector memory spacing is respected when values move into and out of register tiles.

Required environment: warp-lang, numpy; CPU or CUDA
Local suitability: CPU and CUDA test; first choice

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

Tags: layout, padding, vector, tile
