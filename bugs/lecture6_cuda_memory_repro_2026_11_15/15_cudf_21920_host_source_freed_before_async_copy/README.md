# NVIDIA/cudf #21920: [BUG] JIT transform kernel reads freed host memory on non-default CUDA streams

Original issue: https://github.com/NVIDIA/cudf/issues/21920
Upstream state on 2026-11-15: CLOSED; opened 2026-03-25; last upstream update 2026-03-31.

Problem in observable terms: A non-default-stream JIT call produced misaligned/illegal-address errors; default-stream control succeeded in report.

What to examine, without applying the upstream fix first: Track whether host-side temporary vector remains alive until deferred CUDA copy reads its data.

Required environment: cuDF C++ build, RMM, CUDA 13.0 or newer and non-default stream
Local suitability: CLOSED; requires CUDA 13+, cuDF test/build; cannot verify on original 12.4 toolkit

Entry: Use the upstream C++ test context. repro_fragment.cpp is NOT standalone and must be inserted in a cuDF test.
Files provided here: `repro_fragment.cpp`.

Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: C++, host-lifetime, async-copy, cuDF
