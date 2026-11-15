# microsoft/onnxruntime #32847: [CUDA plugin EP] Data race on the shared "ones" buffer

Original issue: https://github.com/microsoft/onnxruntime/issues/32847
Upstream state on 2026-11-15: CLOSED; opened 2026-09-27; last upstream update 2026-09-29.

Problem in observable terms: Four concurrent sessions × 200 rounds should yield 0 wrong values. Reporter observed crashes, incorrect biases and sanitizer errors on affected builds.

What to examine, without applying the upstream fix first: Determine whether a process-wide ones buffer is changed or freed while different streams still use it.

Required environment: C++20, CUDA toolkit, ONNX Runtime built with CUDA plugin EP (not bundled EP)
Local suitability: CLOSED; advanced source build, historic CUDA plugin

Entry: Build an affected ONNX Runtime CUDA-plugin version, compile repro.cc using the command in the issue; run ./repro 4 200.
Files provided here: `repro.cc`.

Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: C++, inference, global-buffer, concurrency
