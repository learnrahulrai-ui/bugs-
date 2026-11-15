# pytorch/pytorch #201503: [inductor] In-place reduction stores race when num_warps replicates the block: the triton#1615 barrier guard covers only broadcast indices

Original issue: https://github.com/pytorch/pytorch/issues/201503
Upstream state on 2026-11-15: OPEN; opened 2026-10-20; last upstream update 2026-10-26.

Problem in observable terms: 16x4=64 logical data elements distributed across 8x32=256 threads; reproducer reported intermittent wrong sums. Control with barrier has 0 errors in reported runs.

What to examine, without applying the upstream fix first: Identify whether one warp overwrites data another warp still must read, and where the missing barrier belongs.

Required environment: PyTorch torch.compile, Triton, CUDA GPU
Local suitability: GPU reproduction was on V100 and Blackwell; GTX 1650 not yet checked

Entry: python repro_triton.py 8 ; compare python repro_triton.py 8 barrier; or python repro_inductor.py
Files provided here: `repro_inductor.py`, `repro_triton.py`.

Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: synchronization, warp, shared-layout, compiler
