# NVIDIA/warp #1469: capture_while() fails during multi-stream CUDA graph capture with unjoined sibling stream

Original issue: https://github.com/NVIDIA/warp/issues/1469
Upstream state on 2026-11-15: OPEN; opened 2026-05-19; last upstream update 2026-09-09.

Problem in observable terms: Reported CUDA 904: capturing stream has unjoined work, while a sibling stream has pending work.

What to examine, without applying the upstream fix first: Determine why capture_while pauses the parent stream before the sibling stream's work is joined.

Required environment: warp-lang CUDA; conditional graph features and two streams
Local suitability: Attached upstream repro; not copied automatically

Entry: Open the upstream issue and download repro_capture_while_multistream.py, then run it on an affected version.
Files provided here: Original issue attachment / instructions.
Previous investigation folder: https://github.com/learnrahulrai-ui/bugs-/tree/main/bugs/lecture6_cuda_stream_graph_bugs


Investigation sequence:

1. Identify the public entry point used by the reproducer and the source code it calls. Record the exact package tag or commit.
2. Write down concrete expected output or memory order before running. Keep the original input values.
3. Run the unmodified upstream reproducer in its own process. Capture full stdout, stderr and exit code. When race-dependent, run it more than once and record numerator / denominator.
4. Repeat a control run when the upstream issue provides one (CPU/CUDA, default/secondary stream, single/multiple threads, interpreter/compiled, or same/different process). Avoid inventing a new control if it changes the bug.
5. Walk the failing code path in source; identify the first assumption the result contradicts. Do not change production code until the cause is established.

Evidence to save locally: command line, nvidia-smi, python --version, CUDA runtime/toolkit versions, package version or git commit, actual output, expected output, first failing call, sanitizer output where available.

Read before running: `sed -n '1,200p' README.md`; open scripts in this directory. Reported upstream behaviour is not independent local reproduction. If the script fails to import or compile, first establish environment/feature compatibility instead of labelling that failure as the targeted bug.

Tags: graph, multistream, capture, sync
