# GPU memory, streams, graph and compiler bug reproductions

Curated: 2026-11-15. 15 upstream GitHub reports, one folder per issue. Existing five-bug collection retained: https://github.com/learnrahulrai-ui/bugs-/tree/main/bugs/lecture6_cuda_stream_graph_bugs

Target laptop: GTX 1650 TU117 (sm_75), 4 GiB VRAM, Linux, CUDA toolkit 12.4, driver 580 (previously reported; verify current setup). Many upstream reports used CUDA 13 / newer GPUs. Upstream issue status is a snapshot, not a guarantee the bug persists. **No script has been executed on the laptop here.**

Start with the issue README, inspect requirements, run in an isolated environment, compare the exact expected and actual outputs, and write down observed versions. Closed bugs need the historical affected revision. Do not treat a missing crash on current software as proof that the old report was wrong.

**Run safely:** The OOM reproducer deliberately exhausts GPU memory. Keep other GPU workloads closed. Graph memory errors can terminate a Python process, so run each in its own process. The original issue owns the original script and may describe versions or fixes not reflected in this dated snapshot.

| Order | Issue | Status (2026-11-15) | Entry | First-pass target |
|---:|---|---|---|---|
| 1 | [NVIDIA/warp #2282](./01_warp_2282_padded_vector_layout/README.md) | open | local source file | CPU and CUDA test; first choice |
| 2 | [NVIDIA/warp #2294](./02_warp_2294_shared_memory_underallocation/README.md) | open | local source file | CUDA tile support needs local verification |
| 3 | [pytorch/pytorch #193982](./03_pytorch_193982_allocator_event_during_capture/README.md) | open | local source file | Single GPU; affected PyTorch version required |
| 4 | [triton-lang/triton #11494](./04_triton_11494_concurrent_autotuner/README.md) | open | local source file | Single GPU; multi-threaded CPU reproducer |
| 5 | [triton-lang/triton #11153](./05_triton_11153_interpreter_gpu_wrong_answer/README.md) | open | local source file | CUDA 13 / newer architecture in report; sm_75 not verified |
| 6 | [NVIDIA/warp #1469](./06_warp_1469_multistream_capture_while/README.md) | open | source attachment | Attached upstream repro; not copied automatically |
| 7 | [NVIDIA/warp #1714](./07_warp_1714_gc_thread_graph_capture_race/README.md) | open | source attachment | Probabilistic; upstream workload is large and uses newer GPU |
| 8 | [NVIDIA/warp #2283](./08_warp_2283_serialized_struct_pointer_graph/README.md) | open | local source file | CPU and CUDA test; cross-process pair |
| 9 | [NVIDIA/warp #2284](./09_warp_2284_serialized_texture_graph/README.md) | open | local source file | CPU and CUDA test; cross-process pair |
| 10 | [pytorch/pytorch #201503](./10_pytorch_201503_inplace_reduction_barrier/README.md) | open | local source file | GPU reproduction was on V100 and Blackwell; GTX 1650 not yet checked |
| 11 | [pytorch/pytorch #189504](./11_pytorch_189504_spurious_out_of_memory/README.md) | open | local source file | Fills GPU VRAM deliberately; close other GPU jobs first |
| 12 | [NVIDIA/warp #1418](./12_warp_1418_substream_graph_free/README.md) | closed | local source file | CLOSED; use an affected older tag/commit |
| 13 | [NVIDIA/warp #2094](./13_warp_2094_scan_scratch_wrong_stream/README.md) | closed | local source file | CLOSED; requires torch + compute-sanitizer for diagnostic |
| 14 | [microsoft/onnxruntime #32847](./14_onnxruntime_32847_gemm_shared_ones_buffer/README.md) | closed | local source file | CLOSED; advanced source build, historic CUDA plugin |
| 15 | [NVIDIA/cudf #21920](./15_cudf_21920_host_source_freed_before_async_copy/README.md) | closed | local source file | CLOSED; requires CUDA 13+, cuDF test/build; cannot verify on original 12.4 toolkit |

Most useful first-pass sequence: [Warp #2282](./01_warp_2282_padded_vector_layout/README.md) → [Warp #2294](./02_warp_2294_shared_memory_underallocation/README.md) → [PyTorch #193982](./03_pytorch_193982_allocator_event_during_capture/README.md) → [Triton #11494](./04_triton_11494_concurrent_autotuner/README.md) → [Warp #1469](./06_warp_1469_multistream_capture_while/README.md).

For long upstream code or missing attached reproducer, use the original issue link. Files here are sourced from issue code blocks and carry their upstream URL, not independently rewritten or debugged. The code is for reproducing and studying, not a claim of correctness or a ready fix.
