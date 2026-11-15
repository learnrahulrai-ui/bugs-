# Upstream reported reproducer for https://github.com/pytorch/pytorch/issues/193982
# Not executed in this session. Test against original affected versions.
import torch

capture_stream = torch.cuda.Stream()
pending = torch.empty(1, device="cuda")
spare = torch.empty(1, device="cuda")
del spare  # keep one cached block available during capture

graph = torch.cuda.CUDAGraph()
with torch.cuda.stream(capture_stream):
    graph.capture_begin(capture_error_mode="thread_local")
    with torch.cuda.stream(torch.cuda.default_stream()):
        pending.record_stream(capture_stream)
        pending.untyped_storage().resize_(0)
        torch.empty(1, device="cuda")
    graph.capture_end()
