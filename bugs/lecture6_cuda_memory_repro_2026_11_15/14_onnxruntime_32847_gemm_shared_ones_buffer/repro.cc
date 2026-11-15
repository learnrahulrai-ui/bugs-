// Reproducer excerpt from https://github.com/microsoft/onnxruntime/issues/32847
// Not executed in this session.
// Several sessions, each with its own thread and CUDA stream, run a Gemm with bias on the same GPU with the CUDA plugin
// EP. In every round each thread uses a larger M, so the shared buffer of ones used to broadcast the bias keeps growing
// while the other threads use it. Expected: Y[m][n] == 4 + n. Usage: ./repro [sessions] [rounds]
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <onnxruntime_cxx_api.h>

// Y[M, 4] = A[M, 4] @ ones[4, 4] + [0, 1, 2, 3]: a single Gemm node, dynamic M, opset 17. Generated with onnx 1.22.0:
//   A = helper.make_tensor_value_info("A", TensorProto.FLOAT, ["M", 4])
//   Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", 4])
//   B = helper.make_tensor("B", TensorProto.FLOAT, [4, 4], np.ones(16, np.float32))
//   C = helper.make_tensor("C", TensorProto.FLOAT, [4], np.arange(4, dtype=np.float32))
//   node = helper.make_node("Gemm", ["A", "B", "C"], ["Y"], alpha=1.0, beta=1.0, transA=0, transB=0)
//   graph = helper.make_graph([node], "gemm_bias", [A], [Y], [B, C])
//   model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
alignas(4) constexpr unsigned char kModel[] = {
    0x08, 0x09, 0x3a, 0xf2, 0x01, 0x0a, 0x51, 0x0a, 0x01, 0x41, 0x0a, 0x01, 0x42, 0x0a, 0x01, 0x43,
    0x12, 0x01, 0x59, 0x22, 0x04, 0x47, 0x65, 0x6d, 0x6d, 0x2a, 0x0f, 0x0a, 0x05, 0x61, 0x6c, 0x70,
    0x68, 0x61, 0x15, 0x00, 0x00, 0x80, 0x3f, 0xa0, 0x01, 0x01, 0x2a, 0x0e, 0x0a, 0x04, 0x62, 0x65,
    0x74, 0x61, 0x15, 0x00, 0x00, 0x80, 0x3f, 0xa0, 0x01, 0x01, 0x2a, 0x0d, 0x0a, 0x06, 0x74, 0x72,
    0x61, 0x6e, 0x73, 0x41, 0x18, 0x00, 0xa0, 0x01, 0x02, 0x2a, 0x0d, 0x0a, 0x06, 0x74, 0x72, 0x61,
    0x6e, 0x73, 0x42, 0x18, 0x00, 0xa0, 0x01, 0x02, 0x12, 0x09, 0x67, 0x65, 0x6d, 0x6d, 0x5f, 0x62,
    0x69, 0x61, 0x73, 0x2a, 0x4b, 0x08, 0x04, 0x08, 0x04, 0x10, 0x01, 0x22, 0x40, 0x00, 0x00, 0x80,
    0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80,
    0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80,
    0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80,
    0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x42, 0x01, 0x42,
    0x2a, 0x19, 0x08, 0x04, 0x10, 0x01, 0x22, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f,
    0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40, 0x42, 0x01, 0x43, 0x5a, 0x14, 0x0a, 0x01, 0x41,
    0x12, 0x0f, 0x0a, 0x0d, 0x08, 0x01, 0x12, 0x09, 0x0a, 0x03, 0x12, 0x01, 0x4d, 0x0a, 0x02, 0x08,
    0x04, 0x62, 0x14, 0x0a, 0x01, 0x59, 0x12, 0x0f, 0x0a, 0x0d, 0x08, 0x01, 0x12, 0x09, 0x0a, 0x03,
    0x12, 0x01, 0x4d, 0x0a, 0x02, 0x08, 0x04, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x11,
};

int main(int argc, char** argv) {
  const int sessions = argc > 1 ? std::atoi(argv[1]) : 4;
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 200;

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "repro");
  env.RegisterExecutionProviderLibrary("CUDAExecutionProvider", ORT_TSTR("libonnxruntime_providers_cuda.so"));
  Ort::ConstEpDevice device{nullptr};
  for (const auto& d : env.GetEpDevices()) {
    if (std::string(d.EpName()) == "CUDAExecutionProvider") {
      device = d;
      break;
    }
  }
  if (!device) {
    std::fprintf(stderr, "no CUDA plugin EP device\n");
    return 2;
  }

  std::vector<cudaStream_t> streams(sessions);
  std::vector<Ort::Session> session;
  for (int i = 0; i < sessions; ++i) {
    cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);  // keep the Gemm node as it is
    options.AppendExecutionProvider_V2(
        env, {device}, {{"user_compute_stream", std::to_string(reinterpret_cast<uintptr_t>(streams[i]))}});
    session.emplace_back(env, kModel, sizeof(kModel), options);
  }

  std::barrier sync(sessions);
  std::vector<int> wrong(sessions, 0);
  std::vector<std::thread> threads;
  for (int t = 0; t < sessions; ++t) {
    threads.emplace_back([&, t] {
      for (int r = 0; r < rounds; ++r) {
        sync.arrive_and_wait();
        const int64_t m = 1 + int64_t{r} * sessions + t;  // larger than any M of the previous round
        std::vector<float> a(m * 4, 1.f);
        const int64_t shape[] = {m, 4};
        auto cpu = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        auto input = Ort::Value::CreateTensor<float>(cpu, a.data(), a.size(), shape, 2);
        const char* in[] = {"A"};
        const char* out[] = {"Y"};
        auto y = session[t].Run(Ort::RunOptions{}, in, &input, 1, out, 1);
        const float* data = y[0].GetTensorData<float>();
        for (int64_t i = 0; i < m * 4; ++i) {
          if (data[i] != 4.f + (i % 4)) {
            if (wrong[t]++ == 0) {
              std::printf("WRONG: thread %d, M = %ld: Y[%ld][%ld] = %g, expected %g\n", t, static_cast<long>(m),
                          static_cast<long>(i / 4), static_cast<long>(i % 4), data[i], 4.f + (i % 4));
            }
            break;
          }
        }
      }
    });
  }
  for (auto& thread : threads) thread.join();

  int total = 0;
  for (int w : wrong) total += w;
  std::printf("%d sessions x %d rounds: %d wrong results\n", sessions, rounds, total);
  return total == 0 ? 0 : 1;
}
