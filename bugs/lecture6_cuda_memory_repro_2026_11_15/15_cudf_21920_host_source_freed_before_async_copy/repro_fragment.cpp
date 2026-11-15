// Reproducer excerpt from https://github.com/NVIDIA/cudf/issues/21920
// Not executed in this session.
rmm::cuda_stream stream;  // non-default

auto iter = thrust::make_constant_iterator(1.0);
auto col  = cudf::test::fixed_width_column_wrapper<double>(iter, iter + 100);
cudf::column_view cv = col;
auto table = cudf::table_view(std::vector<cudf::column_view>{cv});

auto expr = cudf::ast::column_reference(0);

// Triggers cudaErrorMisalignedAddress under compute-sanitizer
auto result = cudf::compute_column_jit(table, expr, stream);
stream.synchronize();
