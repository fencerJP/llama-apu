#include "common.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// Same, with a per-channel F16 sign applied before the butterflies. The sign
// repeats every sign_chunks * 512 elements of the flattened input.
bool ggml_cuda_op_fwht_signed(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                             const ggml_tensor * sign, int64_t sign_chunks, ggml_tensor * dst);
