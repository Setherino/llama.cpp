#include "common.cuh"

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// expert-grouped outer product: gradient of ggml_mul_mat_id w.r.t. its expert weights.
void ggml_cuda_out_prod_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// gradient of ggml_mul_mat_id w.r.t. its routed input (dequantizes the experts).
void ggml_cuda_mul_mat_id_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
