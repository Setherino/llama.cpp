#include "out-prod.cuh"
#include "convert.cuh"

#include <cstdint>

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || ggml_is_quantized(src0->type));

    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);

    GGML_ASSERT(ne2 % src0->ne[2] == 0);
    GGML_ASSERT(ne3 % src0->ne[3] == 0);

    GGML_ASSERT(ne2 == src1->ne[2]);
    GGML_ASSERT(ne3 == src1->ne[3]);

    // A graph can legitimately contain zero-sized tensors -- llama.cpp builds recurrent-state
    // views as `view_1d(states, state_size*(rs_zero >= 0), ...)`, which collapses to length zero
    // when there is no state to clear. There is no work to do, and hipBLAS rejects a GEMM with a
    // zero extent outright (CUBLAS_STATUS_INVALID_VALUE) rather than treating it as a no-op.
    if (ne0 == 0 || ne1 == 0 || ne01 == 0 || ne2 == 0 || ne3 == 0) {
        return;
    }

    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    const float alpha = 1.0f;
    const float beta = 0.0f;

    CUBLAS_CHECK(cublasSetStream(handle, stream));

    // Dequantize the (frozen) src0 weight to F32 on demand so the backward
    // input-gradient works for quantized weights (e.g. attention projections in
    // LoRA training). F32 src0 is used directly. s0{1,2,3} are src0 element strides.
    const float * src0_d;
    int64_t s01, s02, s03;
    ggml_cuda_pool_alloc<float> src0_alloc(ctx.pool());
    if (src0->type == GGML_TYPE_F32) {
        src0_d = (const float *) src0->data;
        s01 = nb01 / sizeof(float);
        s02 = nb02 / sizeof(float);
        s03 = nb03 / sizeof(float);
    } else {
        to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(src0->type);
        GGML_ASSERT(to_fp32 != nullptr);
        src0_alloc.alloc(ggml_nelements(src0));
        to_fp32(src0->data, src0_alloc.get(), ggml_nelements(src0), stream); // contiguous [ne00,ne01,ne02,ne03]
        src0_d = src0_alloc.get();
        s01 = ne00;
        s02 = ne00*ne01;
        s03 = ne00*ne01*ne02;
    }

    const int64_t lda = s01;
    const int64_t ldc = nb1  / sizeof(float);

    const bool src1_T = ggml_is_transposed(src1);
    const cublasOperation_t src1_cublas_op =  src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int64_t           ldb            = (src1_T ?        nb10 :        nb11) /  sizeof(float);

    // A stride whose extent is 1 carries no information, and ggml is free to leave it at the
    // element size -- so ldb can come out below the minimum cuBLAS requires (it rejects that with
    // CUBLAS_STATUS_INVALID_VALUE rather than ignoring it). With a single row or column there is
    // nothing to stride between, so raising the value cannot change the result. The same reasoning
    // covers lda and ldc. ggml_is_transposed cannot see this case either: it compares nb[0] against
    // nb[1], which are equal when the extent is 1.
    const int64_t lda_min = ne0;                 // op(A) is m x k, A not transposed
    const int64_t ldb_min = src1_T ? ne01 : ne1; // op(B) is k x n; B transposed unless src1_T
    const int64_t ldc_min = ne0;                 // C is m x n

    const int64_t lda_c = lda > lda_min ? lda : lda_min;
    const int64_t ldb_c = ldb > ldb_min ? ldb : ldb_min;
    const int64_t ldc_c = ldc > ldc_min ? ldc : ldc_min;
    GGML_ASSERT(                             (src1_T ?        nb11 :        nb10) == sizeof(float));

    // data strides in dimensions 2/3 (s02/s03 for src0 are set above)
    const size_t s12 = nb12 / sizeof(float);
    const size_t s13 = nb13 / sizeof(float);
    const size_t s2  = nb2  / sizeof(float);
    const size_t s3  = nb3  / sizeof(float);

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    if (dps2 == 1 && ne2 > 1) {
        // src0 has uniform stride s02 along dim 2; batch the inner loop with a strided GEMM
        GGML_ASSERT(ne2 <= std::numeric_limits<int>::max());
        const int batch_count = (int) ne2;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            CUBLAS_CHECK(
                cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, ne01,
                        &alpha, src0_d + (i3/dps3)*s03, lda_c, s02,
                                src1_d +  i3     *s13, ldb_c, s12,
                        &beta,  dst_d  +  i3     *s3,  ldc_c, s2,
                        batch_count));
        }
    } else {
        // Fallback: ne2 == 1 (no batching benefit) or dps2 > 1 (src0 broadcast along dim 2
        // with non-uniform stride; would need cublasSgemmBatched with pointer arrays).
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                CUBLAS_CHECK(
                    cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                            ne0, ne1, ne01,
                            &alpha, src0_d + (i3/dps3)*s03 + (i2/dps2)*s02, lda_c,
                                    src1_d +  i3      *s13 +  i2      *s12, ldb_c,
                            &beta,  dst_d  +  i3      *s3  +  i2      *s2,  ldc_c));
            }
        }
    }
}

// ggml_cuda_out_prod_id
//
// dst[k,m,i] = sum over (e,t) with ids[e,t]==i of a[k, e%r, t] * grad[m, e, t]
//   a    (src0) -> [cols, r (n_used or 1), n_tokens]
//   grad (src1) -> [rows, n_used,          n_tokens]
//   ids  (src2) -> [n_used, n_tokens] (i32)
//   dst         -> [cols, rows, n_expert]
//
// One thread owns one output element (k,m,i) and reduces over all routed slots,
// so writes never collide and no atomics are needed.
static __global__ void out_prod_id_f32(
        const float * __restrict__ a,
        const float * __restrict__ grad,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int cols, const int rows, const int nexp,
        const int r, const int nused, const int ntok,
        const int64_t a_s1,  const int64_t a_s2,
        const int64_t g_s1,  const int64_t g_s2,
        const int64_t id_s0, const int64_t id_s1,
        const int64_t d_s1,  const int64_t d_s2) {

    const int k = blockIdx.x * blockDim.x + threadIdx.x; // cols
    const int m = blockIdx.y * blockDim.y + threadIdx.y; // rows
    const int i = blockIdx.z;                            // expert

    if (k >= cols || m >= rows || i >= nexp) {
        return;
    }

    float acc = 0.0f;
    for (int t = 0; t < ntok; ++t) {
        const int32_t * ids_t = ids + (int64_t) t * id_s1;
        const float   * a_t   = a   + (int64_t) t * a_s2 + k;
        const float   * g_t   = grad + (int64_t) t * g_s2 + m;
        for (int e = 0; e < nused; ++e) {
            if (ids_t[(int64_t) e * id_s0] == i) {
                acc += a_t[(int64_t) (e % r) * a_s1] * g_t[(int64_t) e * g_s1];
            }
        }
    }

    dst[(int64_t) k + (int64_t) m * d_s1 + (int64_t) i * d_s2] = acc;
}

void ggml_cuda_out_prod_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // a    (routed input)
    const ggml_tensor * src1 = dst->src[1]; // grad (of forward output)
    const ggml_tensor * ids  = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne0 == ne00);          // dst cols == a cols
    GGML_ASSERT(ne1 == ne10);          // dst rows == grad rows
    GGML_ASSERT(ne3 == 1);
    GGML_ASSERT(ne02 == ne12);         // same tokens
    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));
    GGML_ASSERT(nb0  == sizeof(float));

    const int cols  = ne0;
    const int rows  = ne1;
    const int nexp  = ne2;
    const int r     = ne01;   // a broadcast dim (n_used or 1)
    const int nused = ne11;   // grad used-expert dim
    const int ntok  = ne12;

    GGML_ASSERT(nused % r == 0);

    const float   * a_d   = (const float   *) src0->data;
    const float   * g_d   = (const float   *) src1->data;
    const int32_t * ids_d = (const int32_t *) ids->data;
    float         * dst_d = (float         *) dst->data;

    cudaStream_t stream = ctx.stream();

    // element strides
    const int64_t a_s1  = nb01 / sizeof(float);
    const int64_t a_s2  = nb02 / sizeof(float);
    const int64_t g_s1  = nb11 / sizeof(float);
    const int64_t g_s2  = nb12 / sizeof(float);
    const int64_t id_s0 = ids->nb[0] / sizeof(int32_t);
    const int64_t id_s1 = ids->nb[1] / sizeof(int32_t);
    const int64_t d_s1  = nb1 / sizeof(float);
    const int64_t d_s2  = nb2 / sizeof(float);

    const dim3 block(32, 8, 1);
    const dim3 grid((cols + block.x - 1) / block.x,
                    (rows + block.y - 1) / block.y,
                    nexp);

    // dst is fully written by the kernel (one thread per element), no pre-zero needed.
    out_prod_id_f32<<<grid, block, 0, stream>>>(
        a_d, g_d, ids_d, dst_d,
        cols, rows, nexp, r, nused, ntok,
        a_s1, a_s2, g_s1, g_s2, id_s0, id_s1, d_s1, d_s2);
    CUDA_CHECK(cudaGetLastError());
}

// ggml_cuda_mul_mat_id_back
//
// db[:,e,t] = as[:,:,i] @ grad[:,e,t],  i = ids[e,t]  (contract over expert rows)
// The experts `as` (src0) may be quantized; they are dequantized to F32 scratch
// once via the type-generic to_fp32 path (handles K-quants), then contracted.
// NOTE: this materializes the dequantized experts. A fused per-row-dequant kernel
// would save that bandwidth/memory (needed at 80B scale); F32 here keeps the F32
// gradient check exact and handles all quant types generically.
static __global__ void mul_mat_id_back_f32(
        const float   * __restrict__ as,   // [cols, rows, nexp] F32 (dequantized)
        const float   * __restrict__ grad, // [rows, nused, ntok]
        const int32_t * __restrict__ ids,  // [nused, ntok]
        float         * __restrict__ dst,  // [cols, nused, ntok]
        const int cols, const int rows, const int nused, const int ntok,
        const int64_t as_s1, const int64_t as_s2,
        const int64_t g_s1,  const int64_t g_s2,
        const int64_t id_s0, const int64_t id_s1,
        const int64_t d_s1,  const int64_t d_s2) {

    const int k = blockIdx.x * blockDim.x + threadIdx.x; // cols
    const int s = blockIdx.y;                            // slot = e + t*nused
    if (k >= cols) {
        return;
    }
    const int e = s % nused;
    const int t = s / nused;
    const int i = ids[(int64_t) e * id_s0 + (int64_t) t * id_s1];

    const float * as_col = as   + k + (int64_t) i * as_s2;      // as[k, :, i], row stride as_s1
    const float * g_col  = grad + (int64_t) e * g_s1 + (int64_t) t * g_s2; // grad[:, e, t], m stride 1

    float acc = 0.0f;
    for (int m = 0; m < rows; ++m) {
        acc += as_col[(int64_t) m * as_s1] * g_col[m];
    }
    dst[(int64_t) k + (int64_t) e * d_s1 + (int64_t) t * d_s2] = acc;
}

void ggml_cuda_mul_mat_id_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // as   [cols, rows, nexp] (maybe quantized)
    const ggml_tensor * src1 = dst->src[1]; // grad [rows, nused, ntok]
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);

    const int64_t cols  = src0->ne[0];
    const int64_t rows  = src0->ne[1];
    const int64_t nexp  = src0->ne[2];
    const int64_t nused = src1->ne[1];
    const int64_t ntok  = src1->ne[2];

    GGML_ASSERT(src1->ne[0] == rows);
    GGML_ASSERT(dst->ne[0] == cols && dst->ne[1] == nused && dst->ne[2] == ntok);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0]  == sizeof(float));

    cudaStream_t stream = ctx.stream();

    const float * as_f32;
    int64_t as_s1, as_s2;
    ggml_cuda_pool_alloc<float> as_alloc(ctx.pool());
    if (src0->type == GGML_TYPE_F32) {
        GGML_ASSERT(src0->nb[0] == sizeof(float));
        as_f32 = (const float *) src0->data;
        as_s1  = src0->nb[1] / sizeof(float);
        as_s2  = src0->nb[2] / sizeof(float);
    } else {
        to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(src0->type);
        GGML_ASSERT(to_fp32 != nullptr);
        as_alloc.alloc(cols * rows * nexp);
        to_fp32(src0->data, as_alloc.get(), cols * rows * nexp, stream); // contiguous [cols,rows,nexp]
        as_f32 = as_alloc.get();
        as_s1  = cols;
        as_s2  = cols * rows;
    }

    const int64_t g_s1  = src1->nb[1] / sizeof(float);
    const int64_t g_s2  = src1->nb[2] / sizeof(float);
    const int64_t id_s0 = ids->nb[0] / sizeof(int32_t);
    const int64_t id_s1 = ids->nb[1] / sizeof(int32_t);
    const int64_t d_s1  = dst->nb[1] / sizeof(float);
    const int64_t d_s2  = dst->nb[2] / sizeof(float);

    const int BX = 64;
    const dim3 block(BX, 1, 1);
    const dim3 grid((cols + BX - 1) / BX, (unsigned) (nused * ntok), 1);

    mul_mat_id_back_f32<<<grid, block, 0, stream>>>(
        as_f32, (const float *) src1->data, (const int32_t *) ids->data, (float *) dst->data,
        (int) cols, (int) rows, (int) nused, (int) ntok,
        as_s1, as_s2, g_s1, g_s2, id_s0, id_s1, d_s1, d_s2);
    CUDA_CHECK(cudaGetLastError());
}
