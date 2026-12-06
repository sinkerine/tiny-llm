// Week 2 learner seams. Implement the CUDA kernels here; never link the reference.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>

using at::Tensor;

namespace {

__device__ __forceinline__ __nv_bfloat16 unpack_w4_as_bf16(
    uint32_t word, int nibble_idx, float scale, float bias) {
    uint32_t code = (word >> (4 * nibble_idx)) & 15u;
    return __float2bfloat16(static_cast<float>(code) * scale + bias);
}

__device__ __forceinline__ float unpack_w4_bf16(
    uint32_t word, int nibble_idx, float scale, float bias) {
    return __bfloat162float(unpack_w4_as_bf16(word, nibble_idx, scale, bias));
}

__global__ void w4_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t group_size) {
    int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t m = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) {
        return;
    }

    int64_t packed_k = K >> 3;
    int64_t groups = K / group_size;
    const __nv_bfloat16* x_row = x + m * K;
    const int32_t* p_row = packed + n * packed_k;
    const __nv_bfloat16* s_row = scales + n * groups;
    const __nv_bfloat16* b_row = biases + n * groups;

    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        uint32_t word = static_cast<uint32_t>(p_row[k >> 3]);
        int64_t g = k / group_size;
        float scale = __bfloat162float(s_row[g]);
        float bias = __bfloat162float(b_row[g]);
        float w = unpack_w4_bf16(word, static_cast<int>(k & 7), scale, bias);
        acc += __bfloat162float(x_row[k]) * w;
    }
    out[m * N + n] = __float2bfloat16(acc);
}

constexpr int kW4WarpMatvecWarps = 4;

__global__ void w4_warp_matvec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t group_size) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t n = static_cast<int64_t>(blockIdx.x) * kW4WarpMatvecWarps + warp_id;
    int64_t m = static_cast<int64_t>(blockIdx.y);
    if (m >= M || n >= N) {
        return;
    }

    int64_t packed_k = K >> 3;
    int64_t groups = K / group_size;
    const __nv_bfloat16* x_row = x + m * K;
    const int32_t* p_row = packed + n * packed_k;
    const __nv_bfloat16* s_row = scales + n * groups;
    const __nv_bfloat16* b_row = biases + n * groups;

    float acc = 0.0f;
    for (int64_t k = lane; k < K; k += 32) {
        uint32_t word = static_cast<uint32_t>(p_row[k >> 3]);
        int64_t g = k / group_size;
        float scale = __bfloat162float(s_row[g]);
        float bias = __bfloat162float(b_row[g]);
        float w = unpack_w4_bf16(word, static_cast<int>(k & 7), scale, bias);
        acc += __bfloat162float(x_row[k]) * w;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        out[m * N + n] = __float2bfloat16(acc);
    }
}

__global__ void w4_wmma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t group_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    int64_t m0 = static_cast<int64_t>(blockIdx.y) * 16;
    int64_t n0 = static_cast<int64_t>(blockIdx.x) * 16;
    int lane = threadIdx.x;

    __shared__ alignas(16) __nv_bfloat16 a_sh[16 * 16];
    __shared__ alignas(16) __nv_bfloat16 b_sh[16 * 16];
    __shared__ alignas(16) float c_sh[16 * 16];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>
        a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
        b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int64_t packed_k = K >> 3;
    int64_t groups = K / group_size;

    for (int64_t k0 = 0; k0 < K; k0 += 16) {
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4;
            int c = idx & 15;

            int64_t m = m0 + r;
            int64_t k_a = k0 + c;
            a_sh[idx] = (m < M && k_a < K)
                            ? x[m * K + k_a]
                            : __float2bfloat16(0.0f);

            int64_t n = n0 + r;
            int64_t k_b = k0 + c;
            if (n < N && k_b < K) {
                uint32_t word =
                    static_cast<uint32_t>(packed[n * packed_k + (k_b >> 3)]);
                int64_t g = k_b / group_size;
                float scale = __bfloat162float(scales[n * groups + g]);
                float bias = __bfloat162float(biases[n * groups + g]);
                b_sh[idx] =
                    unpack_w4_as_bf16(word, static_cast<int>(k_b & 7), scale, bias);
            } else {
                b_sh[idx] = __float2bfloat16(0.0f);
            }
        }
        __syncwarp();

        wmma::load_matrix_sync(a_frag, a_sh, 16);
        wmma::load_matrix_sync(b_frag, b_sh, 16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();
    }

    wmma::store_matrix_sync(c_sh, c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int c = idx & 15;
        int64_t m = m0 + r;
        int64_t n = n0 + c;
        if (m < M && n < N) {
            out[m * N + n] = __float2bfloat16(c_sh[idx]);
        }
    }
#endif
}

constexpr int kRmsThreads = 256;
constexpr int kRmsRegisterCap = 4096;
constexpr int kRmsMaxPerThread = kRmsRegisterCap / kRmsThreads;

template <typename scalar_t, bool RegisterCached>
__global__ void rms_norm_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ out,
    int64_t D,
    float eps) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    const scalar_t* x_row = x + row * D;
    scalar_t* out_row = out + row * D;

    float regs[RegisterCached ? kRmsMaxPerThread : 1];
    float sum_sq = 0.0f;
    if constexpr (RegisterCached) {
        int idx = 0;
        for (int64_t col = tid; col < D; col += kRmsThreads) {
            float xf = static_cast<float>(x_row[col]);
            regs[idx++] = xf;
            sum_sq += xf * xf;
        }
    } else {
        for (int64_t col = tid; col < D; col += kRmsThreads) {
            float xf = static_cast<float>(x_row[col]);
            sum_sq += xf * xf;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    }
    __shared__ float warp_sums[kRmsThreads / 32];
    if (lane == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < (kRmsThreads / 32)) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, offset);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(val / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    if constexpr (RegisterCached) {
        int idx = 0;
        for (int64_t col = tid; col < D; col += kRmsThreads) {
            scalar_t normed = static_cast<scalar_t>(regs[idx++] * inv_rms);
            out_row[col] = static_cast<scalar_t>(
                static_cast<float>(normed) * static_cast<float>(weight[col]));
        }
    } else {
        for (int64_t col = tid; col < D; col += kRmsThreads) {
            float xf = static_cast<float>(x_row[col]);
            scalar_t normed = static_cast<scalar_t>(xf * inv_rms);
            out_row[col] = static_cast<scalar_t>(
                static_cast<float>(normed) * static_cast<float>(weight[col]));
        }
    }
}

constexpr int kRopeThreads = 256;

template <typename scalar_t>
__global__ void rope_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ offsets,
    scalar_t* __restrict__ out,
    int64_t L,
    int64_t H,
    int64_t D,
    int64_t total_pairs,
    float base,
    bool traditional) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }

    int64_t half_d = D >> 1;
    int64_t j = idx % half_d;
    int64_t tmp = idx / half_d;
    int64_t h = tmp % H;
    tmp /= H;
    int64_t l = tmp % L;
    int64_t b = tmp / L;

    float pos = static_cast<float>(offsets[b] + l);
    float freq = powf(base, -static_cast<float>(j) / static_cast<float>(half_d));
    float angle = pos * freq;
    scalar_t co = static_cast<scalar_t>(cosf(angle));
    scalar_t si = static_cast<scalar_t>(sinf(angle));

    int64_t row_base = ((b * L + l) * H + h) * D;
    int64_t i0 = traditional ? (2 * j) : j;
    int64_t i1 = traditional ? (2 * j + 1) : (j + half_d);

    float uf = static_cast<float>(x[row_base + i0]);
    float vf = static_cast<float>(x[row_base + i1]);
    float cf = static_cast<float>(co);
    float sf = static_cast<float>(si);

    scalar_t u_co = static_cast<scalar_t>(uf * cf);
    scalar_t v_si = static_cast<scalar_t>(vf * sf);
    scalar_t u_si = static_cast<scalar_t>(uf * sf);
    scalar_t v_co = static_cast<scalar_t>(vf * cf);

    out[row_base + i0] = static_cast<scalar_t>(
        static_cast<float>(u_co) - static_cast<float>(v_si));
    out[row_base + i1] = static_cast<scalar_t>(
        static_cast<float>(u_si) + static_cast<float>(v_co));
}

constexpr int kSwigluThreads = 256;

template <typename scalar_t>
__global__ void swiglu_kernel(
    const scalar_t* __restrict__ gate,
    const scalar_t* __restrict__ up,
    scalar_t* __restrict__ out,
    int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float g = static_cast<float>(gate[idx]);
    float e = expf(-fabsf(g));
    float silu_f = (g >= 0.0f) ? (g / (1.0f + e)) : (g * e / (1.0f + e));
    scalar_t silu_t = static_cast<scalar_t>(silu_f);
    out[idx] = static_cast<scalar_t>(
        static_cast<float>(silu_t) * static_cast<float>(up[idx]));
}

constexpr int kAttnBq = 4;
constexpr int kAttnBk = 16;
constexpr int kAttnHeadDim = 128;
constexpr int kAttnThreads = kAttnBq * 32;
constexpr int kAttnElemPerLane = kAttnHeadDim / 32;

__global__ void tiled_prefill_attention_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ mask,
    __nv_bfloat16* __restrict__ out,
    int64_t Hq,
    int64_t Hkv,
    int64_t L,
    int64_t S,
    float scale,
    bool causal) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int64_t bhq = static_cast<int64_t>(blockIdx.y);
    int64_t b = bhq / Hq;
    int64_t hq = bhq % Hq;
    int64_t hkv = hq / (Hq / Hkv);
    int64_t bhkv = b * Hkv + hkv;

    int64_t q_row = static_cast<int64_t>(blockIdx.x) * kAttnBq + warp_id;
    bool q_valid = q_row < L;

    float q_reg[kAttnElemPerLane] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[kAttnElemPerLane] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l_sum = 0.0f;

    const __nv_bfloat16* q_ptr = q + (bhq * L + q_row) * kAttnHeadDim;
    if (q_valid) {
#pragma unroll
        for (int i = 0; i < kAttnElemPerLane; ++i) {
            q_reg[i] = __bfloat162float(q_ptr[lane + i * 32]);
        }
    }

    const __nv_bfloat16* k_head = k + bhkv * S * kAttnHeadDim;
    const __nv_bfloat16* v_head = v + bhkv * S * kAttnHeadDim;
    const float* mask_row =
        (mask != nullptr && q_valid) ? (mask + (bhq * L + q_row) * S) : nullptr;

    __shared__ __nv_bfloat16 k_tile[kAttnBk][kAttnHeadDim];
    __shared__ __nv_bfloat16 v_tile[kAttnBk][kAttnHeadDim];

    int64_t max_causal_k = S - L + q_row;

    for (int64_t k_start = 0; k_start < S; k_start += kAttnBk) {
#pragma unroll
        for (int r = 0; r < kAttnBk; ++r) {
            int64_t k_pos = k_start + r;
            if (k_pos < S) {
                k_tile[r][tid] = k_head[k_pos * kAttnHeadDim + tid];
                v_tile[r][tid] = v_head[k_pos * kAttnHeadDim + tid];
            }
        }
        __syncthreads();

        if (q_valid) {
            int tile_len = static_cast<int>(
                (k_start + kAttnBk < S) ? kAttnBk : (S - k_start));
            for (int j = 0; j < tile_len; ++j) {
                int64_t k_pos = k_start + j;
                if (causal && k_pos > max_causal_k) {
                    break;
                }
                float mask_val = 0.0f;
                if (mask_row != nullptr) {
                    mask_val = mask_row[k_pos];
                    if (!isfinite(mask_val)) {
                        continue;
                    }
                }

                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < kAttnElemPerLane; ++i) {
                    dot += q_reg[i] * __bfloat162float(k_tile[j][lane + i * 32]);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }

                float s = dot * scale + mask_val;
                float new_m = fmaxf(m, s);
                float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
                float p = expf(s - new_m);
                l_sum = alpha * l_sum + p;
#pragma unroll
                for (int i = 0; i < kAttnElemPerLane; ++i) {
                    o_reg[i] = alpha * o_reg[i] +
                               p * __bfloat162float(v_tile[j][lane + i * 32]);
                }
                m = new_m;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        __nv_bfloat16* out_ptr = out + (bhq * L + q_row) * kAttnHeadDim;
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
        for (int i = 0; i < kAttnElemPerLane; ++i) {
            out_ptr[lane + i * 32] = __float2bfloat16(o_reg[i] * inv_l);
        }
    }
}

}  // namespace

// Reference-only selected scheduling controls are not additional learner tasks.
Tensor decode_cuda(Tensor, Tensor, Tensor, Tensor, double) {
    TORCH_CHECK(false, "online decode is a reference-only scheduling optimization");
}
Tensor qk_norm_rope_cuda(Tensor, Tensor, Tensor, double, double) {
    TORCH_CHECK(false, "QK norm/RoPE fusion is a reference-only scheduling optimization");
}
Tensor w4_cuda(
    Tensor x,
    Tensor packed,
    Tensor scales,
    Tensor biases,
    int64_t group_size,
    int64_t mode) {
    c10::cuda::CUDAGuard guard(x.device());
    int64_t K = x.size(-1);
    int64_t M = x.numel() / K;
    int64_t N = packed.size(0);
    Tensor out = at::empty({M, N}, x.options());
    if (M == 0 || N == 0) {
        return out;
    }

    const auto* x_ptr =
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const int32_t* p_ptr = packed.data_ptr<int32_t>();
    const auto* s_ptr =
        reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>());
    const auto* b_ptr =
        reinterpret_cast<const __nv_bfloat16*>(biases.data_ptr<at::BFloat16>());
    auto* out_ptr =
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    auto stream = at::cuda::getCurrentCUDAStream();

    if (mode == 0) {
        dim3 block(16, 16);
        dim3 grid(
            static_cast<unsigned int>((N + block.x - 1) / block.x),
            static_cast<unsigned int>((M + block.y - 1) / block.y));
        w4_scalar_kernel<<<grid, block, 0, stream>>>(
            x_ptr, p_ptr, s_ptr, b_ptr, out_ptr, M, N, K, group_size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    if (mode == 1) {
        TORCH_CHECK(M <= 8, "w4 warp matvec supports M <= 8");
        dim3 block(kW4WarpMatvecWarps * 32);
        dim3 grid(
            static_cast<unsigned int>((N + kW4WarpMatvecWarps - 1) / kW4WarpMatvecWarps),
            static_cast<unsigned int>(M));
        w4_warp_matvec_kernel<<<grid, block, 0, stream>>>(
            x_ptr, p_ptr, s_ptr, b_ptr, out_ptr, M, N, K, group_size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    if (mode == 2) {
        dim3 block(32);
        dim3 grid(
            static_cast<unsigned int>((N + 15) / 16),
            static_cast<unsigned int>((M + 15) / 16));
        w4_wmma_kernel<<<grid, block, 0, stream>>>(
            x_ptr, p_ptr, s_ptr, b_ptr, out_ptr, M, N, K, group_size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    TORCH_CHECK(false, "unknown W4 kernel mode");
}
Tensor rms_cuda(Tensor x, Tensor weight, double eps) {
    c10::cuda::CUDAGuard guard(x.device());
    int64_t D = x.size(-1);
    int64_t rows = x.numel() / D;
    Tensor out = at::empty_like(x);
    if (rows == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    float eps_f = static_cast<float>(eps);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        x.scalar_type(),
        "rms_cuda",
        [&] {
            const auto* x_ptr = x.data_ptr<scalar_t>();
            const auto* w_ptr = weight.data_ptr<scalar_t>();
            auto* out_ptr = out.data_ptr<scalar_t>();
            if (D <= kRmsRegisterCap) {
                rms_norm_kernel<scalar_t, true>
                    <<<static_cast<unsigned int>(rows), kRmsThreads, 0, stream>>>(
                        x_ptr, w_ptr, out_ptr, D, eps_f);
            } else {
                rms_norm_kernel<scalar_t, false>
                    <<<static_cast<unsigned int>(rows), kRmsThreads, 0, stream>>>(
                        x_ptr, w_ptr, out_ptr, D, eps_f);
            }
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
Tensor rope_cuda(
    Tensor x,
    Tensor offsets,
    int64_t dims,
    double base,
    bool traditional) {
    c10::cuda::CUDAGuard guard(x.device());
    int64_t B = x.size(0);
    int64_t L = x.size(1);
    int64_t H = x.size(2);
    int64_t D = x.size(3);
    int64_t total_pairs = B * L * H * (D >> 1);
    Tensor out = at::empty_like(x);
    if (total_pairs == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    unsigned int grid =
        static_cast<unsigned int>((total_pairs + kRopeThreads - 1) / kRopeThreads);
    float base_f = static_cast<float>(base);
    const int64_t* off_ptr = offsets.data_ptr<int64_t>();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        x.scalar_type(),
        "rope_cuda",
        [&] {
            rope_kernel<scalar_t><<<grid, kRopeThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(),
                off_ptr,
                out.data_ptr<scalar_t>(),
                L,
                H,
                D,
                total_pairs,
                base_f,
                traditional);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
Tensor swiglu_cuda(Tensor gate, Tensor up) {
    c10::cuda::CUDAGuard guard(gate.device());
    int64_t n = gate.numel();
    Tensor out = at::empty_like(gate);
    if (n == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    unsigned int grid =
        static_cast<unsigned int>((n + kSwigluThreads - 1) / kSwigluThreads);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        gate.scalar_type(),
        "swiglu_cuda",
        [&] {
            swiglu_kernel<scalar_t><<<grid, kSwigluThreads, 0, stream>>>(
                gate.data_ptr<scalar_t>(),
                up.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                n);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
Tensor attention_cuda(
    Tensor q,
    Tensor k,
    Tensor v,
    Tensor mask,
    double scale,
    bool causal) {
    c10::cuda::CUDAGuard guard(q.device());
    int64_t B = q.size(0);
    int64_t Hq = q.size(1);
    int64_t L = q.size(2);
    int64_t Hkv = k.size(1);
    int64_t S = k.size(2);

    if (B == 0 || Hq == 0 || L == 0) {
        return at::empty_like(q);
    }
    if (S == 0) {
        return at::zeros_like(q);
    }

    Tensor out = at::empty_like(q);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 block(kAttnThreads);
    dim3 grid(
        static_cast<unsigned int>((L + kAttnBq - 1) / kAttnBq),
        static_cast<unsigned int>(B * Hq));

    const auto* q_ptr =
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    const auto* k_ptr =
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
    const auto* v_ptr =
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
    const float* mask_ptr =
        (mask.numel() > 0) ? mask.data_ptr<float>() : nullptr;
    auto* out_ptr =
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    tiled_prefill_attention_kernel<<<grid, block, 0, stream>>>(
        q_ptr,
        k_ptr,
        v_ptr,
        mask_ptr,
        out_ptr,
        Hq,
        Hkv,
        L,
        S,
        static_cast<float>(scale),
        causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
template <typename T>
__global__ void paged_cache_update_kernel(
    T* __restrict__ pages,
    const T* __restrict__ chunk,
    int64_t num_heads,
    int64_t page_size,
    int64_t head_dim,
    int64_t length,
    int64_t page_id,
    int64_t start) {
    int64_t total = num_heads * length * head_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int64_t d = idx % head_dim;
    int64_t tmp = idx / head_dim;
    int64_t s = tmp % length;
    int64_t h = tmp / length;
    int64_t dst =
        ((page_id * num_heads + h) * page_size + (start + s)) * head_dim + d;
    pages[dst] = chunk[idx];
}

Tensor paged_cache_update_cuda(
    Tensor pages, Tensor chunk, int64_t page_id, int64_t start) {
    TORCH_CHECK(pages.is_cuda() && chunk.is_cuda(), "pages and chunk must be CUDA tensors");
    TORCH_CHECK(pages.is_contiguous(), "pages must be contiguous");
    TORCH_CHECK(pages.dim() == 4 && chunk.dim() == 4, "pages and chunk must be 4D");
    TORCH_CHECK(
        chunk.size(0) == 1 && chunk.size(1) == pages.size(1) &&
            chunk.size(3) == pages.size(3),
        "chunk shape must be [1, H, length, D] matching pages [P, H, page_size, D]");
    TORCH_CHECK(pages.scalar_type() == chunk.scalar_type(), "dtype mismatch");
    TORCH_CHECK(page_id >= 0 && page_id < pages.size(0), "page_id out of range");
    int64_t length = chunk.size(2);
    TORCH_CHECK(
        start >= 0 && start + length <= pages.size(2),
        "paged write out of page bounds");

    c10::cuda::CUDAGuard device_guard(pages.device());
    Tensor chunk_c = chunk.contiguous();

    int64_t num_heads = pages.size(1);
    int64_t page_size = pages.size(2);
    int64_t head_dim = pages.size(3);
    int64_t total = num_heads * length * head_dim;
    if (total == 0) {
        return pages;
    }

    constexpr int threads = 256;
    int64_t blocks = (total + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (pages.scalar_type() == at::kFloat) {
        paged_cache_update_kernel<float><<<blocks, threads, 0, stream>>>(
            pages.data_ptr<float>(),
            chunk_c.data_ptr<float>(),
            num_heads,
            page_size,
            head_dim,
            length,
            page_id,
            start);
    } else if (pages.scalar_type() == at::kBFloat16) {
        paged_cache_update_kernel<at::BFloat16><<<blocks, threads, 0, stream>>>(
            pages.data_ptr<at::BFloat16>(),
            chunk_c.data_ptr<at::BFloat16>(),
            num_heads,
            page_size,
            head_dim,
            length,
            page_id,
            start);
    } else {
        TORCH_CHECK(false, "paged_cache_update_cuda supports float32 and bfloat16 only");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return pages;
}
template <typename T>
__global__ void paged_attention_direct_kernel(
    const T* __restrict__ q,
    const T* __restrict__ key_pages,
    const T* __restrict__ value_pages,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ context_lens,
    T* __restrict__ out,
    int64_t num_heads,
    int64_t num_kv_heads,
    int64_t q_len,
    int64_t head_dim,
    int64_t page_size,
    int64_t max_pages,
    float scale,
    bool causal) {
    int64_t idx = static_cast<int64_t>(blockIdx.x);
    int64_t q_row = idx % q_len;
    int64_t tmp = idx / q_len;
    int64_t h_q = tmp % num_heads;
    int64_t b = tmp / num_heads;
    int64_t h_kv = h_q / (num_heads / num_kv_heads);
    int lane = threadIdx.x;

    T* out_ptr = out + (((b * num_heads + h_q) * q_len + q_row) * head_dim);
    int32_t ctx_len = context_lens[b];
    int32_t visible_len = causal
        ? (ctx_len - static_cast<int32_t>(q_len) + static_cast<int32_t>(q_row) + 1)
        : ctx_len;
    if (ctx_len <= 0 || visible_len <= 0) {
        for (int64_t d = lane; d < head_dim; d += 32) {
            out_ptr[d] = static_cast<T>(0.0f);
        }
        return;
    }

    const T* q_ptr = q + (((b * num_heads + h_q) * q_len + q_row) * head_dim);
    const int32_t* bt_row = block_table + b * max_pages;

    constexpr int MAX_D_PER_LANE = 8;
    float q_reg[MAX_D_PER_LANE];
    float acc[MAX_D_PER_LANE];
#pragma unroll
    for (int i = 0; i < MAX_D_PER_LANE; ++i) {
        int64_t d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (int32_t s = 0; s < visible_len; ++s) {
        int32_t logical_page = s / static_cast<int32_t>(page_size);
        int32_t slot = s % static_cast<int32_t>(page_size);
        int64_t phys_page = static_cast<int64_t>(bt_row[logical_page]);

        int64_t kv_offset =
            ((phys_page * num_kv_heads + h_kv) * page_size + slot) * head_dim;
        const T* k_ptr = key_pages + kv_offset;
        const T* v_ptr = value_pages + kv_offset;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < MAX_D_PER_LANE; ++i) {
            int64_t d = lane + i * 32;
            if (d < head_dim) {
                dot += q_reg[i] * static_cast<float>(k_ptr[d]);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        }

        float score = dot * scale;
        float m_new = fmaxf(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

#pragma unroll
        for (int i = 0; i < MAX_D_PER_LANE; ++i) {
            int64_t d = lane + i * 32;
            if (d < head_dim) {
                acc[i] = acc[i] * alpha + p * static_cast<float>(v_ptr[d]);
            }
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_D_PER_LANE; ++i) {
        int64_t d = lane + i * 32;
        if (d < head_dim) {
            out_ptr[d] = static_cast<T>(acc[i] * inv_l);
        }
    }
}

__global__ void paged_attention_tiled_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ key_pages,
    const __nv_bfloat16* __restrict__ value_pages,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ context_lens,
    __nv_bfloat16* __restrict__ out,
    int64_t num_heads,
    int64_t num_kv_heads,
    int64_t q_len,
    int64_t page_size,
    int64_t max_pages,
    float scale,
    bool causal) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int64_t bhq = static_cast<int64_t>(blockIdx.y);
    int64_t b = bhq / num_heads;
    int64_t h_q = bhq % num_heads;
    int64_t h_kv = h_q / (num_heads / num_kv_heads);

    int64_t q_block_start = static_cast<int64_t>(blockIdx.x) * kAttnBq;
    int64_t q_row = q_block_start + warp_id;
    bool q_valid = q_row < q_len;

    float q_reg[kAttnElemPerLane] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[kAttnElemPerLane] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l_sum = 0.0f;

    const __nv_bfloat16* q_ptr = q + (bhq * q_len + q_row) * kAttnHeadDim;
    if (q_valid) {
#pragma unroll
        for (int i = 0; i < kAttnElemPerLane; ++i) {
            q_reg[i] = __bfloat162float(q_ptr[lane + i * 32]);
        }
    }

    int32_t ctx_len = context_lens[b];
    int64_t q_block_last = q_block_start + kAttnBq - 1;
    if (q_block_last >= q_len) {
        q_block_last = q_len - 1;
    }

    int32_t block_visible_len = ctx_len;
    if (causal) {
        int64_t causal_end =
            static_cast<int64_t>(ctx_len) - q_len + q_block_last + 1;
        if (causal_end < block_visible_len) {
            block_visible_len = static_cast<int32_t>(causal_end);
        }
    }
    if (ctx_len <= 0 || block_visible_len < 0) {
        block_visible_len = 0;
    }

    const int32_t* bt_row = block_table + b * max_pages;
    int64_t max_causal_k = static_cast<int64_t>(ctx_len) - q_len + q_row;

    __shared__ __nv_bfloat16 k_tile[kAttnBk][kAttnHeadDim];
    __shared__ __nv_bfloat16 v_tile[kAttnBk][kAttnHeadDim];

    for (int32_t k_start = 0; k_start < block_visible_len; k_start += kAttnBk) {
        int32_t tile_len = block_visible_len - k_start;
        if (tile_len > kAttnBk) {
            tile_len = kAttnBk;
        }

        for (int32_t r = 0; r < tile_len; ++r) {
            int32_t k_pos = k_start + r;
            int32_t logical_page = k_pos / static_cast<int32_t>(page_size);
            int32_t slot = k_pos % static_cast<int32_t>(page_size);
            int64_t phys_page = static_cast<int64_t>(bt_row[logical_page]);
            int64_t kv_offset =
                ((phys_page * num_kv_heads + h_kv) * page_size + slot) *
                kAttnHeadDim;
            k_tile[r][tid] = key_pages[kv_offset + tid];
            v_tile[r][tid] = value_pages[kv_offset + tid];
        }
        __syncthreads();

        if (q_valid) {
            for (int32_t j = 0; j < tile_len; ++j) {
                int64_t k_pos = static_cast<int64_t>(k_start + j);
                if (causal && k_pos > max_causal_k) {
                    break;
                }

                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < kAttnElemPerLane; ++i) {
                    dot += q_reg[i] *
                           __bfloat162float(k_tile[j][lane + i * 32]);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }

                float score = dot * scale;
                float m_new = fmaxf(m, score);
                float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                float p = expf(score - m_new);
                l_sum = l_sum * alpha + p;
                m = m_new;

#pragma unroll
                for (int i = 0; i < kAttnElemPerLane; ++i) {
                    o_reg[i] = o_reg[i] * alpha +
                               p * __bfloat162float(v_tile[j][lane + i * 32]);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        __nv_bfloat16* out_ptr = out + (bhq * q_len + q_row) * kAttnHeadDim;
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
        for (int i = 0; i < kAttnElemPerLane; ++i) {
            out_ptr[lane + i * 32] = __float2bfloat16(o_reg[i] * inv_l);
        }
    }
}

Tensor paged_attention_cuda(
    Tensor q,
    Tensor key_pages,
    Tensor value_pages,
    Tensor block_table,
    Tensor context_lens,
    int64_t page_size,
    double scale,
    bool causal) {
    TORCH_CHECK(
        q.is_cuda() && key_pages.is_cuda() && value_pages.is_cuda() &&
            block_table.is_cuda() && context_lens.is_cuda(),
        "paged_attention_cuda requires CUDA tensors");
    TORCH_CHECK(
        q.dim() == 4 && key_pages.dim() == 4 && value_pages.sizes() == key_pages.sizes() &&
            block_table.dim() == 2 && context_lens.dim() == 1,
        "invalid paged_attention_cuda tensor shapes");
    int64_t batch = q.size(0);
    int64_t num_heads = q.size(1);
    int64_t q_len = q.size(2);
    int64_t head_dim = q.size(3);
    int64_t num_kv_heads = key_pages.size(1);
    int64_t max_pages = block_table.size(1);
    TORCH_CHECK(head_dim > 0 && head_dim <= 256, "paged_attention_cuda supports head_dim in [1, 256]");
    TORCH_CHECK(num_kv_heads > 0 && num_heads % num_kv_heads == 0, "invalid GQA head counts");
    TORCH_CHECK(key_pages.size(2) == page_size && page_size > 0, "invalid page_size");
    TORCH_CHECK(
        block_table.scalar_type() == at::kInt && context_lens.scalar_type() == at::kInt,
        "block_table and context_lens must be int32");

    c10::cuda::CUDAGuard device_guard(q.device());
    Tensor q_c = q.contiguous();
    Tensor k_c = key_pages.contiguous();
    Tensor v_c = value_pages.contiguous();
    Tensor bt_c = block_table.contiguous();
    Tensor cl_c = context_lens.contiguous();
    Tensor out = at::empty_like(q_c);

    int64_t total_warps = batch * num_heads * q_len;
    if (total_warps == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    if (q_c.scalar_type() == at::kFloat) {
        paged_attention_direct_kernel<float><<<total_warps, 32, 0, stream>>>(
            q_c.data_ptr<float>(),
            k_c.data_ptr<float>(),
            v_c.data_ptr<float>(),
            bt_c.data_ptr<int32_t>(),
            cl_c.data_ptr<int32_t>(),
            out.data_ptr<float>(),
            num_heads,
            num_kv_heads,
            q_len,
            head_dim,
            page_size,
            max_pages,
            static_cast<float>(scale),
            causal);
    } else if (q_c.scalar_type() == at::kBFloat16) {
        if (q_len > 8 && head_dim == kAttnHeadDim) {
            dim3 grid(
                static_cast<unsigned int>((q_len + kAttnBq - 1) / kAttnBq),
                static_cast<unsigned int>(batch * num_heads));
            paged_attention_tiled_bf16_d128_kernel<<<
                grid,
                kAttnThreads,
                0,
                stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(
                    q_c.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(
                    k_c.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(
                    v_c.data_ptr<at::BFloat16>()),
                bt_c.data_ptr<int32_t>(),
                cl_c.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(
                    out.data_ptr<at::BFloat16>()),
                num_heads,
                num_kv_heads,
                q_len,
                page_size,
                max_pages,
                static_cast<float>(scale),
                causal);
        } else {
            paged_attention_direct_kernel<at::BFloat16><<<
                total_warps,
                32,
                0,
                stream>>>(
                q_c.data_ptr<at::BFloat16>(),
                k_c.data_ptr<at::BFloat16>(),
                v_c.data_ptr<at::BFloat16>(),
                bt_c.data_ptr<int32_t>(),
                cl_c.data_ptr<int32_t>(),
                out.data_ptr<at::BFloat16>(),
                num_heads,
                num_kv_heads,
                q_len,
                head_dim,
                page_size,
                max_pages,
                static_cast<float>(scale),
                causal);
        }
    } else {
        TORCH_CHECK(false, "paged_attention_cuda supports float32 and bfloat16 only");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
