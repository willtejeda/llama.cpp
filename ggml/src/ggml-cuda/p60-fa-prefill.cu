// Adapted from sbendhiba/llama-cpp-pascal-patches, 73-p60-fattn-prefill-h256.patch.
// MIT License
//
// Copyright (c) 2026 shinbunbun
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "p60-fa-prefill.cuh"

#include <climits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FLASH_ATTN_AVAILABLE)
namespace {

constexpr int D = 256, G = 8, PQ = 4, PR = PQ * G, PK = 32, PKP = PK / 2, DP = D / 2;

struct prefill_params {
    const float * Q;
    int64_t q_t, q_h; // float strides
    const half * K;
    int64_t k_p, k_h; // half strides
    const half * V;
    int64_t v_p, v_h;
    const half * mask;
    int64_t m_t;
    int L;
    float scale;
};

// Each block owns 4 queries x 8 heads of one KV head; K/V tiles contain 32 keys.
__global__ void __launch_bounds__(256, 1) p60_fa_prefill_kernel(
        const prefill_params P, int T, float * dst, int64_t d_h, int64_t d_t) {
#if __CUDA_ARCH__ >= 600
    __shared__ __align__(16) half2 QP[DP][PR];  // 16 KiB
    __shared__ __align__(16) half2 KV[DP * PK]; // 16 KiB: KP for QK, then VP for PV
    __shared__ __align__(16) half2 PP[PKP][PR];  // 2 KiB
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, tid = threadIdx.x;
    const int t0 = blockIdx.x * PQ, kvh = blockIdx.y;
    half2 (*KP)[PK] = (half2 (*)[PK]) KV;
    half2 (*VP)[D]  = (half2 (*)[D]) KV;

    {
        const int row = tid >> 3, part = tid & 7, tq = row / G, j = row % G, t = t0 + tq;
        const float * src = P.Q + (int64_t) t * P.q_t + (int64_t) (kvh * G + j) * P.q_h + 32 * part;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float2 v = t < T ? *(const float2 *) (src + 2 * i) : make_float2(0.f, 0.f);
            QP[16 * part + i][row] = __floats2half2_rn(v.x, v.y);
        }
    }
    const half * Kh = P.K + kvh * P.k_h;
    const half * Vh = P.V + kvh * P.v_h;

    float m[4], l[4], o[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        m[i] = -INFINITY;
        l[i] = 0.f;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            o[i][d] = 0.f;
        }
    }
    __syncthreads();

    // Prefetch V during QK and the next K tile during PV.
    uint4 kreg[4], vreg[4];
    int kreg_tile = -1;
    auto load_k = [&](int k0) {
        const uint4 * src = (const uint4 *) (Kh + (int64_t) (k0 + lane) * P.k_p + 32 * w);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            kreg[c] = k0 + lane < P.L ? __ldg(src + c) : make_uint4(0, 0, 0, 0);
        }
        kreg_tile = k0;
    };
    auto load_v = [&](int k0) {
        const int kp = tid >> 4, dc = (tid & 15) * 16, ka = k0 + 2 * kp, kb = ka + 1;
        vreg[0] = vreg[1] = vreg[2] = vreg[3] = make_uint4(0, 0, 0, 0);
        if (ka < P.L) {
            const uint4 * pa = (const uint4 *) (Vh + (int64_t) ka * P.v_p + dc);
            vreg[0] = __ldg(pa);
            vreg[1] = __ldg(pa + 1);
        }
        if (kb < P.L) {
            const uint4 * pb = (const uint4 *) (Vh + (int64_t) kb * P.v_p + dc);
            vreg[2] = __ldg(pb);
            vreg[3] = __ldg(pb + 1);
        }
    };
    load_k(0);

    for (int k0 = 0; k0 < P.L; k0 += PK) {
        const int key = k0 + lane;
        float mk[4];
        bool any = false;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = t0 + (4 * w + i) / G;
            mk[i] = (t < T && key < P.L) ? __half2float(P.mask[(int64_t) t * P.m_t + key]) : -INFINITY;
            any |= mk[i] != -INFINITY;
        }
        if (!__syncthreads_or(any)) {
            continue;
        }
        if (kreg_tile != k0) {
            load_k(k0);
        }
        {
            const half2 * kh = (const half2 *) kreg;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                KP[16 * w + i][lane] = kh[i];
            }
        }
        load_v(k0);
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int c = 0; c < DP; c += 16) {
            half2 h[4][4]; // Four independent chains per row hide HFMA2 latency.
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    h[i][u] = __float2half2_rn(0.f);
                }
            }
#pragma unroll
            for (int kp = c; kp < c + 16; kp++) {
                const uint4 q4 = *(const uint4 *) &QP[kp][4 * w];
                const half2 kk = KP[kp][lane];
                const int u = kp & 3;
                h[0][u] = __hfma2(*(const half2 *) &q4.x, kk, h[0][u]);
                h[1][u] = __hfma2(*(const half2 *) &q4.y, kk, h[1][u]);
                h[2][u] = __hfma2(*(const half2 *) &q4.z, kk, h[2][u]);
                h[3][u] = __hfma2(*(const half2 *) &q4.w, kk, h[3][u]);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __half22float2(__hadd2(__hadd2(h[i][0], h[i][1]), __hadd2(h[i][2], h[i][3])));
                sc[i] += f.x + f.y;
            }
        }

        float alpha[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float sv = sc[i] * P.scale + mk[i];
            float mx = sv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float mn = fmaxf(m[i], mx);
            const float p = mn == -INFINITY ? 0.f : __expf(sv - mn);
            alpha[i] = mn == -INFINITY ? 1.f : __expf(m[i] - mn);
            float sum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xffffffff, sum, off);
            }
            l[i] = l[i] * alpha[i] + sum;
            m[i] = mn;
            const float pn = __shfl_down_sync(0xffffffff, p, 1);
            if ((lane & 1) == 0) {
                PP[lane >> 1][4 * w + i] = __floats2half2_rn(p, pn);
            }
        }
        __syncthreads(); // KP reads must finish before KV becomes VP.
        {
            const int kp = tid >> 4, dc = (tid & 15) * 16;
            const half * ha0 = (const half *) &vreg[0], * ha1 = (const half *) &vreg[1];
            const half * hb0 = (const half *) &vreg[2], * hb1 = (const half *) &vreg[3];
            half2 out[16];
#pragma unroll
            for (int e = 0; e < 8; e++) {
                out[e] = __halves2half2(ha0[e], hb0[e]);
                out[8 + e] = __halves2half2(ha1[e], hb1[e]);
            }
#pragma unroll
            for (int e = 0; e < 16; e += 4) {
                *(uint4 *) &VP[kp][dc + e] = *(const uint4 *) &out[e];
            }
        }
        if (k0 + PK < P.L) {
            load_k(k0 + PK);
        }
        __syncthreads();

        {
            half2 h[4][8];
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int d = 0; d < 8; d++) {
                    h[i][d] = __float2half2_rn(0.f);
                }
            }
#pragma unroll 4
            for (int kp = 0; kp < PKP; kp++) {
                const uint4 p4 = *(const uint4 *) &PP[kp][4 * w];
                const uint4 v0 = *(const uint4 *) &VP[kp][8 * lane], v1 = *(const uint4 *) &VP[kp][8 * lane + 4];
                const half2 * ph = (const half2 *) &p4, * vh0 = (const half2 *) &v0, * vh1 = (const half2 *) &v1;
#pragma unroll
                for (int i = 0; i < 4; i++) {
#pragma unroll
                    for (int d = 0; d < 4; d++) {
                        h[i][d]     = __hfma2(ph[i], vh0[d], h[i][d]);
                        h[i][4 + d] = __hfma2(ph[i], vh1[d], h[i][4 + d]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int d = 0; d < 8; d++) {
                    const float2 f = __half22float2(h[i][d]);
                    o[i][d] = o[i][d] * alpha[i] + (f.x + f.y);
                }
            }
        }
        __syncthreads(); // VP and PP reads must finish before the next tile.
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = 4 * w + i, t = t0 + row / G, j = row % G;
        if (t < T) {
            const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
            float * out = dst + (int64_t) t * d_t + (int64_t) (kvh * G + j) * d_h + 8 * lane;
            *(float4 *) out       = make_float4(o[i][0] * inv, o[i][1] * inv, o[i][2] * inv, o[i][3] * inv);
            *(float4 *) (out + 4) = make_float4(o[i][4] * inv, o[i][5] * inv, o[i][6] * inv, o[i][7] * inv);
        }
    }
#else
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 600
}

} // namespace
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FLASH_ATTN_AVAILABLE)

bool ggml_cuda_p60_fa_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FLASH_ATTN_AVAILABLE)
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_P60_FA_PREFILL");
        return e && strcmp(e, "1") == 0;
    }();
    if (!enabled || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL ||
            dst->src[4] != nullptr || dst->src[5] != nullptr || dst->src[3] == nullptr) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const int64_t T = Q->ne[1];
    if (max_bias != 0.0f || softcap != 0.0f || T <= 6 || T > INT_MAX - PQ ||
            K->ne[1] <= 0 || K->ne[1] > INT_MAX - PK || K->ne[2] <= 0 || K->ne[2] > 65535 ||
            Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D ||
            Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
            mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 ||
            Q->ne[2] != G * K->ne[2] || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1] ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1 ||
            mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[0] < K->ne[1] || mask->ne[1] < T ||
            dst->ne[0] != D || dst->ne[1] != Q->ne[2] || dst->ne[2] != T ||
            Q->nb[0] != sizeof(float) || Q->nb[1] % 8 != 0 || Q->nb[2] % 8 != 0 ||
            K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[1] % 16 != 0 || V->nb[2] % 16 != 0 ||
            (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 16 != 0 || (uintptr_t) Q->data % 8 != 0 ||
            dst->nb[0] != sizeof(float) || (uintptr_t) dst->data % 16 != 0 || dst->nb[1] % 16 != 0 || dst->nb[2] % 16 != 0 ||
            mask->nb[0] != sizeof(half) || mask->nb[1] % sizeof(half) != 0 || (uintptr_t) mask->data % sizeof(half) != 0) {
        return false;
    }

    prefill_params p = {};
    p.Q = (const float *) Q->data;
    p.q_t = Q->nb[1] / sizeof(float);
    p.q_h = Q->nb[2] / sizeof(float);
    p.K = (const half *) K->data;
    p.k_p = K->nb[1] / sizeof(half);
    p.k_h = K->nb[2] / sizeof(half);
    p.V = (const half *) V->data;
    p.v_p = V->nb[1] / sizeof(half);
    p.v_h = V->nb[2] / sizeof(half);
    p.mask = (const half *) mask->data;
    p.m_t = mask->nb[1] / sizeof(half);
    p.L = (int) K->ne[1];
    p.scale = scale;
    p60_fa_prefill_kernel<<<dim3((T + PQ - 1) / PQ, K->ne[2]), 256, 0, ctx.stream()>>>(
        p, (int) T, (float *) dst->data, dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FLASH_ATTN_AVAILABLE)
}
