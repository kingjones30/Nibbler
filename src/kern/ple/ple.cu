// ple.cu - gather and mix of layer 1's PLE block (spec 06), for windows (up to 32 rows) and prompt chunks (any number
// of rows). Arithmetic in f32 with explicit roundings (design A5: "f32"), fixed reduction orders, nothing that depends
// on the number of rows or on the path; README.md lists every step.
#include "src/kern/hc/device.cuh"
#include "src/kern/ple/ple.h"

namespace fp4::ple {
namespace {

using namespace fp4::kdev;

constexpr int kGatherThreads = kHeads * 8;    // 16 bytes per thread
constexpr int kMixThreads = 256;              // 8 values of one stream per thread
constexpr int kMixCtas = kMaxWindow * 4;      // CTA (row j, stream s) = (b / 4, b % 4), at most (grid barrier)

// What one launch of the mix kernel does: a window (N into the ring, grid barrier, conv) or one of the two halves of
// a prompt sub-chunk (no grid barrier: kRing writes N, kConv recomputes H, G, N with the same bits and reads the taps).
enum class MixMode : int { kWindow = 0, kRing = 1, kConv = 2 };

// ---- gather -------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kGatherThreads) gather_kernel(const Gather a, const int ncap) {
    __shared__ float lut[256];
    const int tid = threadIdx.x, j = blockIdx.x;
    pdl_trigger();
    // scale * E4M3(b), exact in f32 (an integer below 316 times a power of two). 0x7F / 0xFF are NaN.
    for (int b = tid; b < 256; b += kGatherThreads) {
        const int e = (b >> 3) & 15, m = b & 7;
        float v = e == 0 ? ldexpf((float)m, -9) : ldexpf((float)(8 + m), e - 10);
        if ((b & 0x7F) == 0x7F) v = __int_as_float(0x7fc00000);
        lut[b] = __fmul_rn((b & 0x80) ? -v : v, a.c.scale);
    }
    __syncthreads();
    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    if (j >= W) return;
    const Row r = a.rows[j];
    const int h = tid >> 3, part = tid & 7;
    // Spec 06 4.1: c2 = EOS when p1 is EOS; products below 2^63, XOR, remainder by the head's prime.
    // --ngram-ssd (a.staged): the host already hashed and assembled the rows; the address needs no hash.
    uint64_t g = 0;
    const uint8_t* src;
    if (a.staged) {
        src = a.staged + (size_t)j * 2048 + 128 * h;
    } else {
        const uint64_t x0 = (uint32_t)r.id, c1 = (uint32_t)r.prev1, c2 = r.prev1 == kEos ? (uint64_t)kEos : (uint32_t)r.prev2;
        uint64_t mixed = (x0 * a.c.m[0]) ^ (c1 * a.c.m[1]);
        if (h >= 8) mixed ^= c2 * a.c.m[2];
        g = mixed % a.c.P[h] + a.c.O[h];
        src = a.table + g * kRowBytes;
    }
    const uint4 v = *reinterpret_cast<const uint4*>(src + 16 * part);
    const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        o[2 * i] = pack_bf16(lut[wv[i] & 0xFF], lut[(wv[i] >> 8) & 0xFF]),
        o[2 * i + 1] = pack_bf16(lut[(wv[i] >> 16) & 0xFF], lut[wv[i] >> 24]);
    uint4* dst = reinterpret_cast<uint4*>(a.e + (size_t)j * kHidden + 128 * h + 16 * part);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    if (a.g && part == 0) a.g[j * kHeads + h] = (int32_t)g;
}

// ---- mix ----------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = ldcg4(p), b = ldcg4(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
__device__ __forceinline__ void gains8(const uint16_t* p, float (&v)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = __fadd_rn(1.0f, bf_lo(w[i])), v[2 * i + 1] = __fadd_rn(1.0f, bf_hi(w[i]));
}

// Sum over the CTA in a fixed order: xor tree in each warp, then the 8 warp sums in warp order (every thread does
// the same additions, so all hold the same bits).
template <int NV>
__device__ __forceinline__ void cta_sum(float (&v)[NV], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < NV; ++k) {
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v[k] = __fadd_rn(v[k], __shfl_xor_sync(0xffffffffu, v[k], o));
        if (lane == 0) red[warp * NV + k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        float s = red[k];
#pragma unroll
        for (int w = 1; w < kMixThreads / 32; ++w) s = __fadd_rn(s, red[w * NV + k]);
        v[k] = s;
    }
}

// Rows base .. base + gridDim.x / 4 - 1 of the call (base > 0 only for later sub-chunks of a prompt chunk).
__global__ void __launch_bounds__(kMixThreads, 2) mix_kernel(const Mix a, const int base, const int ncap, const MixMode mode) {
    __shared__ float red1[8 * 3], red2[8];
    const int tid = threadIdx.x, b = blockIdx.x, j = base + (b >> 2), s = b & 3;
    const int d0 = 8 * tid, c0 = s * kHidden + d0;   // this thread's 8 channels
    pdl_trigger();
    float gk[8], gq[8], gc[8];
    gains8(a.w.norm_key + c0, gk);
    gains8(a.w.norm_query + c0, gq);
    gains8(a.w.norm_conv + c0, gc);
    uint4 cw[4];   // conv taps of the 8 channels: channel c0 + i has taps 4 i .. 4 i + 3
#pragma unroll
    for (int i = 0; i < 4; ++i) cw[i] = __ldg(reinterpret_cast<const uint4*>(a.w.conv + (size_t)c0 * 4) + i);

    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    const bool on = j < W;
    float H[8], G[8], N[8];
    Row r{};
    if (on) {
        r = a.rows[j];
        float K[8], V[8];
        load8(a.R + (size_t)j * kWidth + c0, H);
        if (a.y) {
            float y[8];
            load8(a.y + (size_t)j * kHidden + d0, y);
            const float w = a.w_in[j * 4 + s];
#pragma unroll
            for (int i = 0; i < 8; ++i) H[i] = __fmaf_rn(w, y[i], H[i]);
        }
        load8(a.K + (size_t)j * kWidth + c0, K);
        load8(a.V + (size_t)j * kHidden + d0, V);
        // Steps 8-9 in one pass: sum K^2, sum H^2, sum (K gk)(H gq); the norm factors leave the sum.
        float v3[3] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v3[0] = __fmaf_rn(K[i], K[i], v3[0]);
            v3[1] = __fmaf_rn(H[i], H[i], v3[1]);
            v3[2] = __fmaf_rn(__fmul_rn(K[i], gk[i]), __fmul_rn(H[i], gq[i]), v3[2]);
        }
        cta_sum(v3, red1);
        const float rk = __frsqrt_rn(__fadd_rn(__fmul_rn(v3[0], 1.0f / kHidden), 1e-6f));
        const float rq = __frsqrt_rn(__fadd_rn(__fmul_rn(v3[1], 1.0f / kHidden), 1e-6f));
        const float z = __fdiv_rn(__fmul_rn(__fmul_rn(v3[2], rk), rq), 45.254833995939045f);
        // Step 10: sign(z) sqrt(max(|z|, 1e-6)), 0 for z = 0; step 11: sg = sigmoid(u), G = sg V.
        const float u = z == 0.f ? 0.f : copysignf(__fsqrt_rn(fmaxf(fabsf(z), 1e-6f)), z);
        const float sg = sigmoid(u);
        float v1[1] = {0.f};
#pragma unroll
        for (int i = 0; i < 8; ++i) G[i] = __fmul_rn(sg, V[i]), v1[0] = __fmaf_rn(G[i], G[i], v1[0]);
        cta_sum(v1, red2);
        const float rg = __frsqrt_rn(__fadd_rn(__fmul_rn(v1[0], 1.0f / kHidden), 1e-6f));
#pragma unroll
        for (int i = 0; i < 8; ++i) N[i] = __fmul_rn(__fmul_rn(G[i], rg), gc[i]);
        if (mode != MixMode::kConv) {
            float* dst = a.ring + ((size_t)r.slot * a.ring_rows + r.pos % a.ring_rows) * kWidth + c0;
            reinterpret_cast<float4*>(dst)[0] = make_float4(N[0], N[1], N[2], N[3]);
            reinterpret_cast<float4*>(dst)[1] = make_float4(N[4], N[5], N[6], N[7]);
        }
    }
    if (mode == MixMode::kRing) return;
    // Every N of this pass is in the ring before any row reads its taps (rows of the same window 3, 6, 9 back); for
    // a prompt sub-chunk the kRing launch before this one wrote them.
    if (mode == MixMode::kWindow) grid_sync(static_cast<unsigned*>(a.work));
    if (!on) return;
    // Step 13: A = w0 N(t-9) + w1 N(t-6) + w2 N(t-3) + w3 N(t), summed from the oldest tap; positions < 0 are 0.
    float A[8];
    const uint32_t* cwu = reinterpret_cast<const uint32_t*>(cw);
#pragma unroll
    for (int i = 0; i < 8; ++i) A[i] = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {   // tap k reads position pos - 3 (3 - k)
        const int q = r.pos - 3 * (3 - k);
        float Nq[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (q >= 0) load8(a.ring + ((size_t)r.slot * a.ring_rows + q % a.ring_rows) * kWidth + c0, Nq);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t wbits = cwu[(4 * i + k) >> 1];
            const float wk = (k & 1) ? bf_hi(wbits) : bf_lo(wbits);
            A[i] = k == 0 ? __fmul_rn(wk, Nq[i]) : __fmaf_rn(wk, Nq[i], A[i]);
        }
    }
    float out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float w3 = bf_hi(cwu[2 * i + 1]);
        A[i] = __fmaf_rn(w3, N[i], A[i]);
        out[i] = __fadd_rn(H[i], __fadd_rn(G[i], silu(A[i])));   // steps 14-15: H + (G + C)
    }
    float* Rp = a.R + (size_t)j * kWidth + c0;
    reinterpret_cast<float4*>(Rp)[0] = make_float4(out[0], out[1], out[2], out[3]);
    reinterpret_cast<float4*>(Rp)[1] = make_float4(out[4], out[5], out[6], out[7]);
}


template <class K, class... A>
cudaError_t launch(K kernel, int grid, int threads, cudaStream_t stream, bool pdl, A... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace

cudaError_t gather_rows(const Gather& a, int ncap, cudaStream_t stream, bool pdl) {
    if (ncap < 1) return cudaErrorInvalidValue;
    return launch(gather_kernel, ncap, kGatherThreads, stream, pdl, a, ncap);
}
cudaError_t gather(const Gather& a, cudaStream_t stream, bool pdl) { return gather_rows(a, kMaxRows, stream, pdl); }

size_t workspace_bytes() { return 128; }

cudaError_t setup() {
    int per_sm = 0, sms = 0, dev = 0;
    cudaError_t e;
    if ((e = cudaGetDevice(&dev)) != cudaSuccess) return e;
    if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mix_kernel, kMixThreads, 0)) != cudaSuccess) return e;
    if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return e;
    return per_sm * sms >= kMixCtas ? cudaSuccess : cudaErrorCooperativeLaunchTooLarge;
}

cudaError_t mix_rows(const Mix& a, int ncap, cudaStream_t stream, bool pdl) {
    if (ncap < 1) return cudaErrorInvalidValue;
    if (ncap <= kMaxWindow) return launch(mix_kernel, 4 * ncap, kMixThreads, stream, pdl, a, 0, ncap, MixMode::kWindow);
    // Prompt chunk: sub-chunks of ring_rows - 9 rows, so that the taps of a sub-chunk (9 positions back) and its own
    // rows never share a ring row.
    const int sub = a.ring_rows - 9;
    if (sub < 1) return cudaErrorInvalidValue;
    cudaError_t e;
    for (int base = 0; base < ncap; base += sub) {
        const int n = ncap - base < sub ? ncap - base : sub;
        if ((e = launch(mix_kernel, 4 * n, kMixThreads, stream, pdl, a, base, ncap, MixMode::kRing)) != cudaSuccess) return e;
        if ((e = launch(mix_kernel, 4 * n, kMixThreads, stream, pdl, a, base, ncap, MixMode::kConv)) != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t mix(const Mix& a, cudaStream_t stream, bool pdl) { return mix_rows(a, kMaxRows, stream, pdl); }

}  // namespace fp4::ple
