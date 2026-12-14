// Gated DeltaNet kernels: prep (conv + SiLU + q/k L2 norm + gates), window (serial step over a slot's rows with the
// state in registers, then the gated RMS norm), commit (replay of the kept rows), chunk (prep fused into an in-place
// window, for prompts). One step function for all, built with --fmad=false and explicit __fmaf_rn / __ffma2_rn, so a
// row's bits never depend on the window or chunk it runs in (A2).
#include "src/kern/gdn/gdn.h"

namespace fp4::gdn {
namespace {

// Scan kernels (window, commit, chunk): 8 consumer warps hold the state of one value head and run the step; 4 producer
// warps fill a two-stage shared-memory pipeline of kTile rows with the step inputs and do the gated RMS norm of the
// finished rows. See README "Why the scan is built like this" for the measurements behind every number here.
constexpr int kTile = 8;                    // rows per pipeline stage
constexpr int kCons = 256;                  // consumer threads: 32 column quads x 8 row lanes
constexpr int kProd = 128;                  // producer threads
constexpr int kThreads = kCons + kProd;
constexpr int kBarFull = 1, kBarEmpty = 3, kBarProd = 5;   // named barriers (+ stage); 0 is __syncthreads
constexpr bool kEarly = true;               // load S before griddepcontrol.wait (README: measured)

enum Mode { kWindowMode, kCommitMode, kChunkMode };

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
// Two f32 to one bf16x2 word, round to nearest even (prod's pack_bf16); `lo` in the low half.
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
// The same pair as f16(bf16(v)) (dense_w4's NVFP4 out_proj input; prod.h prod_round_rows_bh), `lo` in the low half.
__device__ __forceinline__ uint32_t bh2(float lo, float hi) {
    const uint32_t b = bf16x2(lo, hi);
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(__uint_as_float(b & 0xFFFF0000u)), "f"(__uint_as_float(b << 16)));
    return d;
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
constexpr unsigned kRowsDone = 0x40000000u;   // = kern::kRowsDone (prod.h)
constexpr int kPublishRows = 64;              // progress words move in steps of 64 rows (the gated tiles take 128)
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

// 1 / (1 + e^-x) with the accurate expf (no fast math anywhere in this file).
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// 1 / d for d in [1, 2^126): the fast path of div.rn with a = 1 (MUFU.RCP, two Newton steps). Equal to
// __fdiv_rn(1, d) for every float of that range (checked exhaustively on this GPU, README "Sigmoids").
__device__ __forceinline__ float rcp_in_range(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    float e = __fmaf_rn(-d, r, 1.f);
    r = __fmaf_rn(r, e, r);
    e = __fmaf_rn(-d, r, 1.f);
    return __fmaf_rn(r, e, r);
}
// sigm of N values, same bits. __fdiv_rn branches to a slow path per call, and every branch ends a block the
// scheduler cannot overlap: N sigmoids in a row ran as N serial latency chains. Here they run branch-free, and one
// branch per batch takes the exact division for the rare d >= 2^126 (x < -87) or NaN.
template <int N>
__device__ __forceinline__ void sigm_n(const float (&x)[N], float (&y)[N]) {
    float d[N];
    bool ok = true;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        d[i] = __fadd_rn(1.f, expf(-x[i]));
        ok &= d[i] < 0x1p126f;
        y[i] = rcp_in_range(d[i]);
    }
    if (!ok) {
#pragma unroll
        for (int i = 0; i < N; ++i) y[i] = __fdiv_rn(1.f, d[i]);
    }
}

// SiLU of N values (MiniCPM's gated output norm, gdn.h silu_gate): x * sigmoid(x), same branch-free form.
template <int N>
__device__ __forceinline__ void silu_n(const float (&x)[N], float (&y)[N]) {
    float g[N];
    sigm_n(x, g);
#pragma unroll
    for (int i = 0; i < N; ++i) y[i] = __fmul_rn(x[i], g[i]);
}

// ---------------------------------------------------------------------------------------------------------------
// Per-row input math (spec 02 steps 2-7), shared by prep and the chunk producers so both give the same bits.
// A warp owns one 128-channel group, lane l the channels c0 = 128 g + 4 l .. + 3.

__device__ __forceinline__ void load_conv(const uint16_t* conv, int c0, float (&cw)[4][kTaps]) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(conv + (size_t)c0 * kTaps);
    const uint4 w1 = *reinterpret_cast<const uint4*>(conv + (size_t)c0 * kTaps + 8);
    const uint32_t u[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int t = 0; t < kTaps; ++t) {
            const uint32_t word = u[(e * kTaps + t) >> 1];
            cw[e][t] = bf16f((uint16_t)(((e * kTaps + t) & 1) ? word >> 16 : word & 0xffffu));
        }
}

// Conv of N consecutive rows, taps oldest to newest, then SiLU: row r uses (x[r - 3], .., x[r]) with x[-3..-1] =
// h[0..2]. All N rows at once, so their sigmoids and shuffle trees overlap.
template <int N>
__device__ __forceinline__ void conv_silu_n(const float (&cw)[4][kTaps], const float4 (&h)[3], const float4 (&x)[N],
                                            float (&y)[N][4]) {
    float u[N * 4], sg[N * 4];
#pragma unroll
    for (int r = 0; r < N; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float xs[kTaps];
#pragma unroll
            for (int t = 0; t < kTaps; ++t) {
                const int i = r + t - (kTaps - 1);
                xs[t] = i < 0 ? (&h[i + 3].x)[e] : (&x[i].x)[e];
            }
            float a = __fmul_rn(cw[e][0], xs[0]);
            a = __fmaf_rn(cw[e][1], xs[1], a);
            a = __fmaf_rn(cw[e][2], xs[2], a);
            u[4 * r + e] = __fmaf_rn(cw[e][3], xs[3], a);
        }
    sigm_n(u, sg);
#pragma unroll
    for (int r = 0; r < N; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) y[r][e] = __fmul_rn(u[4 * r + e], sg[4 * r + e]);
}

// rsqrt(sum of squares + eps) of a 128-channel group per row (fixed shuffle tree over the warp), N rows interleaved.
template <int N>
__device__ __forceinline__ void l2_inv_n(const float (&y)[N][4], float (&inv)[N]) {
    float ss[N];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        ss[r] = __fmul_rn(y[r][0], y[r][0]);
        ss[r] = __fmaf_rn(y[r][1], y[r][1], ss[r]);
        ss[r] = __fmaf_rn(y[r][2], y[r][2], ss[r]);
        ss[r] = __fmaf_rn(y[r][3], y[r][3], ss[r]);
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1)
#pragma unroll
        for (int r = 0; r < N; ++r) ss[r] = __fadd_rn(ss[r], __shfl_xor_sync(0xffffffffu, ss[r], o));
#pragma unroll
    for (int r = 0; r < N; ++r) inv[r] = rsqrtf(__fadd_rn(ss[r], 1e-6f));
}
__device__ __forceinline__ float4 q_scaled(const float (&y)[4], float inv) {
    const float sc = 0.08838834764831845f;   // 128^-0.5
    return make_float4(__fmul_rn(__fmul_rn(y[0], inv), sc), __fmul_rn(__fmul_rn(y[1], inv), sc),
                       __fmul_rn(__fmul_rn(y[2], inv), sc), __fmul_rn(__fmul_rn(y[3], inv), sc));
}
__device__ __forceinline__ float4 k_normed(const float (&y)[4], float inv) {
    return make_float4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv), __fmul_rn(y[3], inv));
}
// Gates of one head (spec 02 step 5).
__device__ __forceinline__ void gates(float b, float a, float dt_bias, float a_log, float& dec, float& beta) {
    const float w = __fadd_rn(a, dt_bias);
    const float sp = w > 20.f ? w : log1pf(expf(w));                  // never log(1 + exp(w)) (trap 10)
    const float gg = __fmul_rn(-expf(a_log), sp);
    dec = expf(gg);                                                   // never divided by (trap 11)
    beta = sigm(b);
}

// ---------------------------------------------------------------------------------------------------------------
// THE step (spec 02 step 8). Consumer warp w, lane = 4 rg + cq holds columns j = 4 Q + c (Q = 4 w + cq, c = 0..3) of
// one value head for the rows i = 4 (cc * 8 + rg) + e (cc, e = 0..3): s[4 cc + e] = S[i][4Q .. 4Q + 3].
//   decay S' = dec * S; read p = S'^T kn; delta d = (v - p) * beta; write S = S' + kn d; output o = S^T qs (new S).
// Summation order (part of the arithmetic; the CPU twin in tests/kern/gdn copies it): per lane and column four
// accumulators, accumulator e over its rows in ascending cc, combined (a0 + a1) + (a2 + a3); then the 8 row lanes
// rg of a column by the tree ((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7)), done as a reduce-scatter (each
// lane ends with one column, cs = 2 bit2(rg) + bit1(rg)); IEEE addition is commutative, so every lane that computes
// a node gets the same bits. Four columns per thread let one kn / qs register feed four FMAs in a row (the operand
// reuse cache: register reads, not FMA slots, limit this loop, README).
__device__ __forceinline__ int s_row(int n, int rg) { return 4 * ((n >> 2) * 8 + rg) + (n & 3); }

// Reduce-scatter of x[0..3] over the 8 row lanes (lane bits 2..4): returns the column cs = 2 bit2(rg) + bit1(rg).
__device__ __forceinline__ float col_reduce(const float (&x)[4], int rg) {
    const bool hi = (rg >> 2) & 1, mid = (rg >> 1) & 1;
    const float r0 = __shfl_xor_sync(0xffffffffu, hi ? x[0] : x[2], 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? x[1] : x[3], 16);
    const float y0 = __fadd_rn(hi ? x[2] : x[0], r0), y1 = __fadd_rn(hi ? x[3] : x[1], r1);
    const float z = __fadd_rn(mid ? y1 : y0, __shfl_xor_sync(0xffffffffu, mid ? y0 : y1, 8));
    return __fadd_rn(z, __shfl_xor_sync(0xffffffffu, z, 4));
}
__device__ __forceinline__ float lane_sum(const float (&a)[4]) { return __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])); }
__device__ __forceinline__ float& comp(float4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

// v: v[4Q .. 4Q + 3] of the row (smem). Returns o of column cs (OUT), valid on every lane.
template <bool OUT>
__device__ __forceinline__ float step(float4 (&s)[16], const float4* kn4, const float4* qs4, const float* v, float dec,
                                      float beta, int rg, int cq) {
    float4 k[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) k[cc] = kn4[cc * 8 + rg];
    float acc[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float& x = comp(s[cc * 4 + e], c);
                x = __fmul_rn(x, dec);
                acc[c][e] = __fmaf_rn(x, kv, acc[c][e]);
            }
        }
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    const int cs = 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1);
    const float p = col_reduce(part, rg);
    const float d = __fmul_rn(__fsub_rn(v[cs], p), beta);
    float dc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) dc[c] = __shfl_sync(0xffffffffu, d, ((c >> 1) * 4 + (c & 1) * 2) * 4 + cq);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        float4 qq = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (OUT) qq = qs4[cc * 8 + rg];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e), qv = comp(qq, e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float& x = comp(s[cc * 4 + e], c);
                x = __fmaf_rn(kv, dc[c], x);
                if constexpr (OUT) acc[c][e] = __fmaf_rn(x, qv, acc[c][e]);
            }
        }
    }
    if constexpr (OUT) {
#pragma unroll
        for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
        return col_reduce(part, rg);
    } else {
        return 0.f;
    }
}

// The step of a leaf (README "Leaves"): the same operations in the same order as step<true>, but the decayed and the
// written state are temporaries, so s keeps the state the leaf started from. Same bits as step<true> would give.
__device__ __forceinline__ float step_leaf(const float4 (&s)[16], const float4* kn4, const float4* qs4, const float* v,
                                           float dec, float beta, int rg, int cq) {
    float4 k[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) k[cc] = kn4[cc * 8 + rg];
    float acc[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 sv = s[cc * 4 + e];
                acc[c][e] = __fmaf_rn(__fmul_rn(comp(sv, c), dec), kv, acc[c][e]);
            }
        }
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    const int cs = 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1);
    const float p = col_reduce(part, rg);
    const float d = __fmul_rn(__fsub_rn(v[cs], p), beta);
    float dc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) dc[c] = __shfl_sync(0xffffffffu, d, ((c >> 1) * 4 + (c & 1) * 2) * 4 + cq);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        float4 qq = qs4[cc * 8 + rg];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e), qv = comp(qq, e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 sv = s[cc * 4 + e];
                const float x = __fmaf_rn(kv, dc[c], __fmul_rn(comp(sv, c), dec));
                acc[c][e] = __fmaf_rn(x, qv, acc[c][e]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    return col_reduce(part, rg);
}

__device__ __forceinline__ void load_s(float4 (&s)[16], const float* Sh, int Q, int rg) {
#pragma unroll
    for (int n = 0; n < 16; ++n) s[n] = *reinterpret_cast<const float4*>(Sh + (size_t)s_row(n, rg) * kDim + 4 * Q);
}
__device__ __forceinline__ void store_s(const float4 (&s)[16], float* Sh, int Q, int rg) {
#pragma unroll
    for (int n = 0; n < 16; ++n) *reinterpret_cast<float4*>(Sh + (size_t)s_row(n, rg) * kDim + 4 * Q) = s[n];
}

// hist <- the last three of (hist, m_0 .. m_{k-1}) for the channels c = c0 + tid, c0 + tid + nthreads, ... < c1.
// m_r is at m + (row0 + r) * ld: the staged copies (commit) or the product buffer itself (in-place window, chunk).
// The tree (README "Leaves"): the i-th row a scan steps through is slot row seq_row(i). Window: row 0, the leaves, then
// rows 1.. (a leaf needs the state after row 0); commit with take: row 0, then the taken leaf.
__device__ __forceinline__ int seq_row(int i, int nchain, int nleaf, int take) {
    if (take > 0) return i == 0 ? 0 : nchain + take - 1;
    return i == 0 || nleaf == 0 ? i : i <= nleaf ? nchain + i - 1 : i - nleaf;
}

// The lazy commit (README "Lazy commit"): staging buffer b of a layer, and the window row offset of a slot's i-th
// pending row (row 0, then row 1 or the taken leaf, then the chain).
__device__ __forceinline__ float* stage_of(const Layer& L, int b) { return b ? L.stage_b : L.stage; }
__device__ __forceinline__ int pend_off(int i, int palt) { return i == 1 ? palt : i; }

// hist <- the last three of (hist, p_0 .. p_{np-1}, o_0 .. o_{no-1}) for the channels of [c0, c1) this thread owns:
// p_i = the pending rows' staged m (pm + pend_off(i) * kRowFloats), o_i = the window's own rows in the product buffer
// (om + i * ld; in-place slots only).
__device__ __forceinline__ void hist_shift_lazy(float* hist, const float* pm, int palt, int np, const float* om, size_t ld,
                                                int no, int c0, int c1, int tid, int nthreads) {
    const int k = np + no;
    if (k <= 0) return;
    for (int c = c0 + tid; c < c1; c += nthreads) {
        const float h0 = hist[c], h1 = hist[kQkv + c], h2 = hist[2 * kQkv + c];
        float nw[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i, j = x - 3;   // index into (hist0, hist1, hist2, p_0, .., o_0, ..)
            nw[i] = x == 0 ? h0 : x == 1 ? h1 : x == 2 ? h2
                    : j < np ? pm[(size_t)pend_off(j, palt) * kRowFloats + c] : om[(size_t)(j - np) * ld + c];
        }
        hist[c] = nw[0];
        hist[kQkv + c] = nw[1];
        hist[2 * kQkv + c] = nw[2];
    }
}

// m_i (i-th kept row) is at m + (row0 + seq_row(i, nchain, 0, take)) * ld.
__device__ __forceinline__ void hist_shift(float* hist, const float* m, size_t ld, int row0, int k, int c0, int c1,
                                           int tid, int nthreads, int nchain = 0, int take = 0) {
    if (k <= 0) return;
    for (int c = c0 + tid; c < c1; c += nthreads) {
        const float h0 = hist[c], h1 = hist[kQkv + c], h2 = hist[2 * kQkv + c];
        float nw[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i;   // index into (hist0, hist1, hist2, m_0, m_1, ...)
            nw[i] = x == 0 ? h0 : x == 1 ? h1 : x == 2 ? h2 : m[(size_t)(row0 + seq_row(x - 3, nchain, 0, take)) * ld + c];
        }
        hist[c] = nw[0];
        hist[kQkv + c] = nw[1];
        hist[2 * kQkv + c] = nw[2];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// prep: grid (8, rows_cap), 256 threads. Warp w of CTA x owns the 128-channel group g = 8x + w (0..15 q, 16..31 k,
// 32..63 v); lane l the channels 128 g + 4 l .. + 3. CTA x = 0, warp 0 also computes the 32 gates (lane = head).
__global__ void __launch_bounds__(256) prep_kernel(Layer L) {
    pdl_trigger();
    const int row = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp, c0 = g * 128 + lane * 4;
    float cw[4][kTaps];   // weights first: they never change
    load_conv(L.w.conv, c0, cw);
    pdl_wait();
    int row0 = 0, pos = -1, state = 0, flags = 0, buf = 0, pkeep = 0, prow0 = 0, palt = 1;
    for (int k = 0; k < L.max_slots; ++k) {
        const Slot sl = L.slots[k];
        if (row >= sl.row0 && row < sl.row0 + sl.nrows) {
            row0 = sl.row0;
            pos = row - sl.row0;
            state = sl.state;
            flags = sl.flags;
            buf = sl.buf, pkeep = sl.pkeep, prow0 = sl.prow0, palt = sl.palt;
            if (pos >= sl.nrows - sl.nleaf) pos = 1;   // a leaf: the conv sees row 0 and the history before it
            break;
        }
    }
    if (pos < 0) return;   // padded row
    const float* hist = L.state_base + (size_t)state * L.state_stride + kStateS;
    // The history before the slot's rows: the last three of (hist, the pending rows' m), as the window will shift it.
    const float* pm = pkeep > 0 ? stage_of(L, buf ^ 1) + (size_t)prow0 * kRowFloats + kRowM : nullptr;
    float4 x[kTaps];       // x[t] = m of the token 3 - t before this one
#pragma unroll
    for (int t = 0; t < kTaps; ++t) {
        const int pr = pos - (kTaps - 1 - t);
        const int e = pkeep + 3 + pr;   // pr < 0: index into (hist0, hist1, hist2, p_0, ..)
        x[t] = pr >= 0  ? *reinterpret_cast<const float4*>(L.m + (size_t)(pr == pos ? row : row0 + pr) * L.ld_m + c0)
               : e < 3 ? *reinterpret_cast<const float4*>(hist + (size_t)e * kQkv + c0)
                       : *reinterpret_cast<const float4*>(pm + (size_t)pend_off(e - 3, palt) * kRowFloats + c0);
    }
    float* st = stage_of(L, buf) + (size_t)row * kRowFloats;
    // The commit needs the raw m for the history; an in-place slot shifts hist from L.m itself (no copy).
    if (!(flags & kInPlace)) *reinterpret_cast<float4*>(st + kRowM + c0) = x[kTaps - 1];
    float y[1][4], inv[1];
    conv_silu_n(cw, {x[0], x[1], x[2]}, {x[3]}, y);
    if (g < 32) l2_inv_n(y, inv);
    if (g < 16) {
        *reinterpret_cast<float4*>(L.qs + (size_t)row * (kKeyHeads * kDim) + c0) = q_scaled(y[0], inv[0]);
    } else if (g < 32) {
        *reinterpret_cast<float4*>(st + kRowKn + (c0 - 2048)) = k_normed(y[0], inv[0]);
    } else {
        *reinterpret_cast<float4*>(st + kRowV + (c0 - 4096)) = make_float4(y[0][0], y[0][1], y[0][2], y[0][3]);
    }
    if (blockIdx.x == 0 && warp == 0) {   // gates of head h = lane
        const int h = lane;
        gates(L.b[(size_t)row * L.ld_b + h], L.a[(size_t)row * L.ld_a + h], bf16f(L.w.dt_bias[h]),
              bf16f(L.w.a_log[h]), st[kRowDec + h], st[kRowBeta + h]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Scan kernel: grid (32 heads, max_slots), kThreads. Threads 0..255 consume (step), 256..383 produce (inputs, norm).
// Stage b of the pipeline holds kTile rows; FULL[b] (producers arrive, consumers sync) and EMPTY[b] (the other way)
// hand it back and forth. Per tile t (stage b = t & 1):
//   producers: [t >= 2] sync EMPTY[b]; norm of tile t - 2 from o[b], z[b]; sync PROD; fill tile t; arrive FULL[b]
//   consumers: sync FULL[b]; step for the tile's rows, o -> o[b]; arrive EMPTY[b]
struct Smem {
    float kn[2][kTile][kDim];
    float qs[2][kTile][kDim];
    float v[2][kTile][kDim];
    float z[2][kTile][kDim];
    float o[2][kTile][kDim];
    float dec[2][kTile], beta[2][kTile];
    float nw[kDim];
};

// Gated RMS norm (spec 02 step 9) of rows r0 and r0 + 4 of stage b by one warp (both at once, so their shuffle trees
// and sigmoids overlap; the second only if r0 + 4 < pn). Lane l owns j = 4l..4l+3; eps on the mean.
__device__ __forceinline__ void norm_rows(const float (&o)[kTile][kDim], const float (&z)[kTile][kDim], const float* nw,
                                          int r0, int pn, size_t row_a, size_t row_b, const Layer& L, int h, int lane) {
    constexpr int N = 2, kStep = 4;
    const int jb = lane * 4;
    float ov[N][4], zv[N * 4], sg[N * 4], ss[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float4 o4 = *reinterpret_cast<const float4*>(&o[r0 + k * kStep][jb]);
        const float4 z4 = *reinterpret_cast<const float4*>(&z[r0 + k * kStep][jb]);
        ov[k][0] = o4.x, ov[k][1] = o4.y, ov[k][2] = o4.z, ov[k][3] = o4.w;
        zv[4 * k] = z4.x, zv[4 * k + 1] = z4.y, zv[4 * k + 2] = z4.z, zv[4 * k + 3] = z4.w;
        ss[k] = __fmul_rn(o4.x, o4.x);
        ss[k] = __fmaf_rn(o4.y, o4.y, ss[k]);
        ss[k] = __fmaf_rn(o4.z, o4.z, ss[k]);
        ss[k] = __fmaf_rn(o4.w, o4.w, ss[k]);
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1)
#pragma unroll
        for (int k = 0; k < N; ++k) ss[k] = __fadd_rn(ss[k], __shfl_xor_sync(0xffffffffu, ss[k], m));
    if (L.silu_gate) silu_n(zv, sg);   // MiniCPM's gated output norm (docs/minicpm/02)
    else sigm_n(zv, sg);               // Qwen4's: unchanged
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (r0 + k * kStep >= pn) break;
        const size_t rw = k ? row_b : row_a;
        if (L.o_debug)
            *reinterpret_cast<float4*>(L.o_debug + rw * kValue + h * kDim + jb) =
                make_float4(ov[k][0], ov[k][1], ov[k][2], ov[k][3]);
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(ss[k], 1.f / 128.f), 1e-6f));
        float rv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) rv[e] = __fmul_rn(__fmul_rn(__fmul_rn(ov[k][e], inv), nw[jb + e]), sg[4 * k + e]);
        if (L.out16 && L.out16_h)   // NVFP4 out_proj: f16(bf16(r)), as prod_round_rows_bh makes it
            *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + h * kDim + jb) = make_uint2(bh2(rv[0], rv[1]), bh2(rv[2], rv[3]));
        else if (L.out16)   // the out_proj input as prod_round_rows makes it: RN to bf16 once, lo half = lower index
            *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + h * kDim + jb) = make_uint2(bf16x2(rv[0], rv[1]), bf16x2(rv[2], rv[3]));
        else
            *reinterpret_cast<float4*>(L.out + rw * L.ld_out + h * kDim + jb) = make_float4(rv[0], rv[1], rv[2], rv[3]);
    }
}

template <int MODE>
__global__ void __launch_bounds__(kThreads) scan_kernel(Layer L) {
    __shared__ __align__(16) Smem sm;
    pdl_trigger();
    const int h = blockIdx.x, kh = h >> 1, tid = threadIdx.x;
    const Slot* sp = L.slots + blockIdx.y;
    const int nrows = sp->nrows, row0 = sp->row0;   // host-written: legal before the wait
    const int nleaf = MODE == kChunkMode ? 0 : sp->nleaf, nchain = nrows - nleaf;
    // The lazy commit (window, README "Lazy commit"; host-written): the slot's pending rows, in the other buffer.
    const int pk = MODE == kWindowMode ? sp->pkeep : 0, buf = MODE == kChunkMode ? 0 : sp->buf;
    float* S = L.state_base + (size_t)sp->state * L.state_stride;
    float* Sh = S + (size_t)h * kDim * kDim;
    const bool consumer = tid < kCons;
    const int warp = tid >> 5, lane = tid & 31;
    const int rg = lane >> 2, cq = lane & 3, Q = warp * 4 + cq;   // consumers
    const int pw = warp - kCons / 32;                        // producer warp 0..3
    float4 s[16];
    // A 1-row commit is normally committed in place by the window: do not read 64 KB for nothing.
    const bool early = kEarly && (nrows > 0 || pk > 0) && (MODE != kCommitMode || nrows > 1);
    if (consumer && early) load_s(s, Sh, Q, rg);
    // Producer constants (chunk: conv weights of the warp's channel group).
    float cw[4][kTaps] = {};
    int c0 = 0;
    if constexpr (MODE == kChunkMode) {
        if (!consumer && pw < 3) {
            c0 = (pw == 0 ? kh * kDim : pw == 1 ? 2048 + kh * kDim : 4096 + h * kDim) + lane * 4;
            load_conv(L.w.conv, c0, cw);
        }
    }
    if constexpr (MODE != kCommitMode) {
        if (!consumer)
            for (int i = tid - kCons; i < kDim; i += kProd) sm.nw[i] = bf16f(L.w.norm[i]);
    }
    // Pending rows are replayed before the wait: their inputs and S come from earlier launches, and no kernel of this
    // launch touches this layer's S (window contract). The wait comes before the first own row.
    const bool pre = pk > 0;
    if (!pre) pdl_wait();
    unsigned* done = MODE == kChunkMode && L.done ? L.done + blockIdx.y * kHeads + h : nullptr;
    if (nrows <= 0 && !pre) {
        if (done && tid == 0) st_release(done, kRowsDone);
        return;
    }
    int n = nrows, take = 0;
    bool write_state = true;
    if constexpr (MODE == kCommitMode) {
        n = min(sp->keep, nrows);
        if ((sp->flags & kInPlace) || n <= 0) return;
        if (nleaf > 0) take = sp->take;   // the accept chose a leaf: row 0, then that leaf
    } else if constexpr (MODE == kWindowMode) {
        write_state = (sp->flags & kInPlace) != 0;   // host-written (read before the wait when rows are pending)
    }
    if (consumer && !early) load_s(s, Sh, Q, rg);
    float* hist = S + kStateS;
    const int pt = (pk + kTile - 1) / kTile;            // pending tiles, first (window)
    const int ntiles = pt + (n + kTile - 1) / kTile;    // then the own rows' tiles (none in a flush)

    if (consumer) {
        if constexpr (MODE == kChunkMode) cluster_arrive();
        if constexpr (MODE == kWindowMode) {
            for (int t = 0; t < pt; ++t) {
                const int b = t & 1, nt = min(kTile, pk - t * kTile);
                bar_sync(kBarFull + b, kThreads);
#pragma unroll
                for (int r = 0; r < kTile; ++r)
                    if (r < nt)
                        step<false>(s, reinterpret_cast<const float4*>(sm.kn[b][r]), nullptr, &sm.v[b][r][4 * Q],
                                    sm.dec[b][r], sm.beta[b][r], rg, cq);
                bar_arrive(kBarEmpty + b, kThreads);
            }
            if (pre) {
                if (!write_state) store_s(s, Sh, Q, rg);   // the committed state (an in-place slot stores at the end)
                pdl_wait();
            }
        }
        for (int t = pt; t < ntiles; ++t) {
            const int b = t & 1, tr = (t - pt) * kTile, nt = min(kTile, n - tr);
            bar_sync(kBarFull + b, kThreads);
            // Unrolled over the tile: the state stays in the same registers from row to row (a rolled loop costs
            // ~48 register moves per row, measured in the SASS).
#pragma unroll
            for (int r = 0; r < kTile; ++r) {
                if (r < nt) {
                    const float* v = &sm.v[b][r][4 * Q];
                    const float4* kn4 = reinterpret_cast<const float4*>(sm.kn[b][r]);
                    if constexpr (MODE == kCommitMode) {
                        step<false>(s, kn4, nullptr, v, sm.dec[b][r], sm.beta[b][r], rg, cq);
                    } else {
                        const float4* qs4 = reinterpret_cast<const float4*>(sm.qs[b][r]);
                        const int i = tr + r;   // a leaf (window rows 1..nleaf of the order): state unchanged
                        const float o = MODE == kWindowMode && i >= 1 && i <= nleaf
                                            ? step_leaf(s, kn4, qs4, v, sm.dec[b][r], sm.beta[b][r], rg, cq)
                                            : step<true>(s, kn4, qs4, v, sm.dec[b][r], sm.beta[b][r], rg, cq);
                        if (!(rg & 1)) sm.o[b][r][4 * Q + 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1)] = o;
                    }
                }
            }
            bar_arrive(kBarEmpty + b, kThreads);
        }
        if (write_state) store_s(s, Sh, Q, rg);
    } else {
        // Each producer warp streams one 128-float row segment per row (src, ld -> dst) and/or the two gate values of
        // the tile's rows (lane = row). Chunk warps 0..2 instead compute q, k, v from m (conv history in registers,
        // hh[0] oldest; read before the cluster arrive, so the sibling CTA shifts hist only after this CTA read it).
        const float* src = nullptr;
        size_t ld = 0;
        float* dst = nullptr;   // stage 0 row 0; stage b row r at dst + (b * kTile + r) * kDim
        const float *g0src = nullptr, *g1src = nullptr;   // gate inputs of row 0: b, a (chunk) or dec, beta
        float4 hh[3] = {};
        float dtb = 0.f, alog = 0.f;
        const float* st0 = stage_of(L, buf) + (size_t)row0 * kRowFloats;
        // pending rows (window): kn, v, dec and beta from the other buffer; no q, no z (nothing is output)
        const float *psrc = nullptr, *pg0 = nullptr, *pg1 = nullptr;
        float* pdst = nullptr;
        const int palt = pk > 0 ? sp->palt : 1;
        if constexpr (MODE == kChunkMode) {
            if (pw < 3) {
                src = L.m + (size_t)row0 * L.ld_m + c0 - lane * 4, ld = L.ld_m;
                dst = pw == 0 ? &sm.qs[0][0][0] : pw == 1 ? &sm.kn[0][0][0] : &sm.v[0][0][0];
#pragma unroll
                for (int i = 0; i < 3; ++i) hh[i] = *reinterpret_cast<const float4*>(hist + i * kQkv + c0);
            } else {
                src = L.z + (size_t)row0 * L.ld_z + h * kDim, ld = L.ld_z, dst = &sm.z[0][0][0];
                g0src = L.b + (size_t)row0 * L.ld_b + h, g1src = L.a + (size_t)row0 * L.ld_a + h;
                dtb = bf16f(L.w.dt_bias[h]);
                alog = bf16f(L.w.a_log[h]);
            }
            cluster_arrive();
        } else if constexpr (MODE == kWindowMode) {
            if (pw == 0) src = st0 + kRowKn + kh * kDim, ld = kRowFloats, dst = &sm.kn[0][0][0];
            else if (pw == 1)
                src = L.qs + (size_t)row0 * (kKeyHeads * kDim) + kh * kDim, ld = kKeyHeads * kDim, dst = &sm.qs[0][0][0];
            else if (pw == 2) src = st0 + kRowV + h * kDim, ld = kRowFloats, dst = &sm.v[0][0][0];
            else src = L.z + (size_t)row0 * L.ld_z + h * kDim, ld = L.ld_z, dst = &sm.z[0][0][0];
            if (pk > 0) {
                const float* pst = stage_of(L, buf ^ 1) + (size_t)sp->prow0 * kRowFloats;
                if (pw == 0) psrc = pst + kRowKn + kh * kDim, pdst = &sm.kn[0][0][0];
                else if (pw == 2) psrc = pst + kRowV + h * kDim, pdst = &sm.v[0][0][0];
                else if (pw == 3) pg0 = pst + kRowDec + h, pg1 = pst + kRowBeta + h;
            }
        } else {
            if (pw == 0) src = st0 + kRowKn + kh * kDim, ld = kRowFloats, dst = &sm.kn[0][0][0];
            else if (pw == 1) src = st0 + kRowV + h * kDim, ld = kRowFloats, dst = &sm.v[0][0][0];
        }
        if constexpr (MODE != kChunkMode) {
            if (pw == (MODE == kWindowMode ? 3 : 2)) g0src = st0 + kRowDec + h, g1src = st0 + kRowBeta + h;
        }
        // slot row of the i-th row of the order (identity without leaves)
        auto srow = [&](int i) { return MODE == kChunkMode ? i : seq_row(i, nchain, MODE == kWindowMode ? nleaf : 0, take); };
        const size_t gld0 = MODE == kChunkMode ? (size_t)L.ld_b : kRowFloats;
        const size_t gld1 = MODE == kChunkMode ? (size_t)L.ld_a : kRowFloats;
        for (int t = 0; t < ntiles + 2; ++t) {
            if (pre && t == pt) pdl_wait();   // own rows: written by prep and the products of this launch
            const bool pend = t < pt;
            const int b = t & 1, tr = pend ? t * kTile : (t - pt) * kTile, nt = min(kTile, (pend ? pk : n) - tr);
            // Loads of tile t first: their latency overlaps the wait for the consumers and the norm of tile t - 2.
            float4 x[kTile];
            float g0 = 0.f, g1 = 0.f;
            if (t < ntiles) {
                if (pend) {
                    if (psrc) {
#pragma unroll
                        for (int r = 0; r < kTile; ++r)
                            if (r < nt)
                                x[r] = *reinterpret_cast<const float4*>(psrc + (size_t)pend_off(tr + r, palt) * kRowFloats + lane * 4);
                    }
                    if (pg0 && lane < nt) {
                        const size_t o = (size_t)pend_off(tr + lane, palt) * kRowFloats;
                        g0 = pg0[o], g1 = pg1[o];
                    }
                } else {
                    if (src) {
#pragma unroll
                        for (int r = 0; r < kTile; ++r)
                            if (r < nt) x[r] = *reinterpret_cast<const float4*>(src + (size_t)srow(tr + r) * ld + lane * 4);
                    }
                    if (g0src && lane < nt) g0 = g0src[(size_t)srow(tr + lane) * gld0], g1 = g1src[(size_t)srow(tr + lane) * gld1];
                }
            }
            if (t >= 2) {
                bar_sync(kBarEmpty + b, kThreads);
                if constexpr (MODE != kCommitMode) {
                    if (t - 2 >= pt) {   // pending tiles have no output
                        const int pr = (t - 2 - pt) * kTile, pn = min(kTile, n - pr);
                        static_assert(kProd / 32 == 4 && kTile == 8, "norm_rows: warp pw takes rows pw and pw + 4");
                        if (pw < pn)
                            norm_rows(sm.o[b], sm.z[b], sm.nw, pw, pn, (size_t)(row0 + srow(pr + pw)),
                                      (size_t)(row0 + srow(min(pr + pw + 4, n - 1))), L, h, lane);
                        bar_sync(kBarProd, kProd);   // o[b], z[b] read by every producer warp before the refill
                        // rows up to pr + pn have their r (every producer warp's stores are before the barrier):
                        // published every kPublishRows rows and at the end, by the gate warp (the lightest one)
                        if (MODE == kChunkMode && done && tid == kCons + 96 &&
                            ((pr + pn) % kPublishRows == 0 || t - 1 == ntiles))
                            st_release(done, t - 1 == ntiles ? kRowsDone : (unsigned)(row0 + pr + pn));
                    }
                }
            }
            if (t >= ntiles) continue;
            if (pend) {
                if (pdst) {
                    float* d = pdst + (size_t)b * kTile * kDim + lane * 4;
#pragma unroll
                    for (int r = 0; r < kTile; ++r)
                        if (r < nt) *reinterpret_cast<float4*>(d + r * kDim) = x[r];
                }
                if (pg0 && lane < nt) sm.dec[b][lane] = g0, sm.beta[b][lane] = g1;
                bar_arrive(kBarFull + b, kThreads);
                continue;
            }
            float* d = dst ? dst + (size_t)b * kTile * kDim + lane * 4 : nullptr;
            if (MODE == kChunkMode && pw < 3) {
                // All rows of the tile at once (rows >= nt compute garbage that is never stored; only the last tile
                // has them, and no history is needed after it).
                float y[kTile][4], inv[kTile];
                conv_silu_n(cw, hh, x, y);
                if (pw < 2) l2_inv_n(y, inv);
#pragma unroll
                for (int r = 0; r < kTile; ++r) {
                    if (r < nt) {
                        const float4 o4 = pw == 0   ? q_scaled(y[r], inv[r])
                                          : pw == 1 ? k_normed(y[r], inv[r])
                                                    : make_float4(y[r][0], y[r][1], y[r][2], y[r][3]);
                        *reinterpret_cast<float4*>(d + r * kDim) = o4;
                    }
                }
                hh[0] = x[kTile - 3], hh[1] = x[kTile - 2], hh[2] = x[kTile - 1];
            } else if (dst) {
#pragma unroll
                for (int r = 0; r < kTile; ++r)
                    if (r < nt) *reinterpret_cast<float4*>(d + r * kDim) = x[r];
            }
            if (g0src && lane < nt) {
                if constexpr (MODE == kChunkMode) gates(g0, g1, dtb, alog, sm.dec[b][lane], sm.beta[b][lane]);
                else sm.dec[b][lane] = g0, sm.beta[b][lane] = g1;
            }
            bar_arrive(kBarFull + b, kThreads);
        }
    }
    if constexpr (MODE == kWindowMode) {
        // hist <- (hist, pending rows' m, and for an in-place slot its own rows' m from the product buffer). After the
        // wait: prep of this launch has read hist and the pending m.
        if (pk > 0 || write_state) {
            const float* pm = pk > 0 ? stage_of(L, buf ^ 1) + (size_t)sp->prow0 * kRowFloats + kRowM : nullptr;
            hist_shift_lazy(hist, pm, pk > 0 ? sp->palt : 1, pk, L.m + (size_t)row0 * L.ld_m, L.ld_m, write_state ? n : 0,
                            h * (kQkv / kHeads), (h + 1) * (kQkv / kHeads), tid, kThreads);
        }
        return;
    }
    if (!write_state) return;
    if constexpr (MODE == kChunkMode) {
        // Both CTAs of the cluster (the two value heads of key head kh) have read their hist: shift the channels only
        // this CTA owns, v of head h and q (h even) or k (h odd) of key head kh.
        cluster_wait();
        hist_shift(hist, L.m, L.ld_m, row0, n, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
        const int cq = (h & 1) ? 2048 + kh * kDim : kh * kDim;
        hist_shift(hist, L.m, L.ld_m, row0, n, cq, cq + kDim, tid, kThreads);
    } else {
        hist_shift(hist, stage_of(L, buf) + kRowM, kRowFloats, row0, n, h * (kQkv / kHeads), (h + 1) * (kQkv / kHeads),
                   tid, kThreads, nchain, take);
    }
}

cudaError_t launch(const void* f, dim3 grid, dim3 block, const Layer& L, cudaStream_t s, bool pdl, int cluster = 1) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = s;
    cudaLaunchAttribute at[2];
    int na = 0;
    if (pdl) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    if (cluster > 1) {
        at[na].id = cudaLaunchAttributeClusterDimension;
        at[na].val.clusterDim.x = cluster;
        at[na].val.clusterDim.y = 1;
        at[na].val.clusterDim.z = 1;
        ++na;
    }
    cfg.attrs = na ? at : nullptr;
    cfg.numAttrs = na;
    Layer copy = L;
    void* args[] = {&copy};
    return cudaLaunchKernelExC(&cfg, f, args);
}

}   // namespace

cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    return launch((const void*)prep_kernel, dim3(8, rows_cap), dim3(256), L, s, pdl);
}

cudaError_t window(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kWindowMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl);
}

cudaError_t commit(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kCommitMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl);
}

cudaError_t chunk(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kChunkMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl, 2);
}

int threads_per_column() { return 8; }

}   // namespace fp4::gdn
