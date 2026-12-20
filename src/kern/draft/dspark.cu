// dspark.cu - the DSpark drafter's kernels (docs/minicpm/05): commit, block of 15 rows through 5 plain Qwen3
// layers, the head, the Markov walk and the confidence cut. Every product goes through src/kern/prod (canonical
// K-plan, design A1); the kernels here are the small per-row steps between them. Drafts only: their arithmetic
// is judged by acceptance, never by output bits.
#include "src/kern/draft/dspark.h"

#include "src/kern/prod/prod_core.cuh"

#include <cmath>

namespace fp4::kern {
namespace {

using prodcore::launch;
using ptx::pdl_trigger;
using ptx::pdl_wait;

constexpr int N = kDsHidden, B = kDsBlock, D = kDsHeadDim, RC = kDsRingCells;
constexpr float kEps = 1e-6f;

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(static_cast<unsigned>(b) << 16); }
__device__ __forceinline__ uint16_t bf16_rn(float x) {
    unsigned u = __float_as_uint(x);
    const unsigned lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

// One block per row: y = rms(x; w) * w (plain RMS norm, the weight as stored).
__global__ void __launch_bounds__(256) rms_kernel(const float* x, const uint16_t* w, float* y, int width,
                                                  const int* n_live, int ncap) {
    pdl_trigger();
    const int r = blockIdx.x;
    if (n_live && r >= *n_live) return;
    if (r >= ncap) return;
    pdl_wait();
    __shared__ float red[8];
    const float* xr = x + static_cast<size_t>(r) * width;
    float ss = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) ss += xr[i] * xr[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int i = 0; i < 8; ++i) t += red[i];
        red[0] = rsqrtf(t / static_cast<float>(width) + kEps);
    }
    __syncthreads();
    const float inv = red[0];
    float* yr = y + static_cast<size_t>(r) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) yr[i] = xr[i] * inv * bf(w[i]);
}

__global__ void __launch_bounds__(256) embed_kernel(const DraftSlot* slots, const int* n_live, int ncap,
                                                    const uint16_t* embed, int mask, float* x) {
    pdl_trigger();
    const int r = blockIdx.x;   // slot * B + row
    const int s = r / B;
    if (n_live && s >= *n_live) return;
    if (s >= ncap) return;
    pdl_wait();
    const int tok = (r % B == 0) ? slots[s].anchor : mask;
    const uint16_t* row = embed + static_cast<size_t>(tok) * N;
    float* xr = x + static_cast<size_t>(r) * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) xr[i] = bf(row[i]);
}

// Per (row, head): RMS norm over D with the plain weight, then RoPE at the row's position (pairs (d, d + D/2)).
// src is [rows][heads * D]; grid rows * heads.
__global__ void __launch_bounds__(256) qk_rope_kernel(const float* src, const uint16_t* w, float* y,
                                                      const DraftSlot* slots, const int* n_live, int ncap,
                                                      int rows_per_slot, int heads) {
    pdl_trigger();
    const int rh = blockIdx.x;
    const int r = rh / heads, hd = rh % heads;
    const int s = r / rows_per_slot;
    if (n_live && s >= *n_live) return;
    if (s >= ncap) return;
    pdl_wait();
    __shared__ float red[8];
    const float* xr = src + static_cast<size_t>(r) * heads * D + hd * D;
    float ss = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int i = 0; i < 8; ++i) t += red[i];
        red[0] = rsqrtf(t / static_cast<float>(D) + kEps);
    }
    __syncthreads();
    const float inv = red[0];
    const float pos = static_cast<float>(slots[s].pos + (r % rows_per_slot));
    float* yr = y + static_cast<size_t>(r) * heads * D + hd * D;
    for (int d = threadIdx.x; d < D / 2; d += blockDim.x) {
        const float a = pos * powf(10000000.0f, -static_cast<float>(d) / (D / 2));
        const float c = cosf(a), sn = sinf(a);
        const float x0 = xr[d] * inv * bf(w[d]), x1 = xr[d + D / 2] * inv * bf(w[d + D / 2]);
        yr[d] = x0 * c - x1 * sn;
        yr[d + D / 2] = x1 * c + x0 * sn;
    }
}

__global__ void __launch_bounds__(256) add_kernel(float* x, const float* y, size_t n) {
    pdl_trigger();
    pdl_wait();
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += y[i];
}

__global__ void __launch_bounds__(256) silu_mul_kernel(const float* g, const float* u, float* hs, size_t n) {
    pdl_trigger();
    pdl_wait();
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float gv = g[i];
        hs[i] = gv / (1.0f + expf(-gv)) * u[i];
    }
}

// Attention of one (block row, query head): context cells (tag-checked, positions < p) plus every block row of
// the slot (non-causal). Block 256: scores first (cooperative over keys), then one output dim per thread.
__global__ void __launch_bounds__(256) attn_kernel(const float* Q, const float* Kb, const float* Vb,
                                                   const uint16_t* ring_kv, const int* ring_tag,
                                                   const DraftSlot* slots, const int* n_live, int ncap, int layer,
                                                   float* att) {
    pdl_trigger();
    const int rh = blockIdx.x;
    const int r = rh / kDsHeads, hd = rh % kDsHeads;
    const int s = r / B;
    if (n_live && s >= *n_live) return;
    if (s >= ncap) return;
    pdl_wait();
    const int g = hd / (kDsHeads / kDsKvHeads);
    const DraftSlot sl = slots[s];
    const int lo = max(sl.lo, sl.pos - (RC - 1));
    const int nctx = max(0, sl.pos - lo);
    const int nk = nctx + B;
    __shared__ float score[RC + B];
    const float* q = Q + static_cast<size_t>(r) * N + hd * D;
    const size_t ring_base = (static_cast<size_t>(sl.ring) * kDsLayers + layer) * RC;
    for (int base = 0; base < nk; base += blockDim.x) {
        const int key = base + static_cast<int>(threadIdx.x);
        if (key < nk) {
            float dot = 0;
            if (key < nctx) {
                const int t = lo + key, cell = t % RC;
                if (ring_tag[static_cast<size_t>(sl.ring) * RC + cell] == t) {
                    const uint16_t* krow = ring_kv + (ring_base + cell) * (2 * kDsKvHeads * D) + g * D;
                    for (int d = 0; d < D; ++d) dot += q[d] * bf(krow[d]);
                } else {
                    dot = -1e30f;
                    score[key] = dot;
                    continue;
                }
            } else {
                const float* krow = Kb + static_cast<size_t>(s * B + (key - nctx)) * (kDsKvHeads * D) + g * D;
                for (int d = 0; d < D; ++d) dot += q[d] * krow[d];
            }
            score[key] = dot * (1.0f / 16.0f);   // 1 / sqrt(256)
        }
        __syncthreads();
    }
    __shared__ float red[8];
    float mx = -1e30f;
    for (int key = static_cast<int>(threadIdx.x); key < nk; key += blockDim.x) mx = fmaxf(mx, score[key]);
    mx = warp_max(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = -1e30f;
        for (int j = 0; j < 8; ++j) t = fmaxf(t, red[j]);
        red[0] = t;
    }
    __syncthreads();
    mx = red[0];
    float sum = 0;
    for (int key = static_cast<int>(threadIdx.x); key < nk; key += blockDim.x) {
        score[key] = expf(score[key] - mx);
        sum += score[key];
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int j = 0; j < 8; ++j) t += red[j];
        red[0] = t;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];
    const int d = static_cast<int>(threadIdx.x);
    float acc = 0;
    if (d < D) {
        for (int key = 0; key < nk; ++key) {
            const float wgt = score[key] * inv;
            if (wgt == 0.0f) continue;
            if (key < nctx) {
                const int t = lo + key, cell = t % RC;
                const uint16_t* vrow = ring_kv + (ring_base + cell) * (2 * kDsKvHeads * D) + kDsKvHeads * D + g * D;
                acc += wgt * bf(vrow[d]);
            } else {
                acc += wgt * Vb[(static_cast<size_t>(s * B + (key - nctx))) * (kDsKvHeads * D) + g * D + d];
            }
        }
    }
    att[static_cast<size_t>(r) * N + hd * D + d] = acc;
}

// Commit store of one layer: k_norm + RoPE of the k rows, then the K and V cells of every row (layer 0 also
// writes the tag). Grid (rows, kv head); only rows whose position is below ring_end land (null: all).
__global__ void __launch_bounds__(256) commit_store_kernel(const float* kraw, const float* vraw,
                                                           const uint16_t* k_norm,
                                                           const DraftCommitRow* rows, const int* n_live, int ncap,
                                                           const int* ring_end, uint16_t* ring_kv, int* ring_tag,
                                                           int layer) {
    pdl_trigger();
    const int rh = blockIdx.x;
    const int r = rh / kDsKvHeads, g = rh % kDsKvHeads;
    if (n_live && r >= *n_live) return;
    if (r >= ncap) return;
    pdl_wait();
    const DraftCommitRow row = rows[r];
    const bool land = !ring_end || row.pos < ring_end[row.ring];
    __shared__ float red[8];
    const float* xr = kraw + static_cast<size_t>(r) * (kDsKvHeads * D) + g * D;
    float ss = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int j = 0; j < 8; ++j) t += red[j];
        red[0] = rsqrtf(t / static_cast<float>(D) + kEps);
    }
    __syncthreads();
    if (!land) return;
    const float inv = red[0];
    const int cell = row.pos % RC;
    uint16_t* kcell = ring_kv + ((static_cast<size_t>(row.ring) * kDsLayers + layer) * RC + cell) * (2 * kDsKvHeads * D) + g * D;
    uint16_t* vcell = kcell + kDsKvHeads * D;
    const float pos = static_cast<float>(row.pos);
    const float* vr = vraw + static_cast<size_t>(r) * (kDsKvHeads * D) + g * D;
    for (int d = threadIdx.x; d < D / 2; d += blockDim.x) {
        const float a = pos * powf(10000000.0f, -static_cast<float>(d) / (D / 2));
        const float c = cosf(a), sn = sinf(a);
        const float x0 = xr[d] * inv * bf(k_norm[d]), x1 = xr[d + D / 2] * inv * bf(k_norm[d + D / 2]);
        kcell[d] = bf16_rn(x0 * c - x1 * sn);
        kcell[d + D / 2] = bf16_rn(x1 * c + x0 * sn);
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) vcell[d] = bf16_rn(vr[d]);
    if (layer == 0 && g == 0 && threadIdx.x == 0)
        ring_tag[static_cast<size_t>(row.ring) * RC + cell] = row.pos;
}

__global__ void __launch_bounds__(256) clear_kernel(int* tag, int ring, int count) {
    pdl_trigger();
    pdl_wait();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count * RC; i += gridDim.x * blockDim.x)
        if (ring < 0 || i / RC == ring) tag[i] = -1;
}

// The Markov walk's state: me[s] = W1[anchor] (f32 rows of the BF16 table).
__global__ void __launch_bounds__(256) walk_init_kernel(const DraftSlot* slots, const int* n_live, int ncap,
                                                        const uint16_t* w1, float* me) {
    pdl_trigger();
    const int s = blockIdx.x;
    if (n_live && s >= *n_live) return;
    if (s >= ncap) return;
    pdl_wait();
    const uint16_t* row = w1 + static_cast<size_t>(slots[s].anchor) * kDsRank;
    for (int i = threadIdx.x; i < kDsRank; i += blockDim.x) me[static_cast<size_t>(s) * kDsRank + i] = bf(row[i]);
}

// One walk step for every slot: argmax over vocab of logits[slot][step] + bias[slot], its confidence from
// [h; me] (me still of the previous token), then me = W1[draft]. Grid slots, block 256.
__global__ void __launch_bounds__(256) walk_step_kernel(const float* logits, const float* bias, const float* h,
                                                        const uint16_t* w1, const uint16_t* conf_w,
                                                        const uint16_t* conf_b, float* me, int step, int vocab,
                                                        int* drafts, float* conf) {
    pdl_trigger();
    const int s = blockIdx.x;
    pdl_wait();
    __shared__ float best_v[8];
    __shared__ int best_i[8];
    const float* lg = logits + (static_cast<size_t>(s) * B + step) * vocab;
    const float* bs = bias + static_cast<size_t>(s) * vocab;
    float bv = -1e30f;
    int bi = 0;
    for (int v = static_cast<int>(threadIdx.x); v < vocab; v += blockDim.x) {
        const float val = lg[v] + bs[v];
        if (val > bv) bv = val, bi = v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) best_v[threadIdx.x / 32] = bv, best_i[threadIdx.x / 32] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v0 = best_v[0];
        int i0 = best_i[0];
        for (int j = 1; j < 8; ++j)
            if (best_v[j] > v0 || (best_v[j] == v0 && best_i[j] < i0)) v0 = best_v[j], i0 = best_i[j];
        best_v[0] = v0, best_i[0] = i0;
    }
    __syncthreads();
    const int draft = best_i[0];
    // confidence: dot over [h (2048); me (256)] with the head's one row, plus its bias, then the sigmoid
    __shared__ float red[8];
    const float* hr = h + (static_cast<size_t>(s) * B + step) * N;
    const float* mer = me + static_cast<size_t>(s) * kDsRank;
    float dot = 0;
    for (int i = threadIdx.x; i < N + kDsRank; i += blockDim.x)
        dot += bf(conf_w[i]) * (i < N ? hr[i] : mer[i - N]);
    dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = dot;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int j = 0; j < 8; ++j) t += red[j];
        drafts[static_cast<size_t>(s) * B + step] = draft;
        conf[static_cast<size_t>(s) * B + step] = 1.0f / (1.0f + expf(-(t + bf(conf_b[0]))));
    }
    __syncthreads();
    const uint16_t* row = w1 + static_cast<size_t>(draft) * kDsRank;
    for (int i = threadIdx.x; i < kDsRank; i += blockDim.x) me[static_cast<size_t>(s) * kDsRank + i] = bf(row[i]);
}

// Live rows of a round pass: *out = rows_per_slot * (n_live ? min(ncap, *n_live) : ncap). The products and the
// RMS norms gate on rows, the block kernels on slots, so the round derives the row count on the device.
__global__ void __launch_bounds__(1) live_rows_kernel(const int* n_live, int ncap, int rows_per_slot, int* out) {
    pdl_trigger();
    pdl_wait();
    *out = rows_per_slot * (n_live ? min(ncap, *n_live) : ncap);
}

// count[s]: the longest prefix whose cumulative survival stays >= kDsConfCut, at least 1.
__global__ void __launch_bounds__(1) cut_kernel(const float* conf, int* count, int slots) {
    pdl_trigger();
    pdl_wait();
    for (int s = 0; s < slots; ++s) {
        float cum = 1.0f;
        int n = B;
        for (int i = 0; i < B; ++i) {
            cum *= conf[static_cast<size_t>(s) * B + i];
            if (cum < kDsConfCut) {
                n = i;
                break;
            }
        }
        count[s] = max(1, n);
    }
}

ProdMatrix bf16m(const uint16_t* w, int M, int K) {
    return ProdMatrix{WFmt::bf16, M, K, prod_chains(WFmt::bf16, M, K), w, nullptr, 1.0f};
}

size_t al(size_t x) { return (x + 255) & ~size_t(255); }

struct Layout {
    size_t x, xn, q, k, v, kb, att, gu, hs, h, logits, bias, me, x16, live, total;
    int rows = 0;   // max(15 * slots, kDsMaxCommit)
};

Layout layout(int slots) {
    Layout L{};
    L.rows = std::max(B * slots, kDsMaxCommit);
    const int R = L.rows;
    size_t o = 0;
    auto put = [&](size_t& f, size_t bytes) { f = o; o = al(o + bytes); };
    put(L.x, static_cast<size_t>(R) * N * 4);
    put(L.xn, static_cast<size_t>(R) * N * 4);
    put(L.q, static_cast<size_t>(R) * N * 4);
    put(L.k, static_cast<size_t>(R) * (kDsKvHeads * D) * 4);
    put(L.v, static_cast<size_t>(R) * (kDsKvHeads * D) * 4);
    put(L.kb, static_cast<size_t>(R) * (kDsKvHeads * D) * 4);
    put(L.att, static_cast<size_t>(R) * N * 4);
    put(L.gu, static_cast<size_t>(R) * kDsFF * 4);
    put(L.hs, static_cast<size_t>(R) * kDsFF * 4);
    put(L.h, static_cast<size_t>(R) * N * 4);
    put(L.logits, static_cast<size_t>(B * slots) * kDsVocab * 4);
    put(L.bias, static_cast<size_t>(slots) * kDsVocab * 4);
    put(L.me, static_cast<size_t>(slots) * kDsRank * 4);
    put(L.x16, static_cast<size_t>(R) * kDsFF * 2);
    put(L.live, 4);
    L.total = o;
    return L;
}

float* at(void* scratch, size_t off) { return reinterpret_cast<float*>(static_cast<char*>(scratch) + off); }

}  // namespace

DsModel dspark_model(const DsWeights& w) {
    DsModel m;
    m.w = w;
    m.fc = bf16m(w.fc, N, 5 * N);
    m.head = bf16m(w.lm_head, w.vocab, N);
    m.markov2 = bf16m(w.markov_w2, w.vocab, kDsRank);
    for (int l = 0; l < kDsLayers; ++l) {
        DsModel::Layer& y = m.layer[l];
        const DsLayerWeights& s = w.layer[l];
        y.q = bf16m(s.q_proj, N, N);
        y.k = bf16m(s.k_proj, kDsKvHeads * D, N);
        y.v = bf16m(s.v_proj, kDsKvHeads * D, N);
        y.o = bf16m(s.o_proj, N, N);
        y.gate = bf16m(s.gate_proj, kDsFF, N);
        y.up = bf16m(s.up_proj, kDsFF, N);
        y.down = bf16m(s.down_proj, N, kDsFF);
    }
    for (int d = 0; d < D / 2; ++d) m.theta[d] = static_cast<float>(std::pow(1e7, -static_cast<double>(d) / (D / 2)));
    return m;
}

size_t dspark_scratch_bytes(int slots) { return layout(slots).total; }

cudaError_t dspark_rings_clear(const DraftRings& rings, int ring, cudaStream_t stream) {
    if (!rings.kv || !rings.tag) return cudaErrorInvalidValue;
    const int n = rings.count * RC;
    return launch(clear_kernel, (n + 255) / 256, 256, 0, stream, true, rings.tag, ring, rings.count);
}

cudaError_t dspark_commit(const DsModel& m, const DraftRings& rings, const float* taps, int ldt,
                          const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end,
                          void* scratch, cudaStream_t stream, bool pdl) {
    const Layout L = layout(m.scratch_slots);
    if (ncap < 1 || ncap > kDsMaxCommit || ncap > L.rows) return cudaErrorInvalidValue;
    float* e = at(scratch, L.x);
    float* c = at(scratch, L.xn);
    float* kraw = at(scratch, L.k);
    float* vraw = at(scratch, L.v);
    cudaError_t r;
    if ((r = prod(m.fc, XFmt::f32, taps, ldt, e, N, ncap, n_live, stream, pdl)) != cudaSuccess) return r;
    if ((r = launch(rms_kernel, ncap, 256, 0, stream, pdl, e, m.w.hidden_norm, c, N, n_live, ncap)) != cudaSuccess)
        return r;
    for (int l = 0; l < kDsLayers; ++l) {
        if ((r = prod(m.layer[l].k, XFmt::f32, c, N, kraw, kDsKvHeads * D, ncap, n_live, stream, pdl)) != cudaSuccess)
            return r;
        if ((r = prod(m.layer[l].v, XFmt::f32, c, N, vraw, kDsKvHeads * D, ncap, n_live, stream, pdl)) != cudaSuccess)
            return r;
        if ((r = launch(commit_store_kernel, ncap * kDsKvHeads, 256, 0, stream, pdl, kraw, vraw,
                        m.w.layer[l].k_norm, rows, n_live, ncap, ring_end, rings.kv, rings.tag, l)) !=
            cudaSuccess)
            return r;
    }
    return cudaSuccess;
}

cudaError_t dspark_round(const DsModel& m, const DraftRings& rings, const DraftSlot* slots, int ncap,
                         const int* n_live, const DsOut& out, void* scratch, cudaStream_t stream, bool pdl) {
    const Layout L = layout(m.scratch_slots);
    if (ncap < 1 || ncap > m.scratch_slots) return cudaErrorInvalidValue;
    const int rows = B * ncap;
    float* x = at(scratch, L.x);
    float* xn = at(scratch, L.xn);
    float* q = at(scratch, L.q);
    float* k = at(scratch, L.k);
    float* v = at(scratch, L.v);
    float* kb = at(scratch, L.kb);
    float* att = at(scratch, L.att);
    float* gu = at(scratch, L.gu);
    float* hs = at(scratch, L.hs);
    float* h = at(scratch, L.h);
    float* logits = at(scratch, L.logits);
    float* bias = at(scratch, L.bias);
    float* me = at(scratch, L.me);
    uint16_t* x16 = reinterpret_cast<uint16_t*>(at(scratch, L.x16));
    int* live_rows = reinterpret_cast<int*>(at(scratch, L.live));
    cudaError_t r;
    if ((r = launch(live_rows_kernel, 1, 1, 0, stream, pdl, n_live, ncap, B, live_rows)) != cudaSuccess) return r;
    auto P = [&](const ProdMatrix& mat, const float* in, int ldin, float* y, int ldy, int nrows) {
        if (nrows <= 32) return prod(mat, XFmt::f32, in, ldin, y, ldy, nrows, live_rows, stream, pdl);
        return prod_rows(mat, XFmt::f32, in, ldin, y, ldy, nrows, live_rows, stream, pdl, x16);
    };
    if ((r = launch(embed_kernel, rows, 256, 0, stream, pdl, slots, n_live, ncap, m.w.embed, m.w.mask_token, x)) !=
        cudaSuccess)
        return r;
    for (int l = 0; l < kDsLayers; ++l) {
        const DsModel::Layer& y = m.layer[l];
        const DsLayerWeights& w = m.w.layer[l];
        if ((r = launch(rms_kernel, rows, 256, 0, stream, pdl, x, w.input_norm, xn, N, live_rows, rows)) != cudaSuccess)
            return r;
        if ((r = P(y.q, xn, N, q, N, rows)) != cudaSuccess) return r;
        if ((r = P(y.k, xn, N, k, kDsKvHeads * D, rows)) != cudaSuccess) return r;
        if ((r = P(y.v, xn, N, v, kDsKvHeads * D, rows)) != cudaSuccess) return r;
        if ((r = launch(qk_rope_kernel, rows * kDsHeads, 256, 0, stream, pdl, q, w.q_norm, q, slots, n_live, ncap,
                        B, kDsHeads)) != cudaSuccess)
            return r;
        if ((r = launch(qk_rope_kernel, rows * kDsKvHeads, 256, 0, stream, pdl, k, w.k_norm, kb, slots, n_live, ncap,
                        B, kDsKvHeads)) != cudaSuccess)
            return r;
        if ((r = launch(attn_kernel, rows * kDsHeads, 256, 0, stream, pdl, q, kb, v, rings.kv, rings.tag, slots,
                        n_live, ncap, l, att)) != cudaSuccess)
            return r;
        if ((r = P(y.o, att, N, xn, N, rows)) != cudaSuccess) return r;   // xn is free again
        const size_t n = static_cast<size_t>(rows) * N;
        if ((r = launch(add_kernel, static_cast<int>((n + 255) / 256), 256, 0, stream, pdl, x, xn, n)) != cudaSuccess)
            return r;
        if ((r = launch(rms_kernel, rows, 256, 0, stream, pdl, x, w.post_norm, xn, N, live_rows, rows)) != cudaSuccess)
            return r;
        if ((r = P(y.gate, xn, N, gu, kDsFF, rows)) != cudaSuccess) return r;
        if ((r = P(y.up, xn, N, hs, kDsFF, rows)) != cudaSuccess) return r;
        if ((r = launch(silu_mul_kernel, static_cast<int>((static_cast<size_t>(rows) * kDsFF + 255) / 256), 256, 0,
                        stream, pdl, gu, hs, hs, static_cast<size_t>(rows) * kDsFF)) != cudaSuccess)
            return r;
        if ((r = P(y.down, hs, kDsFF, xn, N, rows)) != cudaSuccess) return r;
        if ((r = launch(add_kernel, static_cast<int>((n + 255) / 256), 256, 0, stream, pdl, x, xn, n)) != cudaSuccess)
            return r;
    }
    if ((r = launch(rms_kernel, rows, 256, 0, stream, pdl, x, m.w.norm, h, N, live_rows, rows)) != cudaSuccess) return r;
    if ((r = P(m.head, h, N, logits, m.w.vocab, rows)) != cudaSuccess) return r;
    if ((r = launch(walk_init_kernel, ncap, 256, 0, stream, pdl, slots, n_live, ncap, m.w.markov_w1, me)) !=
        cudaSuccess)
        return r;
    for (int step = 0; step < B; ++step) {
        if ((r = prod(m.markov2, XFmt::f32, me, kDsRank, bias, m.w.vocab, ncap, n_live, stream, pdl)) != cudaSuccess)
            return r;
        if ((r = launch(walk_step_kernel, ncap, 256, 0, stream, pdl, logits, bias, h, m.w.markov_w1, m.w.conf_w,
                        m.w.conf_b, me, step, m.w.vocab, out.drafts, out.conf)) != cudaSuccess)
            return r;
    }
    if ((r = launch(cut_kernel, 1, 1, 0, stream, pdl, out.conf, out.count, ncap)) != cudaSuccess) return r;
    return cudaSuccess;
}

}  // namespace fp4::kern
