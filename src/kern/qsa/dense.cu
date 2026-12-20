// dense.cu - dense causal full attention for MiniCPM (dense.h): the M1 math (tests/minicpm, proven against the
// numpy reference), folded into the engine's paths: KV cells in the shared paged pool, slots from the round's table,
// graph-capturable PDL kernels. --fmad=false: the same arithmetic as the test.
#include "src/kern/qsa/dense.h"

#include <cuda_bf16.h>

namespace fp4::dense {
namespace {

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ float bf16(uint16_t b) { return __uint_as_float(static_cast<unsigned>(b) << 16); }

// One CTA: expand every slot's rows into (position, state) per row; rows no slot owns get pos -1
// (padded rows of the bucket: prep/attend skip them, so they read and write nothing).
__global__ void expand_kernel(Layer L, int rows_cap) {
    pdl_trigger();
    pdl_wait();
    for (int j = threadIdx.x; j < rows_cap; j += blockDim.x) {
        L.row_pos[j] = -1;
        L.row_state[j] = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int s = 0; s < L.max_slots; ++s) {
            const qsa::Slot sp = L.slots[s];
            for (int j = sp.row0; j < sp.row0 + sp.nrows && j < rows_cap; ++j) {
                L.row_pos[j] = sp.pos0 + (j - sp.row0);
                L.row_state[j] = sp.state;
            }
        }
    }
    __syncthreads();
}

// One CTA of 32 threads per row: q/k norm + rotary, K/V cells, gate copy. Matches the reference: float32 in/out,
// double angles, rotate_half on the first 64 dims, mrope sections change nothing for text.
__global__ void prep_kernel(Layer L, int rows_cap) {
    pdl_trigger();
    pdl_wait();
    const int t = blockIdx.x;
    if (t >= rows_cap) return;
    const int pos = L.row_pos[t], st = L.row_state[t];
    if (pos < 0) return;
    const float* qrow = L.q + (size_t)t * L.ld_q;
    float* Qrow = L.Q + (size_t)t * 16 * 256;
    float* grow = L.gate + (size_t)t * 4096;
    for (int hd = threadIdx.x; hd < 16; hd += blockDim.x) {
        // q_proj is 2x wide per head: head h owns [h*512, h*512+512), query first, gate second.
        const float* qh = qrow + (size_t)hd * 512;
        double ss = 0;
        for (int d = 0; d < 256; ++d) {
            const double x = qh[d];
            ss += x * x;
        }
        const float ir = (float)(1.0 / sqrt(ss / 256 + 1e-6));
        for (int i = 0; i < 32; ++i) {
            const float c = (float)cos(pos * L.inv[i]), s = (float)sin(pos * L.inv[i]);
            const float a = qh[i] * ir * (1.f + bf16(L.qn[i])), b = qh[i + 32] * ir * (1.f + bf16(L.qn[i + 32]));
            Qrow[(size_t)hd * 256 + i] = a * c - b * s;
            Qrow[(size_t)hd * 256 + i + 32] = b * c + a * s;
        }
        for (int d = 64; d < 256; ++d) Qrow[(size_t)hd * 256 + d] = qh[d] * ir * (1.f + bf16(L.qn[d]));
        for (int d = 0; d < 256; ++d) grow[(size_t)hd * 256 + d] = qh[256 + d];
    }
    const float* krow = L.k + (size_t)t * L.ld_k;
    const float* vrow = L.v + (size_t)t * L.ld_v;
    uint8_t* block = L.pool + static_cast<size_t>(L.pages[st * L.ld_pages + pos / 256]) * qsa::kPageBytes +
                     static_cast<size_t>(L.layer) * qsa::kLayerBytes;
    for (int hd = threadIdx.x; hd < 2; hd += blockDim.x) {
        const float* kh = krow + (size_t)hd * 256;
        double ss = 0;
        for (int d = 0; d < 256; ++d) {
            const double x = kh[d];
            ss += x * x;
        }
        const float ir = (float)(1.0 / sqrt(ss / 256 + 1e-6));
        uint16_t* Kc = reinterpret_cast<uint16_t*>(block + qsa::kLayerK + ((size_t)hd * 256 + pos % 256) * 512);
        for (int i = 0; i < 32; ++i) {
            const float c = (float)cos(pos * L.inv[i]), s = (float)sin(pos * L.inv[i]);
            const float a = kh[i] * ir * (1.f + bf16(L.kn[i])), b = kh[i + 32] * ir * (1.f + bf16(L.kn[i + 32]));
            Kc[i] = __bfloat16_as_ushort(__float2bfloat16_rn(a * c - b * s));
            Kc[i + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(b * c + a * s));
        }
        for (int d = 64; d < 256; ++d) Kc[d] = __bfloat16_as_ushort(__float2bfloat16_rn(kh[d] * ir * (1.f + bf16(L.kn[d]))));
        uint16_t* Vc = reinterpret_cast<uint16_t*>(block + qsa::kLayerV + ((size_t)hd * 256 + pos % 256) * 512);
        for (int d = 0; d < 256; ++d) Vc[d] = __bfloat16_as_ushort(__float2bfloat16_rn(vrow[(size_t)hd * 256 + d]));
    }
}

// ---- Two attentions: the exact f32 kernel for calls of up to 256 rows, flash on tensor cores above ----
// The f32 kernel (attend_kernel, below the flash kernel) is the arithmetic the M1 expect file and the
// chunk-vs-window bound were verified against, so window rows and small chunks keep it bit for bit. Its
// cost is rows x cells of shared-memory loads: at 256 rows and 32,768 cells that is still under a second,
// but a 1,024-row chunk there takes seconds and a 4,096-row chunk passes the engine's 5 s done-word wait.
// Large chunk calls therefore run the flash kernel: one CTA covers 8 query rows of one KV head (its 8 query
// heads, GQA), warp w owns row w, and one K/V tile load serves all 8 rows.
// K and V tiles of 64 cells sit in shared memory once for the CTA's rows and heads. The score and output
// products are BF16 m16n8k16 mma with f32 accumulate, in the QSA orientation (cells x dims times dims x
// heads, then dims x cells times cells x heads). Queries and softmax weights enter the mma as a hi/lo
// BF16 pair (hi = bf16(x), lo = bf16(x - hi), about 16 bits of mantissa, as in the QSA kernels), so the
// products keep nearly f32 accuracy; K and V cells are exact BF16 already. Softmax runs online over the
// 64-cell tiles in ascending cell order: running max and sum,
// and the output accumulators are rescaled whenever the max grows. A row's mask is its own position, so
// diagonal tiles mask the cells past it. Rows of a chunk tile share one slot state (the prompt chunk's
// single slot), which is what lets one K/V load serve every row of the tile.
constexpr int kFlashRows = 8;
constexpr int kFlashCells = 64;
constexpr int kFlashThreads = 32 * kFlashRows;

__device__ __forceinline__ uint32_t fsmem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void f_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void f_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void f_ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ uint32_t f_mov_t(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
// (x0, x1) -> bf16x2 hi = rn(x), lo = rn(x - hi); x - hi is exact in f32. Two terms carry about 16 bits of
// mantissa, the split the QSA kernels use for their queries and weights.
__device__ __forceinline__ void f_split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    const float2 hf = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}
__device__ __forceinline__ void f_cp_async16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void f_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void f_cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
// Byte offset of 16-byte piece c (0..31) of tile cell s (0..63) inside a K or V half of the tile.
__device__ __forceinline__ uint32_t f_swz(int s, int c) { return (uint32_t)(s * 512 + ((c ^ (s & 7)) << 4)); }

// B fragments of one row's queries for its KV head: lane (g, t) holds head g, dims 16 kk + 2t, +1 (b0) and
// 16 kk + 8 + 2t, +1 (b1), hi and lo parts.
struct FQFrag {
    uint32_t h[16][2], l[16][2];
};
__device__ __forceinline__ void f_load_qfrag(const float* q8, int lane, FQFrag& f) {
    const float* p = q8 + (lane >> 2) * 256 + 2 * (lane & 3);
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const float2 a = *reinterpret_cast<const float2*>(p + 16 * kk);
        const float2 b = *reinterpret_cast<const float2*>(p + 16 * kk + 8);
        f_split2(a.x, a.y, f.h[kk][0], f.l[kk][0]);
        f_split2(b.x, b.y, f.h[kk][1], f.l[kk][1]);
    }
}
// Scores of cell tile i (cells 16 i .. 16 i + 15): s[0], s[1] = cell 16 i + g, heads 2t, 2t + 1; s[2], s[3] =
// cell 16 i + g + 8 (g = lane >> 2, t = lane & 3 in the callers).
__device__ __forceinline__ void f_qk_tile(uint32_t sK, int i, const FQFrag& f, int lane, float (&s)[4]) {
    const int sr = 16 * i + (lane & 7) + 8 * ((lane >> 3) & 1), hc = lane >> 4;
    const uint32_t row = sK + sr * 512;
    float ah[4] = {0.f, 0.f, 0.f, 0.f}, al[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        uint32_t a[4];
        f_ldsm_x4(a, row + (((2 * kk + hc) ^ (sr & 7)) << 4));
        f_mma(ah, a, f.h[kk][0], f.h[kk][1]);
        f_mma(al, a, f.l[kk][0], f.l[kk][1]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[e] = (ah[e] + al[e]) * 0.0625f;
}
__device__ __forceinline__ void f_tile_max(const float (&s)[4], int i, int n, int lane, float& m0, float& m1) {
    const int c = 16 * i + (lane >> 2);
    if (c < n) m0 = fmaxf(m0, s[0]), m1 = fmaxf(m1, s[1]);
    if (c + 8 < n) m0 = fmaxf(m0, s[2]), m1 = fmaxf(m1, s[3]);
}
__device__ __forceinline__ float f_max_over_g(float m) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    return m;
}
// e of tile i against (m0, m1), its per-head sum y (the same in every lane of a head) and its P fragments.
__device__ __forceinline__ void f_tile_exp(const float (&s)[4], int i, int n, int lane, float m0, float m1,
                                           float& y0, float& y1, uint32_t (&p)[4]) {
    const int c = 16 * i + (lane >> 2);
    const bool v0 = c < n, v1 = c + 8 < n;
    const float e0 = v0 ? expf(s[0] - m0) : 0.f, e1 = v0 ? expf(s[1] - m1) : 0.f;
    const float e2 = v1 ? expf(s[2] - m0) : 0.f, e3 = v1 ? expf(s[3] - m1) : 0.f;
    y0 = e0 + e2;
    y1 = e1 + e3;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        y0 += __shfl_xor_sync(0xffffffffu, y0, o);
        y1 += __shfl_xor_sync(0xffffffffu, y1, o);
    }
    uint32_t h0, l0, h1, l1;
    f_split2(e0, e1, h0, l0);   // cell g:     heads 2t, 2t + 1
    f_split2(e2, e3, h1, l1);   // cell g + 8
    p[0] = f_mov_t(h0), p[1] = f_mov_t(h1), p[2] = f_mov_t(l0), p[3] = f_mov_t(l1);
}
// o (dims 16 mt .. 16 mt + 15, this lane's rows g, g + 8 and heads 2t, 2t + 1) += V^T . P over cell tile kb.
__device__ __forceinline__ void f_pv_step(uint32_t sV, int kb, int mt, const uint32_t (&p)[4], int lane,
                                          float (&o)[4]) {
    const int sr = 16 * kb + (lane & 7) + 8 * (lane >> 4), c = 2 * mt + ((lane >> 3) & 1);
    uint32_t a[4];
    f_ldsm_x4_t(a, sV + f_swz(sr, c));
    f_mma(o, a, p[0], p[1]);
    f_mma(o, a, p[2], p[3]);
}

__global__ void __launch_bounds__(kFlashThreads) flash_attend_kernel(Layer L, int rows_cap, int rpc) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t f_dsm[];
    __shared__ int f_pos[kFlashRows];
    __shared__ long long f_off[kFlashCells];
    const int t0 = blockIdx.x * rpc, kh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int t = t0 + w;
    pdl_wait();
    if (tid < kFlashRows) f_pos[tid] = tid < rpc && (t0 + tid) < rows_cap ? L.row_pos[t0 + tid] : -1;
    __syncthreads();
    int pos_max = -1;
    for (int i = 0; i < rpc; ++i) pos_max = f_pos[i] > pos_max ? f_pos[i] : pos_max;
    if (pos_max < 0) return;
    const int Tmax = pos_max + 1;
    const int pos = w < rpc && t < rows_cap ? f_pos[w] : -1;
    const int st = pos >= 0 ? L.row_state[t] : L.row_state[t0];
    const uint32_t sK = fsmem_u32(f_dsm), sV = sK + kFlashCells * 512;
    FQFrag fq{};
    if (pos >= 0) f_load_qfrag(L.Q + ((size_t)t * 16 + kh * 8) * 256, lane, fq);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float oacc[16][4];
#pragma unroll
    for (int mt = 0; mt < 16; ++mt)
#pragma unroll
        for (int e = 0; e < 4; ++e) oacc[mt][e] = 0.f;
    for (int j0 = 0; j0 < Tmax; j0 += kFlashCells) {
        const int jn = Tmax - j0 < kFlashCells ? Tmax - j0 : kFlashCells;
        if (tid < kFlashCells) {
            const int cell = j0 + (tid < jn ? tid : 0);
            f_off[tid] = (long long)L.pages[st * L.ld_pages + cell / 256] * (long long)qsa::kPageBytes +
                         (long long)L.layer * (long long)qsa::kLayerBytes +
                         ((long long)kh * qsa::kPageTokens + (cell & 255)) * (long long)qsa::kCellBytes;
        }
        __syncthreads();
        for (int i = tid; i < 2 * kFlashCells * 32; i += kFlashThreads) {
            const int kind = i >> 11, s = (i >> 5) & 63, c = i & 31;
            const uint8_t* src = L.pool + f_off[s] + (kind ? qsa::kLayerV : qsa::kLayerK) + 16 * c;
            f_cp_async16(sK + (uint32_t)(kind * kFlashCells * 512) + f_swz(s, c), src, s < jn);
        }
        f_cp_commit();
        f_cp_wait0();
        __syncthreads();
        const int n = pos + 1 - j0;   // this row's cells in the tile (<= 0: none, on the diagonal's right)
        if (pos >= 0 && n > 0) {
            const int nb = n < kFlashCells ? n : kFlashCells, nt = (nb + 15) >> 4;
            float s[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (i < nt) f_qk_tile(sK, i, fq, lane, s[i]);
            float b0 = -INFINITY, b1 = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (i < nt) f_tile_max(s[i], i, nb, lane, b0, b1);
            b0 = f_max_over_g(b0), b1 = f_max_over_g(b1);
            const float mn0 = fmaxf(m0, b0), mn1 = fmaxf(m1, b1);
            const float a0 = expf(m0 - mn0), a1 = expf(m1 - mn1);   // 0 on the first tile (m = -inf)
            uint32_t pf[4][4];
            float bl0 = 0.f, bl1 = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (i < nt) {
                    float y0, y1;
                    f_tile_exp(s[i], i, nb, lane, mn0, mn1, y0, y1, pf[i]);
                    bl0 += y0, bl1 += y1;
                }
            l0 = l0 * a0 + bl0, l1 = l1 * a1 + bl1;
            m0 = mn0, m1 = mn1;
#pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                oacc[mt][0] *= a0, oacc[mt][1] *= a1, oacc[mt][2] *= a0, oacc[mt][3] *= a1;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb)
                    if (kb < nt) f_pv_step(sV, kb, mt, pf[kb], lane, oacc[mt]);
            }
        }
        __syncthreads();   // every warp has read the tile before the next one overwrites it
    }
    if (pos < 0) return;
    const int g = lane >> 2, tt = lane & 3, hd0 = kh * 8;
#pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float l = hh ? l1 : l0;
            float* po = L.O + (((size_t)t * 16 + hd0 + 2 * tt + hh) * 256 + 16 * mt + g);
            po[0] = oacc[mt][hh] / l;
            po[8] = oacc[mt][2 + hh] / l;
        }
    }
}

// One CTA per (row, KV head), covering its 8 query heads: one pass over cells 0..pos in blocks of 32,
// float32 throughout. Each block's K and V cells are loaded into shared memory once and used for all 8
// heads (the old kernel ran one CTA per query head, recomputed every score three times in float64 and
// re-read every cell for each head: at 4,096 rows that alone took seconds, since this GPU's float64 rate
// is a small fraction of its float32 rate). Warp w scores head w's cells of the block (warp-shuffle max
// and sum), the softmax runs online per block (running max and sum, the outputs rescaled as the max
// grows), and in the weighted sum thread d accumulates output dim d of every head. The accumulation
// order per dim is still cell order; the results agree with the float64 form well inside the engine
// test's 0.05 bound (measured there).
__global__ void attend_kernel(Layer L, int rows_cap) {
    pdl_trigger();
    pdl_wait();
    const int t = blockIdx.x / 2, kh = blockIdx.x % 2;
    if (t >= rows_cap) return;
    const int pos = L.row_pos[t], st = L.row_state[t], tid = threadIdx.x;
    if (pos < 0) return;
    const int T = pos + 1;
    const uint8_t* base = L.pool + static_cast<size_t>(L.layer) * qsa::kLayerBytes;
    auto Kcell = [&](int j) {
        const uint8_t* p = base + static_cast<size_t>(L.pages[st * L.ld_pages + j / 256]) * qsa::kPageBytes +
                           qsa::kLayerK + ((size_t)kh * 256 + j % 256) * 512;
        return reinterpret_cast<const uint16_t*>(p);
    };
    auto Vcell = [&](int j) {
        const uint8_t* p = base + static_cast<size_t>(L.pages[st * L.ld_pages + j / 256]) * qsa::kPageBytes +
                           qsa::kLayerV + ((size_t)kh * 256 + j % 256) * 512;
        return reinterpret_cast<const uint16_t*>(p);
    };
    constexpr int kBc = 32;   // cells per block
    __shared__ float qs[8 * 256];        // the 8 query rows of this KV head
    __shared__ uint16_t kbt[256 * 33];   // the block's K cells, transposed [dim][cell] (pad 33: no bank conflicts)
    __shared__ uint16_t vb[kBc * 256];   // the block's V cells [cell][dim]
    __shared__ float sc[8 * kBc];        // the block's softmax weights per head
    __shared__ float sh_m[8], sh_l[8], sh_a[8];   // per head: running max, weight sum, rescale of this block
    const int hd0 = kh * 8;
    for (int i = tid; i < 8 * 256; i += 256) qs[i] = L.Q[((size_t)t * 16 + hd0) * 256 + i];
    if (tid < 8) sh_m[tid] = -1e30f, sh_l[tid] = 0.f;
    float o[8] = {};   // output dim tid of each of the 8 heads
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;   // warp w scores head w (lane = cell in block)
    for (int j0 = 0; j0 < T; j0 += kBc) {
        const int jn = j0 + kBc < T ? kBc : T - j0;
        for (int jj = 0; jj < jn; ++jj) {   // thread tid loads dim tid of cell jj (coalesced), K transposed
            kbt[tid * 33 + jj] = Kcell(j0 + jj)[tid];
            vb[jj * 256 + tid] = Vcell(j0 + jj)[tid];
        }
        __syncthreads();
        float s = -1e30f;
        if (lane < jn) {
            const float* qh = qs + warp * 256;
            float acc = 0.f;
            for (int d = 0; d < 256; ++d) acc += qh[d] * bf16(kbt[d * 33 + lane]);
            s = 0.0625f * acc;
        }
        float bmax = s;
        for (int r = 16; r > 0; r >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, r));
        const float mold = sh_m[warp];
        const float mn = fmaxf(mold, bmax);
        const float alpha = expf(mold - mn);   // 0 on the first block (m = -1e30): o and l are 0 there
        const float w = lane < jn ? expf(s - mn) : 0.f;
        float bsum = w;
        for (int r = 16; r > 0; r >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, r);
        sc[warp * kBc + lane] = w;
        if (lane == 0) sh_m[warp] = mn, sh_l[warp] = sh_l[warp] * alpha + bsum, sh_a[warp] = alpha;
        __syncthreads();   // weights and rescale factors are in shared memory before the weighted sum
        for (int hd = 0; hd < 8; ++hd) {
            float a = o[hd] * sh_a[hd];
            const float* wh = sc + hd * kBc;
            for (int jj = 0; jj < jn; ++jj) a += wh[jj] * bf16(vb[jj * 256 + tid]);
            o[hd] = a;
        }
        __syncthreads();   // the block's cells are read by every thread before the next block overwrites them
    }
    for (int hd = 0; hd < 8; ++hd) L.O[((size_t)t * 16 + hd0 + hd) * 256 + tid] = o[hd] / sh_l[hd];
}

// Flash decoding for window rows (docs/minicpm/04): split s of (row, KV head) scores the 32-cell blocks
// s, s + kDecodeSplits, ... in ascending order with the same f32 arithmetic as attend_kernel above (warp w
// scores head w, online softmax per block, output dim tid accumulated in cell order within the split) and
// writes its unnormalized output and (max, sum) to the partials; decode_merge_kernel combines the splits
// (max, rescaled sums). A 1-row round thus runs 2 * kDecodeSplits CTAs instead of 2 and its attention cost
// stops growing linearly with position on two CTAs. The merge's rescaling changes only the summation
// order of the weighted sum, at the 1e-4 relative level the chunk flash kernel already showed.
__global__ void decode_attend_kernel(Layer L, int rows_cap) {
    pdl_trigger();
    pdl_wait();
    const int split = blockIdx.x % kDecodeSplits;
    const int t = (blockIdx.x / kDecodeSplits) / 2, kh = (blockIdx.x / kDecodeSplits) % 2;
    if (t >= rows_cap) return;
    const int pos = L.row_pos[t], st = L.row_state[t], tid = threadIdx.x;
    if (pos < 0) return;
    const int T = pos + 1;
    const uint8_t* base = L.pool + static_cast<size_t>(L.layer) * qsa::kLayerBytes;
    auto Kcell = [&](int j) {
        const uint8_t* p = base + static_cast<size_t>(L.pages[st * L.ld_pages + j / 256]) * qsa::kPageBytes +
                           qsa::kLayerK + ((size_t)kh * 256 + j % 256) * 512;
        return reinterpret_cast<const uint16_t*>(p);
    };
    auto Vcell = [&](int j) {
        const uint8_t* p = base + static_cast<size_t>(L.pages[st * L.ld_pages + j / 256]) * qsa::kPageBytes +
                           qsa::kLayerV + ((size_t)kh * 256 + j % 256) * 512;
        return reinterpret_cast<const uint16_t*>(p);
    };
    constexpr int kBc = 32;   // cells per block, as attend_kernel
    __shared__ float qs[8 * 256];
    __shared__ uint16_t kbt[256 * 33];
    __shared__ uint16_t vb[kBc * 256];
    __shared__ float sc[8 * kBc];
    __shared__ float sh_m[8], sh_l[8], sh_a[8];
    const int hd0 = kh * 8;
    for (int i = tid; i < 8 * 256; i += 256) qs[i] = L.Q[((size_t)t * 16 + hd0) * 256 + i];
    if (tid < 8) sh_m[tid] = -1e30f, sh_l[tid] = 0.f;
    float o[8] = {};
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int j0 = split * kBc; j0 < T; j0 += kDecodeSplits * kBc) {
        const int jn = j0 + kBc < T ? kBc : T - j0;
        for (int jj = 0; jj < jn; ++jj) {
            kbt[tid * 33 + jj] = Kcell(j0 + jj)[tid];
            vb[jj * 256 + tid] = Vcell(j0 + jj)[tid];
        }
        __syncthreads();
        float s = -1e30f;
        if (lane < jn) {
            const float* qh = qs + warp * 256;
            float acc = 0.f;
            for (int d = 0; d < 256; ++d) acc += qh[d] * bf16(kbt[d * 33 + lane]);
            s = 0.0625f * acc;
        }
        float bmax = s;
        for (int r = 16; r > 0; r >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, r));
        const float mold = sh_m[warp];
        const float mn = fmaxf(mold, bmax);
        const float alpha = expf(mold - mn);
        const float w = lane < jn ? expf(s - mn) : 0.f;
        float bsum = w;
        for (int r = 16; r > 0; r >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, r);
        sc[warp * kBc + lane] = w;
        if (lane == 0) sh_m[warp] = mn, sh_l[warp] = sh_l[warp] * alpha + bsum, sh_a[warp] = alpha;
        __syncthreads();
        for (int hd = 0; hd < 8; ++hd) {
            float a = o[hd] * sh_a[hd];
            const float* wh = sc + hd * kBc;
            for (int jj = 0; jj < jn; ++jj) a += wh[jj] * bf16(vb[jj * 256 + tid]);
            o[hd] = a;
        }
        __syncthreads();
    }
    float* po = L.part + (((size_t)t * 2 + kh) * kDecodeSplits + split) * 8 * 256;
    for (int hd = 0; hd < 8; ++hd) po[hd * 256 + tid] = o[hd];
    __syncthreads();   // every warp's lane 0 has published its (max, sum) before thread < 8 reads them
    if (tid < 8) {
        float* pm = L.part_ml + (((size_t)t * 2 + kh) * kDecodeSplits + split) * 8 * 2;
        pm[tid * 2] = sh_m[tid], pm[tid * 2 + 1] = sh_l[tid];
    }
}

// The splits of one (row, KV head) combined in split order: running max over the splits, each split's
// output and sum rescaled by exp(m_s - m). Splits that scored no cell hold (max -1e30, sum 0) and add 0.
__global__ void decode_merge_kernel(Layer L, int rows_cap) {
    pdl_trigger();
    pdl_wait();
    const int t = blockIdx.x / 2, kh = blockIdx.x % 2, tid = threadIdx.x;
    if (t >= rows_cap) return;
    if (L.row_pos[t] < 0) return;
    const float* pm0 = L.part_ml + ((size_t)t * 2 + kh) * kDecodeSplits * 8 * 2;
    const float* po0 = L.part + ((size_t)t * 2 + kh) * kDecodeSplits * 8 * 256;
    const int hd0 = kh * 8;
    for (int hd = 0; hd < 8; ++hd) {
        float m = -1e30f;
        for (int s = 0; s < kDecodeSplits; ++s) m = fmaxf(m, pm0[s * 16 + hd * 2]);
        float l = 0.f, acc = 0.f;
        for (int s = 0; s < kDecodeSplits; ++s) {
            const float ms = pm0[s * 16 + hd * 2], ls = pm0[s * 16 + hd * 2 + 1];
            if (ls == 0.f) continue;
            const float a = expf(ms - m);
            l += ls * a;
            acc += po0[((size_t)s * 8 + hd) * 256 + tid] * a;
        }
        L.O[((size_t)t * 16 + hd0 + hd) * 256 + tid] = acc / l;
    }
}

}   // namespace

cudaError_t expand(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap < 1) return cudaSuccess;
    if (pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(1);
        config.blockDim = dim3(32);
        config.stream = s;
        config.attrs = attr;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, expand_kernel, L, rows_cap);
    }
    expand_kernel<<<1, 32, 0, s>>>(L, rows_cap);
    return cudaGetLastError();
}

cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap < 1) return cudaSuccess;
    if (pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(rows_cap);
        config.blockDim = dim3(32);
        config.stream = s;
        config.attrs = attr;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, prep_kernel, L, rows_cap);
    }
    prep_kernel<<<rows_cap, 32, 0, s>>>(L, rows_cap);
    return cudaGetLastError();
}

cudaError_t attend(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap < 1) return cudaSuccess;
    if (rows_cap <= 32 && L.part) {   // window rows: flash decoding (split-K over the 32-cell blocks)
        if (pdl) {
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t config{};
            config.gridDim = dim3(rows_cap * 2 * kDecodeSplits);
            config.blockDim = dim3(256);
            config.stream = s;
            config.attrs = attr;
            config.numAttrs = 1;
            if (const cudaError_t e = cudaLaunchKernelEx(&config, decode_attend_kernel, L, rows_cap)) return e;
            config.gridDim = dim3(rows_cap * 2);
            return cudaLaunchKernelEx(&config, decode_merge_kernel, L, rows_cap);
        }
        decode_attend_kernel<<<rows_cap * 2 * kDecodeSplits, 256, 0, s>>>(L, rows_cap);
        if (const cudaError_t e = cudaGetLastError()) return e;
        decode_merge_kernel<<<rows_cap * 2, 256, 0, s>>>(L, rows_cap);
        return cudaGetLastError();
    }
    if (rows_cap <= 256) {   // small chunks: the exact f32 kernel (its cost is bounded there)
        if (pdl) {
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t config{};
            config.gridDim = dim3(rows_cap * 2);
            config.blockDim = dim3(256);
            config.stream = s;
            config.attrs = attr;
            config.numAttrs = 1;
            return cudaLaunchKernelEx(&config, attend_kernel, L, rows_cap);
        }
        attend_kernel<<<rows_cap * 2, 256, 0, s>>>(L, rows_cap);
        return cudaGetLastError();
    }
    // Large prompt chunks: the tensor-core flash kernel, 8 rows sharing each K/V tile.
    constexpr int kFlashShared = kFlashCells * 512 * 2;   // the tile's K cells, then its V cells
    if (const cudaError_t e = cudaFuncSetAttribute(flash_attend_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   kFlashShared))
        return e;
    const int rpc = kFlashRows;
    const dim3 grid((rows_cap + rpc - 1) / rpc, 2);
    if (pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = dim3(kFlashThreads);
        config.dynamicSmemBytes = kFlashShared;
        config.stream = s;
        config.attrs = attr;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, flash_attend_kernel, L, rows_cap, rpc);
    }
    flash_attend_kernel<<<grid, kFlashThreads, kFlashShared, s>>>(L, rows_cap, rpc);
    return cudaGetLastError();
}

}   // namespace fp4::dense
