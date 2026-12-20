// dense.h - dense causal full attention for MiniCPM (docs/minicpm/02): the same projections, norms, rotary,
// gate and output projection as the QSA path, but attending over all cells with no indexer, no budget and no
// top-512. Correct to kDenseCells cells; attend is a flash-style tensor-core kernel (dense.cu), so long
// prompts read at chunk speed too. Lives in fp4_kern_qsa (same KV pages).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kern/qsa/qsa.h"

namespace fp4::dense {

// Cells (positions) dense attention is correct to (M2; KV pages size the pool, not this number).
inline constexpr int kDenseCells = 32768;

// Cell-block splits of the flash-decoding kernel (window rows): block b of a row's cells is scored by
// split b % kDecodeSplits, so a 1-row round at any position uses 2 * kDecodeSplits CTAs, not 2.
inline constexpr int kDecodeSplits = 16;

// Everything one layer's kernels touch. Row r of every [rows][..] buffer is chunk/window row r.
struct Layer {
    int layer = 0;                    // 0..9, which full-attention layer: block of every page and cell
    // Products of this layer's input x (f32, row strides in floats).
    const float* q = nullptr; int ld_q = 0;    // q_proj output [rows][8192] (per head: 256 query, 256 gate)
    const float* k = nullptr; int ld_k = 0;    // k_proj output [rows][512]
    const float* v = nullptr; int ld_v = 0;    // v_proj output [rows][512]
    const uint16_t* qn = nullptr;     // self_attn.q_norm.weight [256], gain 1 + w
    const uint16_t* kn = nullptr;     // self_attn.k_norm.weight [256], gain 1 + w
    const double* inv = nullptr;      // 32 rotary frequencies 1e7^(-i/32), float64
    // KV pool: page p of the pool at pool + p * qsa::kPageBytes; the page of position t of a slot is
    // pages[state * ld_pages + t / 256]. Pages for every position of the launch must be mapped before it.
    uint8_t* pool = nullptr;
    const int32_t* pages = nullptr; int ld_pages = 0;
    float* Q = nullptr;               // [rows][16][256] rotated queries
    float* gate = nullptr;            // [rows][4096] output gates
    float* O = nullptr;               // [rows][16][256] attention output
    const qsa::Slot* slots = nullptr; int max_slots = 0;
    int* row_pos = nullptr;           // [rows_cap] scratch: position of each row (expand writes it)
    int* row_state = nullptr;         // [rows_cap] scratch: slot state of each row
    // Flash-decoding scratch (window rows only, dense.cu): per (row, KV head, split, query head) the
    // unnormalized output [..][256] and its (max, sum) pair. Null: the f32 kernel runs (chunk layers).
    float* part = nullptr;            // [rows_cap][2][kDecodeSplits][8][256]
    float* part_ml = nullptr;         // [rows_cap][2][kDecodeSplits][8][2] (max, sum)
};

// One launch per kernel, graph-capturable, PDL (launch_dependents at the start, wait before reading anything
// produced in the same graph). rows_cap = rows the graph was built for; padded rows cost nothing.
//
// expand: per slot, rows row0..row0+nrows-1 get (pos0 + j, state) in row_pos/row_state.
// prep:   per row, q/k RMSNorm + rotary (as the reference), K/V cells at the row's position (BF16 cells),
//         the gate rows aside. Q, gate and the cells hold the row's bits whatever the batching.
// attend: per (row, head): scores (0.0625 q.K over cells 0..pos), online softmax, weighted sum -> O.
//         Calls of up to 256 rows (windows, small chunks) run the exact f32 kernel; larger prompt chunks
//         run a flash-style tensor-core kernel (BF16 mma, f32 accumulate, hi/lo-split queries and weights,
//         64-cell tiles, 8 rows sharing each K/V tile; dense.cu).
cudaError_t expand(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t attend(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);

}   // namespace fp4::dense
