// dspark.h - the DSpark drafter for MiniCPM-V 4.7 on the GPU (docs/minicpm/05): the commit of kept rows into a
// slot's ring of keys and values, the block of 15 rows through 5 plain Qwen3 layers (non-causal inside the
// block), the target head's logits, the Markov head's sequential greedy walk and the confidence head's prefix
// cut. BF16 weights as shipped, products through src/kern/prod (A1), PDL kernels, graph-capturable, no
// allocation. Drafts only: the target verifies every row, so nothing here can change the output.
#pragma once

#include "src/kern/draft/draft.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::kern {

inline constexpr int kDsHidden = 2048, kDsLayers = 5, kDsBlock = 15, kDsDrafts = 15;
inline constexpr int kDsHeads = 8, kDsKvHeads = 2, kDsHeadDim = 256, kDsFF = 6144;
inline constexpr int kDsRank = 256, kDsVocab = 248144;
inline constexpr int kDsRingCells = 2064;   // tag-checked cells per ring (the newest 2063 committed positions)
inline constexpr int kDsMaxCommit = 32;     // rows per commit call, as draft_commit
// DSpark ring layout: kv[ring][layer][cell][K or V][kv head][256] BF16, tag[ring][cell] = its position or -1.
inline constexpr size_t kDsRingKvBytes = size_t(kDsLayers) * kDsRingCells * 2 * kDsKvHeads * kDsHeadDim * 2;
inline constexpr size_t kDsRingTagBytes = size_t(kDsRingCells) * 4;
// The cumulative-survival cut of the confidence head (docs/minicpm/05 section 3). 0 = the full block, as in
// llama.cpp's default and the checkpoint README's vLLM example; the Generator's rule then chooses how many
// of the drafts to offer from the confidences.
inline constexpr float kDsConfCut = 0.0f;

struct DsLayerWeights {
    const uint16_t* input_norm;   // [2048]
    const uint16_t* q_proj;       // [2048][2048]
    const uint16_t* k_proj;       // [512][2048]
    const uint16_t* v_proj;       // [512][2048]
    const uint16_t* q_norm;       // [256]
    const uint16_t* k_norm;       // [256]
    const uint16_t* o_proj;       // [2048][2048]
    const uint16_t* post_norm;    // [2048]
    const uint16_t* gate_proj;    // [6144][2048]
    const uint16_t* up_proj;      // [6144][2048]
    const uint16_t* down_proj;    // [2048][6144]
};

struct DsWeights {
    const uint16_t* fc;           // fc.weight [2048][10240]
    const uint16_t* hidden_norm;  // [2048]
    DsLayerWeights layer[kDsLayers];
    const uint16_t* norm;             // [2048]
    const uint16_t* markov_w1;        // [vocab][256] embedding of the previous token
    const uint16_t* markov_w2;        // [vocab][256] vocab bias projection (row-major [out][in])
    const uint16_t* conf_w;           // confidence_head.proj.weight [1][2304]
    const uint16_t* conf_b;           // confidence_head.proj.bias [1]
    const uint16_t* embed;            // the target's embed_tokens [vocab][2048]
    const uint16_t* lm_head;          // the target's lm_head [vocab][2048]
    int mask_token = 248076;
    int vocab = kDsVocab;
};

// The weights with the fixed K-plan of every matrix (design A1). Build once at load with dspark_model().
struct DsModel {
    DsWeights w{};
    struct Layer { ProdMatrix q, k, v, o, gate, up, down; } layer[kDsLayers];
    ProdMatrix fc, head, markov2;
    float theta[kDsHeadDim / 2];   // RoPE: f32(1e7^(-d/128)), rounded once from double
    int scratch_slots = 1;         // slots the scratch was sized for (dspark_scratch_bytes)
};
DsModel dspark_model(const DsWeights& w);

// Rings of keys and values, one per conversation slot: DraftRings at the DSpark width (kDsRingKvBytes).
cudaError_t dspark_rings_clear(const DraftRings& rings, int ring, cudaStream_t stream);

// Device scratch for one pass of up to `slots` slots and one commit of up to kDsMaxCommit rows.
size_t dspark_scratch_bytes(int slots = 1);

// Commit (docs/minicpm/05 section 2): rows i < n (n = ncap, or min(ncap, *n_live)), taps row i at taps + i * ldt
// (f32, [5][2048]) -> fc, hidden_norm, k/v projections of the 5 layers, k_norm, RoPE at rows[i].pos -> the ring
// cells of that position, then its tag. A row is written only if rows[i].pos < ring_end[rows[i].ring]
// (ring_end = nullptr: every row), as draft_commit.
cudaError_t dspark_commit(const DsModel& m, const DraftRings& rings, const float* taps, int ldt,
                          const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end,
                          void* scratch, cudaStream_t stream, bool pdl = true);

// Results of a round, per pass slot s: drafts[s][0..14], conf[s][0..14] (per-position confidence c_i) and
// count[s] = the longest prefix whose cumulative survival prod_{j<=i} c_j stays >= kDsConfCut (1..15; the
// drafts past count are still written but must not be offered).
struct DsOut {
    int* drafts = nullptr;   // [slots][kDsDrafts]
    float* conf = nullptr;   // [slots][kDsDrafts]
    int* count = nullptr;    // [slots]
};

// One DSpark pass for slots[0 .. n-1] (n = ncap or min(ncap, *n_live)): block, head, Markov walk, confidence.
// slots are DraftSlot{ring, anchor, pos, lo} as the accept writes them for the DFlash 2 block.
cudaError_t dspark_round(const DsModel& m, const DraftRings& rings, const DraftSlot* slots, int ncap,
                         const int* n_live, const DsOut& out, void* scratch, cudaStream_t stream, bool pdl = true);

}  // namespace fp4::kern
