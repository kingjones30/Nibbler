// core.cpp - the forward pass (design M1, M2, M3, M5): load and placement, the engine's buffers in the arena, slot
// state, the round recorded once per window bucket (1, 2, 4, 8, 16, 32 rows) and captured as CUDA graphs with PDL in
// every kernel (design A10, F3) - with the DFlash 2 taps, ring commit and drafter block (design section 7) - the
// prompt chunk graphs (A16), the launch with a spin wait on the mapped done word, the debug graph of ref_match, the
// per-family profile and the state fingerprints of the identity tests.
#include "src/engine/core.h"

#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <format>
#include <vector>

#include "src/engine/kernels.h"
#include "src/gpu/arena.h"
#include "src/gpu/gpu.h"
#include "src/gpu/kernels.h"
#include "src/gpu/stream.h"
#include "src/kern/draft/draft.h"
#include "src/kern/draft/dspark.h"
#include "src/kern/gdn/gdn.h"
#include "src/kern/hc/hc.h"
#include "src/kern/head/head.h"
#include "src/kern/head/head2.h"
#include "src/kern/moe/moe.h"
#include "src/kern/ple/ple.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"
#include "src/kern/qsa/dense.h"
#include "src/kern/qsa/qsa.h"
#include "src/load/loader.h"

namespace fp4::engine {
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr int kH = 2048, kW = 8192;
constexpr int kRows = kMaxWindow;                              // rows of the largest bucket: every row buffer
constexpr int kWS = kMaxWindowSlots;
// The draft tree (README "Draft tree"): leaves are QSA slot entries of their own right after the window's slots, at
// most kLeafCap in a window; the QSA kernels take up to 32 entries. A window's slots and leaves never exceed its rows
// (every slot has >= 1 row, every leaf is a row), so they always fit.
constexpr int kQsaSlots = 32;
constexpr int kLeafCap = 16;
static_assert(kWS <= kQsaSlots && kRows <= kQsaSlots);
constexpr int kGdnProj = 32 + 32 + gdn::kQkv + gdn::kValue;   // [a | b | qkv | z] = 12,352 outputs
constexpr int kOffA = 0, kOffB = 32, kOffM = 64, kOffZ = 64 + gdn::kQkv;
constexpr int kX16Rows = 16;                                  // windows from this many rows feed 16-bit product rows
constexpr int kRingRows = 48;                                  // PLE ring rows per slot (>= 9 + kMaxWindow, spec 06 6)
constexpr size_t kExpertBytes = 1769472;                       // one routed expert: codes + scales of gate, up, down
constexpr int kTapLd = kern::kDraftTapWidth;                   // a row of taps: [5][2048] f32
constexpr int kMaxChunk = kChunkBuckets[kChunkBucketCount - 1];
constexpr int kRingTapRows = 2048;                             // taps of the prompt's last kDraftReach positions
constexpr int kRingCalls = kRingTapRows / kern::kDraftMaxCommit;   // ring commit calls of 32 rows
constexpr int kRingGraphs = 7;                                 // 1, 2, 4, .. 64 calls
// Chunk-path layouts of the QSA products inside the GDN projection buffer (row stride kGdnProj).
constexpr int kCq = 0, kCk = qsa::kQg, kCv = kCk + qsa::kKv, kCik = kCv + qsa::kKv;
static_assert(kAcceptRows == kRows && kAcceptCand == kTopK && kAcceptStops == kMaxStopIds);
static_assert(kAcceptGoOn == kFinishNone && kAcceptStop == kFinishStop && kAcceptLength == kFinishLength);
static_assert(kRingRows >= 9 + kRows);
static_assert(kCik + qsa::kIk <= kGdnProj);
static_assert(kRingCalls == 1 << (kRingGraphs - 1));
static_assert(sizeof(kern::DraftCommitRow) == 8 && sizeof(kern::DraftSlot) == 16);
static_assert(kern::kDraftAlt == kDraftAlt);

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// NIBBLER_TRACE=1: Core::open prints a line at the start of every start-up phase (unbuffered, flushed), so a crash
// names its phase. Off by default (no output change).
bool trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_TRACE");
        return e && std::string_view(e) == "1";
    }();
    return on;
}
void trace_phase(const char* phase) {
    if (!trace_on()) return;
    std::fprintf(stderr, "nibbler trace: %s\n", phase);
    std::fflush(stderr);
}
void trace_phase(const std::string& phase) { trace_phase(phase.c_str()); }

std::string lname(int l, std::string_view rest) { return std::format("model.language_model.layers.{}.{}", l, rest); }

// Kernel families of the profile (bit mask of what record() enqueues).
enum : unsigned { kHc = 1, kGdn = 2, kQsa = 4, kMoe = 8, kPle = 16, kHead = 32, kDraft = 64, kAll = 127 };
constexpr int kFamilies = 7;

int chunk_bucket_index(int rows, int cap) {
    for (int b = 0; b < kChunkBucketCount && kChunkBuckets[b] <= cap; ++b)
        if (rows <= kChunkBuckets[b]) return b;
    return -1;
}

int bucket_index(int rows) {
    for (int b = 0; b < kBucketCount; ++b)
        if (rows <= kBuckets[b]) return b;
    return -1;
}

// Per-round values the host writes before each launch (mapped memory, design F3: no node updates). The accept
// kernel writes the keep fields of gslot / qslot inside the round, in the device copy (ctl_gpu) every kernel reads.
struct Control {
    int32_t nrows;                  // live rows of the window
    int32_t dc_n;                   // rows the DFlash 2 ring commit reads (nrows; kept ones land, by ring_end)
    int32_t ds_n;                   // slots of the drafter block: the window's first ds_n slots (0: none)
    int32_t nl;                     // leaves of the window (draft tree): entries of `leaf`
    int32_t pad[12];
    int32_t ids[kRows];             // the window's tokens (hc kEmbed, accept)
    gdn::Slot gslot[kWS];
    qsa::Slot qslot[kQsaSlots];     // the window's slots, then one entry per leaf (from the window's slot count on)
    LeafRow leaf[kLeafCap];         // the leaves' PLE rings (kernels.h leaf_ring)
    ple::Row prow[kRows];
    AcceptSlot acc[kWS];
    kern::DraftCommitRow drow[kRows];   // ring and position of every window row
    int32_t hfull[kRows];           // stage-2 head (head2): 1 = the row needs the full two-plane pass (logprobs)
    int32_t hk[kRows];              // stage-2 head: the row's own top-k (greedy rows without penalties: 1)
    kern::DraftSample dsamp[kWS];   // speculative sampling: per drafted slot, draw the drafts from q (WindowIn::spec)
};
static_assert(offsetof(Control, ids) % 16 == 0 && offsetof(Control, gslot) % 16 == 0 && offsetof(Control, prow) % 16 == 0);

// Per-chunk values of the prompt path (A16), mapped, copied to device memory by the chunk graph's first kernel.
// Images (docs/design/vision.md 2, 3): ids >= kVocab name row id - kVocab of the staging rows (emb_x) instead of an
// embedding row; pos3_on = 1: the QSA prep kernel takes every row's own and group-start (t, h, w) from pos3
// (mrope.h kPos3Words) instead of pos + qslot delta.
struct ChunkControl {
    int32_t nrows;                  // live rows of the chunk
    int32_t tap_off;                // taps of row r go to ring tap row r + tap_off (if in [0, kRingTapRows))
    int32_t pos3_on;                // 1: the rows' positions are pos3's (a media span touches the chunk)
    int32_t pad[13];
    gdn::Slot gslot[1];
    qsa::Slot qslot[1];
    int32_t ids[kMaxChunk];
    ple::Row prow[kMaxChunk];
    int32_t pos3[kMaxChunk][kPos3Words];
};
static_assert(offsetof(ChunkControl, ids) % 16 == 0 && offsetof(ChunkControl, prow) % 16 == 0 &&
              offsetof(ChunkControl, pos3) % 16 == 0);

// The lazy GDN commit's flush (README "Lazy GDN commit"): one entry per slot whose kept rows still wait (nrows 0,
// pkeep > 0), mapped, copied to device memory by the flush graph's first kernel. Indexed 0.. (not by slot).
constexpr int kFlushSlots = 64;   // = the largest opt.slots
struct FlushControl {
    gdn::Slot gslot[kFlushSlots];
};

// The ring commit after a chunked prompt: rows of call c are drow[32 c ..], cnt[c] of them live.
struct RingControl {
    int32_t cnt[kRingCalls];
    kern::DraftCommitRow drow[kRingTapRows];
};

// What the head writes for the host and the accept (mapped), row-major per window row.
struct HeadHost {
    int32_t argmax[kRows];
    float max_logit[kRows];
    float lse[kRows];
    int32_t top_id[kRows * kTopK];
    float top_logit[kRows * kTopK];
    float top_logprob[kRows * kTopK];
};

// Debug taps (device): what step_debug copies back (row 0 of a 1-row pass).
struct Taps {
    float* stream0;   // [8192]
    float* R;         // [40][8192] streams before layer l's MoE write
    float* Y;         // [40][2048] layer l's MoE output
    float* w_attn;    // [40][4]
    float* w_mlp;     // [40][4]
    float* idx;       // [40][8] (int bits)
    float* wts;       // [40][8]
    float* h;         // [2048]
};

struct GdnLayer {
    bool fused = false;
    bool k8 = false;                          // stage 2 (kStageGdn): in8 and out8 replace in and out
    bool w4 = false;                          // dense_w4: in is an NVFP4 (K3) matrix, in8 unused (out: out.fmt nvfp4,
                                              // or out8 with NIBBLER_W4_SKIP=gdn_out; k8: in8 or out8 has weights)
    kern::K8Matrix in8{}, out8{};
    kern::ProdMatrix in;                      // fused [a; b; qkv; z]
    kern::ProdMatrix a, b, qkv, z;            // when the four are not contiguous
    kern::K8Matrix a8{}, b8{}, qkv8{}, z8{};   // MiniCPM only: K8 forms of the four separate in_proj parts
    kern::ProdMatrix out;
    gdn::Layer L{};
    gdn::Layer Lc{};                          // the prompt chunk form (gdn::chunk)
    gdn::Layer Lf{};                          // the flush form (window kernel on FlushControl entries)
};

struct QsaLayer {
    kern::ProdMatrix q, k, v, ik, o;
    // stage 2 (kStageAttnQ/K/V/O): each of q8, k8m, v8, o8 that has weights (w != nullptr) replaces q, k, v, o
    kern::K8Matrix q8{}, k8m{}, v8{}, o8{};
    qsa::Layer L{};
    qsa::Layer Lc{};                          // the prompt chunk form (qsa::prompt)
};

// Score mode: per-chunk inputs and outputs in mapped memory, chunk_cap rows (design A7).
struct ScoreIo {
    int32_t* ctl = nullptr;      // [0] has_gather, [1 + b] live rows of head block b
    int32_t* next = nullptr;     // [cap]
    int32_t* gather = nullptr;   // [cap][kScoreTop]
    int32_t* top_id = nullptr;   // [cap][kScoreTop]
    float* top_lp = nullptr;     // [cap][kScoreTop]
    float* rest = nullptr;       // [cap]
    float* next_lp = nullptr;    // [cap]
    float* g_lp = nullptr;       // [cap][kScoreTop]
    float* g_rest = nullptr;     // [cap]
    int32_t* force = nullptr;    // [kLayers][cap][8] routed experts to use (row r: -1 at [r][0] = its own choice)
    int32_t* experts = nullptr;  // [kLayers][cap][8] the routed experts every row used
};
static_assert(kScoreTop == kScoreK);
constexpr int kScoreBlocks = kChunkBuckets[kChunkBucketCount - 1] / kScoreBlock;
// ScoreIo::ctl: [0] has_gather, [1 + b] live rows of head block b, [kScoreSub + q] live rows of 32-row group q
constexpr int kScoreSub = 1 + kScoreBlocks, kScoreCtlWords = 320;
static_assert(kScoreSub + kChunkBuckets[kChunkBucketCount - 1] / 32 <= kScoreCtlWords);

// Stage 2 per layer (convert_stage2): the model layers whose o_proj (kStageAttnO) and shared expert (kStageShared)
// become K8, bit l = layer l. o_proj: attention layers 3, 7, 23, 27, 31, 35, 39 (not 11, 15, 19); shared: 0..19.
constexpr uint64_t kAttnOLayers = (1ull << 3) | (1ull << 7) | (1ull << 23) | (1ull << 27) | (1ull << 31) | (1ull << 35) | (1ull << 39);
constexpr uint64_t kSharedLayers = (1ull << 20) - 1;
// dense_w4 defaults (2026-12-09, branch pr-w4def; src/engine/README.md "dense_w4"): the hashes of our own GPTQ side
// files for every dense_w4 matrix (CoreOptions::w4_file; either one is accepted) and the matrix types the gate keeps
// K8 / BF16 (tests/gate, src/kern/prod README "W4 defaults"). Both files pass the gate with this skip list.
struct W4Known { const char* sha; const char* what; };
constexpr W4Known kW4Known[] = {
    // fitted 2026-12-09 on a corpus that is not published; this machine's file, the fastest on new code
    {"41af76fd3ac89f615076513b78aaef3896560e353fb019b520fde64052456bf3", "own corpus 2026-12-09"},
    // fitted 2026-12-10 on publishable text only (tools/w4cal corpus v1); the file the release ships, 6-10 % slower on
    // C# / JS new code (src/kern/prod README "W4 side file from public text")
    {"5c2bc46f42e4836af9ee2988d58f532e0ede9373112c968990c3d8aa89870417", "public text 2026-12-10"},
};
constexpr const char* kW4DefaultSkip = "gdn_out,shared,attn_o@11,attn_o@15,attn_o@19";

// Auto KV pool (CoreOptions::kv_gib 0, the server's default; 2026-12-10, branch pr-kvauto): the conversation cache keeps
// idle conversations in the pool until it is full, so its size decides how many long conversations resume in ~60 ms
// instead of a cold read (4 GiB = 197,376 tokens for all of them; five conversations of 47K tokens pushed the first
// out). The pool starts at the minimum and takes the free share above the block and the reserve (the display's
// surfaces and the driver's reserve, ~2.3 GiB of a 32 GiB share, plus room for other programs), up to the maximum:
// a 32 GiB share keeps 4 GiB, a 64 GiB share gets 16 (789,504 tokens). With a larger pool more conversations stay,
// so the auto snapshot count doubles when the free RAM has room for it.
// When even the minimum does not fit, the pool gives way down to the floor: the vision tower and its picture cache
// (1.7 GiB, loaded before the engine) leave a 32 GiB share too little for a 4 GiB pool. The headroom is what the
// driver keeps beyond what the adapter counter shows: 2026-12-11, 32 GiB share with images, a 28.69 GiB block with
// 0.43 GiB of the free share left over spilled 0.33 GiB, so ~0.76 GiB; 1 GiB keeps a margin.
constexpr double kKvAutoMinGiB = 4.0;
constexpr double kKvAutoMaxGiB = 16.0;
constexpr double kKvAutoReserveGiB = 6.0;
constexpr double kKvAutoFloorGiB = 1.0;
constexpr double kKvAutoHeadroomGiB = 1.0;
constexpr int kSnapAuto = 32;
constexpr int kSnapAutoLarge = 64;

kern::ProdMatrix bf16_matrix(const void* w, int M, int K) {
    return kern::ProdMatrix{kern::WFmt::bf16, M, K, kern::prod_chains(kern::WFmt::bf16, M, K), w, nullptr, 1.f};
}

// NIBBLER_DRAFT_VOCAB=N: the drafter screens only N hot ids (src/kern/draft README "Hot vocabulary"); 0: all ids;
// unset: kDraftVocabDefault (2026-12-09: 128K keeps code AL unchanged and covers other languages better than 96K).
constexpr int kDraftVocabDefault = 131072;
constexpr int kHeadApproxDefault = 128;
int draft_vocab_env() {
    const char* e = std::getenv("NIBBLER_DRAFT_VOCAB");
    return e && *e ? std::max(std::atoi(e), 0) : kDraftVocabDefault;
}
// NIBBLER_DRAFT_EXTRA=0: the hot screen does not also score the prompt's ids outside the hot set (src/kern/draft
// README "Prompt ids outside the hot set"); default on.
bool draft_extra_env() {
    const char* e = std::getenv("NIBBLER_DRAFT_EXTRA");
    return !(e && std::string_view(e) == "0");
}
// NIBBLER_DRAFT_VOCAB_ORDER=<file>: int32 ids, most wanted first (experiments); unset: src/kern/draft/hot_vocab.inc.
std::vector<int> draft_vocab_order() {
    std::vector<int> v;
    const char* e = std::getenv("NIBBLER_DRAFT_VOCAB_ORDER");
    if (!e || !*e) return v;
    if (FILE* f = std::fopen(e, "rb")) {
        int x;
        while (std::fread(&x, 4, 1, f) == 1) v.push_back(x);
        std::fclose(f);
    }
    return v;
}

}  // namespace

struct Core::Impl {
    CoreOptions opt;
    gpu::DeviceInfo dev;
    std::unique_ptr<gpu::Arena> arena;
    gpu::Stream stream;
    std::unique_ptr<load::Weights> w;
    gpu::DoneWord done;
    std::string report;
    double load_s = 0, relayout_s = 0, convert_s = 0;
    unsigned stage2g = 0;                     // stage-2 groups in effect (kStage*)
    int moe_yfmt = kern::kMoeYf32;            // the y format the MoE prompt scratch is sized for (moe_y: f16)
    double k8_freed = 0;                      // BF16 bytes the int8 forms no longer use (left in place)
    bool w4 = false;                          // dense_w4 (kStageDenseW4): the K8 groups as NVFP4 (convert_w4)
    double w4_k8 = 0, w4_bytes = 0;           // dense_w4: bytes per pass of those matrices as K8 and as NVFP4
    double w4_bf16 = 0;                       // dense_w4: of those, matrices that were BF16 (v, index q/k, o 11/15/19): BF16 bytes
    int w4_count = 0, w4_file_count = 0;
    int w4_kept = 0;                          // dense_w4: matrices NIBBLER_W4_SKIP keeps K8 (w4_skip)
    std::string w4_skip_list;                 // dense_w4: the skip list in effect (NIBBLER_W4_SKIP or kW4DefaultSkip)
    // prompt_k8 (CoreOptions::prompt_k8, NIBBLER_PROMPT_K8; 2026-12-09, branch pr-promptk8): the dense_w4 matrices
    // that were K8 keep that form too (behind their NVFP4 bytes, in the same BF16 tensor: no extra memory); prompt
    // chunks run K8 (+ dense_a8), windows and score mode NVFP4 (NIBBLER_SCORE_FORM=prompt: score mode on K8, gate)
    bool prompt_k8 = false, score_k8 = false;
    // prompt_k8_min (2026-12-10, branch pr-k8min): reads shorter than this run NVFP4 chunks (g_chunk4 / g_part4, the
    // windows' bits). K8 saves ~5 % of the read, a few ms below 4K tokens, while a short prompt read on K8 changes
    // the text the model writes and measured 4 % fewer drafter tokens per round on new code (9 texts, A B B A).
    int k8_min = 0, chunk4_graphs = 0;
    int pk8_count = 0;                        // matrices with both forms
    double pk8_bytes = 0;                     // their K8 bytes (per prompt pass)
    bool w4_skip_env = false;                 // ... from NIBBLER_W4_SKIP
    // dense_w4 side file (NIBBLER_W4_FILE, w4_open): calibrated NVFP4 values of the dense matrices
    std::unique_ptr<model::TensorIndex> w4_index;
    std::FILE* w4_fp = nullptr;
    std::string w4_note;                      // what came from where (startup report)
    struct W4Part {
        std::string name;                     // tensor prefix in the side file; empty: RTN from the BF16 rows
        int rows = 0;
    };
    // dense_w4 calibration (NIBBLER_W4_HESS=<dir>, debug, default off): H = X^T X (f32, upper 128-tiles) of every
    // dense_w4 matrix input over the prompt chunks' rows; hess_dump writes them to <dir>
    struct Hess {
        int layer = 0, K = 0;
        const char* what = "";               // gdn_in, gdn_out, attn_in (q / k / v / index q/k), attn_o, sh_in, sh_down
        float* H = nullptr;                  // [K][K] device
    };
    std::vector<Hess> hess;
    std::string hess_dir;
    unsigned long long* hess_n = nullptr;     // [hess.size()] rows accumulated (device)
    // index into hess (-1: not captured) of layer l's input (0), output-projection input (1), shared expert input (2)
    // and shared expert down input hs (3)
    int hess_at[kLayers][4];
    int mc_hess_head = -1;   // MiniCPM only: index of the lm_head input Hessian (layer kLayers, "head_in")
    Result<void> hess_init();
    bool null_weight = false;
    kern::Head2 head2m{};                     // stage 2 (kStageHead): lm_head as two int16 planes + this table
    float2* head2_table = nullptr;
    double hc_e4_bytes = 0;                   // stage 2 (kStageHc): bytes of the 81 modules' reads after conversion                 // NIBBLER_GATE_NULL: one weight changed by one ulp (gate noise floor)
    // score mode (A7)
    float* slogits = nullptr;                 // [kScoreBlock][kVocab]
    ScoreIo sio{}, sio_dev{};
    gpu::Graph g_score[kChunkBucketCount];

    // layers
    std::vector<model::LayerKind> kind;
    hc::Module hc_attn[kLayers]{}, hc_mlp[kLayers]{}, hc_mixer{};
    int gdn_index[kLayers]{}, qsa_index[kLayers]{};
    std::vector<GdnLayer> gdn;                // 30
    std::vector<QsaLayer> qsa;                // 10
    kern::MoeLayer moe[kLayers]{};
    kern::ProdMatrix ple_key, ple_value;
    ple::Gather ple_gather{};
    ple::Mix ple_mix{};
    const void* lm_head = nullptr;
    const uint16_t* embed = nullptr;
    // MiniCPM-V 4.7 text (docs/minicpm): plain residual dataflow, dense causal attention, NVFP4 shared experts.
    bool minicpm = false;
    int vocab_ = kVocab;                      // runtime vocab (kVocabMc for MiniCPM)
    int mc_cap = 0;                           // rows the mc_* buffers hold (chunk_cap, or kMaxWindow)
    float *mc_h = nullptr, *mc_x = nullptr;   // [cap][2048] residual stream, normed input
    float *mc_q = nullptr, *mc_gate = nullptr, *mc_r = nullptr;   // [cap][4096] rot. queries, gates, block output
    float *mc_g = nullptr, *mc_u = nullptr, *mc_hs = nullptr;     // [cap][512] shared expert rows
    float *mc_sd = nullptr, *mc_y = nullptr;  // [cap][2048] shared down output, MoE output
    uint16_t* mc_x16 = nullptr;               // [cap][4096] x16 scratch of the chunk products (prod_rows tiles)
    float *mc_zv = nullptr;                   // [cap] shared gate scalars
    int *mc_pos = nullptr, *mc_state = nullptr;   // [cap] dense attention row positions/states
    float *mc_part = nullptr, *mc_part_ml = nullptr;   // flash-decoding partials (window rows, dense.h)
    uint16_t* mc_w16 = nullptr;   // [kMaxWindow][4096] f16(bf16(x)) rows of the W4 window products
    double* mc_inv = nullptr;                 // 32 rotary frequencies
    const void* mc_zero_gu = nullptr;         // [1024][2048] BF16 zeros (moe's shared path adds exactly 0)
    const void* mc_zero_dn = nullptr;         // [2048][512] BF16 zeros
    const uint16_t* mc_inln[kLayers]{};       // input_layernorm per layer
    const uint16_t* mc_postln[kLayers]{};     // post_attention_layernorm per layer
    const uint16_t* mc_finln = nullptr;       // final norm
    float* mc_tap = nullptr;                  // [kLayers][kH] row-0 residual per layer (minicpm debug, opt.debug)
    kern::ProdMatrix mc_head{};               // lm_head as M=vocab_ BF16
    kern::K8Matrix mc_head8{};                // MiniCPM only: K8 form of lm_head (converted in place)
    bool mc_w4 = false;   // MiniCPM only: a calibrated dense_w4 side file is open (w4_index / w4_fp)
    bool mc_k8f = false;   // MiniCPM only: a calibrated int8 (K8) side file is open (w4_index / w4_fp too)
    bool mc_k8_attn_skip = false;   // MiniCPM only: NIBBLER_MC_K8_SKIP left the attention matrices BF16
    std::string mc_k8_name;   // MiniCPM only: tensor being converted from the int8 side file (convert)
    bool mc_k8_gdn = false, mc_k8_head = false;   // MiniCPM only: K8 groups in effect (NIBBLER_MC_K8)
    bool mc_k8_gab = false, mc_k8_gqkvz = false, mc_k8_gout = false;   // MiniCPM only: GDN K8 sub-parts
    kern::ProdMatrix mc_sh_gu[kLayers]{}, mc_sh_up[kLayers]{}, mc_sh_dn[kLayers]{};   // shared NVFP4
    struct McAttn {
        dense::Layer w, c;   // window form (q/k/v buffers) and chunk form (cproj)
    };
    McAttn mc_attn[kLayers]{};

    // row buffers, [kRows][..] each
    float *R = nullptr, *X = nullptr, *Y = nullptr, *Wv = nullptr;
    float *proj = nullptr, *qs = nullptr, *stage = nullptr, *r = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *ik = nullptr, *qn = nullptr, *iq = nullptr, *scores = nullptr;
    int32_t* sel = nullptr;
    uint32_t* hist = nullptr;
    float *part_o = nullptr, *part_ml = nullptr, *rwin = nullptr, *u = nullptr;
    void* moe_base = nullptr;
    kern::MoeScratch moe_s{};
    uint16_t* ple_e = nullptr;
    // 16-bit copies of the product inputs for windows of kX16Rows rows and more (prod.h XFmt::x16: above 8 rows the f32
    // rows, read by every tile from L2, slow the products down): X16 = bf16(mixed) of the attention reads, Z16 =
    // bf16 of the GDN output r / the attention output u. The same values as the rounding inside the products (A1).
    uint16_t *X16 = nullptr, *Z16 = nullptr;
    uint16_t* X16h = nullptr;                 // dense_w4: f16(mixed) of the attention reads (the NVFP4 in-projections)
    // dense_a8 (kStageDenseA8): int8 activation rows + their scales for the K8 products, windows (Q8 [kRows][4096],
    // QS) and prompt chunks (cq8 [chunk_cap][4096], cqs); a8_out: also out_proj / o_proj. a8g: a power-of-two scale
    // per 32 values (k8.h prod8g, the default: QS / cqs [rows][128]); NIBBLER_A8_GROUP=row: one scale per row
    // (prod8a8, QS / cqs [2 rows]).
    bool a8 = false, a8_out = true, a8_gate = true, a8_shared = false, a8g = true;
    int8_t *Q8 = nullptr, *cq8 = nullptr;
    float *QS = nullptr, *cqs = nullptr;
    float *ple_K = nullptr, *ple_V = nullptr, *ring = nullptr;
    void *ple_work = nullptr, *hc_work = nullptr, *head_scratch = nullptr;
    float* logits = nullptr;                  // [kRows][kVocab]
    float* gdn_state = nullptr;               // [slots][30][kStateFloats]
    uint8_t* kv_pool = nullptr;
    int kv_pages = 0;
    bool kv_auto = false;                     // CoreOptions::kv_gib 0: the pool sized from the free share (kKvAuto*)
    bool kv8 = false;                         // stage-2 group kv8: int8 KV pages (qsa.h), fixed at start
    int kvq = 0;                              // gate emulation of kv8 in BF16 pages (NIBBLER_KV8_EMU=<group>), 0 = off
    size_t page_b = qsa::kPageBytes;          // bytes of one KV page in this format
    float* tail = nullptr;                    // [slots][kTailFloats]
    int32_t* force_dev = nullptr;             // device view of the forced routing (debug graph)
    Taps taps{};
    int ld_scores = 0, ld_pages = 0;
    // test hooks
    float *snap_gdn = nullptr, *snap_tail = nullptr;   // [slots][..]
    uint8_t* snap_ring = nullptr;             // [slots][ring kv + tags] (drafter)
    unsigned long long* hash_acc = nullptr;   // device [8]
    struct Saved {
        bool valid = false;
        int pos = 0, prev1 = 0, prev2 = 0;
        int delta = 0, media_end = 0;
    };
    std::vector<Saved> saved;

    // DFlash 2 (design section 7); DSpark for MiniCPM (docs/minicpm/05) shares the rings, taps and accept.
    bool drafter = false;
    bool dspark = false;                      // drafter_dir holds a DSpark checkpoint (MiniCPM only)
    kern::DsModel dsmodel{};
    void* ds_scratch = nullptr;
    int32_t* ds_count_host = nullptr;         // mapped [kWS]: the DSpark confidence cut per drafted slot
    int32_t* ds_count_dev = nullptr;
    size_t ring_kv_bytes() const { return dspark ? kern::kDsRingKvBytes : kern::kDraftRingKvBytes; }
    kern::DraftModel dmodel{};
    kern::DraftRings rings{};
    void* draft_scratch = nullptr;
    void* draft_screen = nullptr;             // NVFP4 head screen of the fast drafter (src/kern/draft README)
    int32_t* extra_host = nullptr;            // mapped [slots][kDraftExtra] + [slots]: each slot's prompt ids outside
    int32_t* extra_dev = nullptr;             // the hot set (DraftModel::extra; null: off, NIBBLER_DRAFT_EXTRA=0)
    std::vector<char> hot_host;               // [vocab] 1: the drafter's screen holds the id
    int head_approx = 0;                      // NIBBLER_HEAD_APPROX=C: the approximate stage-2 head (head2.h Head2::approx)
    void* head_screen = nullptr;              // its NVFP4 copy of the whole head (draft_screen_bytes(0), 286 MB)
    float* dtaps = nullptr;                   // [kRows][kTapLd] the window's taps (f16 with the NVFP4 drafter, f32 else)
    float* taps_ring = nullptr;               // [kRingTapRows][kTapLd] taps of a chunked prompt's last positions (same)
    int32_t* ring_end = nullptr;              // device [slots]: written by accept
    int32_t* dslot = nullptr;                 // device [kWS][4]: DraftSlot of the next block, written by accept
    kern::DraftQ* qtab = nullptr;             // device [slots]: the sampled drafts' q rows (speculative sampling)
    int32_t spec_src = 0;                     // NIBBLER_SPEC_Q: 0 lattice (default), 1 head values (measurement)
    float spec_qtemp = 0.8f;                  // NIBBLER_SPEC_QT: q's temperature as a multiple of the request's
    int32_t* dout_ids_host = nullptr;         // mapped [kWS][7]
    int32_t* dout_ids_dev = nullptr;
    float* dout_q_host = nullptr;             // mapped [kWS][7]
    float* dout_q_dev = nullptr;
    int32_t* dout_alt_host = nullptr;         // mapped [kWS][kDraftAlt]: the first position's alternatives (tree)
    int32_t* dout_alt_dev = nullptr;
    float* dout_altq_host = nullptr;          // mapped [kWS][kDraftAlt]
    float* dout_altq_dev = nullptr;

    // prompt chunks (design A16): buffers for chunk_cap rows
    int chunk_cap = 0, chunk_graphs = 0;
    float *cR = nullptr, *cX = nullptr, *cY = nullptr, *cWv = nullptr, *cproj = nullptr;
    float *cqn = nullptr, *ciq = nullptr, *cscores = nullptr, *crwin = nullptr;
    int32_t* csel = nullptr;
    uint32_t* chist = nullptr;
    uint16_t* cx16 = nullptr;                 // [chunk_cap][4096] 16-bit product inputs
    unsigned* cgate = nullptr;                // [30][64] GDN row-gate words: scan progress [32], out_proj exits [1]; dense_a8: quantization progress [40..55], exits [56]
    bool gdn_gate = false;
    uint16_t* cple_e = nullptr;
    uint16_t* emb_x = nullptr;                // [chunk_cap][2048] BF16: a chunk's image rows (ids >= kVocab, vision.md 2)
    float *cple_K = nullptr, *cple_V = nullptr;
    void *hc_cwork = nullptr, *moe_pbase = nullptr;
    kern::MoePromptScratch moe_ps{};
    int ctile = 256;                          // QSA score / select tile rows
    ChunkControl* cctl = nullptr;             // mapped host view
    ChunkControl* cctl_dev = nullptr;
    ChunkControl* cctl_gpu = nullptr;         // device copy
    RingControl* rctl = nullptr;
    RingControl* rctl_dev = nullptr;
    RingControl* rctl_gpu = nullptr;
    FlushControl* fctl = nullptr;             // mapped host view (lazy GDN commit)
    FlushControl* fctl_dev = nullptr;
    FlushControl* fctl_gpu = nullptr;         // device copy

    // mapped
    Control* ctl = nullptr;                   // host view; ctl_dev for kernels
    Control* ctl_dev = nullptr;
    Control* ctl_gpu = nullptr;               // device copy, made by each round's first kernel: what the kernels read
    int32_t* pages_host = nullptr;            // [slots][ld_pages]
    int32_t* pages_dev = nullptr;
    HeadHost* head_host = nullptr;
    HeadHost* head_dev = nullptr;
    AcceptOut* acc_host = nullptr;            // [kWS]
    AcceptOut* acc_dev = nullptr;
    int32_t* history_host = nullptr;          // [slots][max_context] tokens by position (device penalties)
    int32_t* history_dev = nullptr;
    int32_t* force_host = nullptr;            // [40][8], mapped; force_dev points at its device view
    int32_t* xstat_host = nullptr;            // NIBBLER_TRIM_STATS: [40][32][8] every row's experts, mapped
    int32_t* xstat_dev = nullptr;

    // graphs: per bucket the prompt form (no head), the full round (head, accept, commits) and the full round with
    // the drafter block for 1, up to 4 and up to 8 slots; per chunk bucket the prompt chunk, whole and in parts; the
    // ring commit after a chunked prompt (1 .. 64 calls)
    gpu::Graph g_body[kBucketCount], g_full[kBucketCount], g_draft[kBucketCount], g_debug;
    gpu::Graph g_dtier[kDraftTiers][kBucketCount];   // tiers 1..: the drafter block for 2..4, 5..8, 9..16 slots
    int draft_tiers = 1;                      // tiers built (the slots and multi_draft decide)
    gpu::Graph g_chunk[kChunkBucketCount], g_ring[kRingGraphs];
    gpu::Graph g_part[kChunkBucketCount][kChunkParts];
    gpu::Graph g_chunk4[kChunkBucketCount], g_part4[kChunkBucketCount][kChunkParts];   // prompt_k8_min: NVFP4 chunks
    gpu::Graph g_flush;                       // the lazy GDN commit's flush: 30 window kernels on FlushControl
    // Lazy GDN commit (README "Lazy GDN commit"): every window stages its rows in buffer stage_buf ^ 1 of the double
    // buffer; the kept rows of the last window wait in buffer stage_buf until the slot's next window (or a flush)
    // replays them. Invariant: every pending row is from the last window (fill() flushes the others into it).
    int stage_buf = 0;
    bool have_parts = false, have_multi = false;
    int ws = kWS;                             // slot entries the round kernels look at: min(slots, kWS)
    int leaf_cap = 0;                         // leaves a window may hold: min(2 ws, kLeafCap); QSA entries <= kQsaSlots
    uint8_t* leaf_kv = nullptr;               // QSA cells of the leaves, qsa::kLeafKvBytes per layer
    size_t kernels_full = 0;

    // slots
    struct SlotState {
        int pos = 0;
        int prev1 = ple::kEos, prev2 = ple::kEos;
        std::vector<int> pages;     // one reference each (design A17)
        // lazy GDN commit: kept rows of the slot's last window not yet in its GDN state (gdn::Slot pkeep, prow0, palt)
        int pkeep = 0, prow0 = 0, palt = 1;
        // images (docs/design/vision.md 3): text cells sit at cell + delta (qsa::Slot::delta of every window entry);
        // media_end: the end of the last span read, a window row's group start must not lie below it
        int delta = 0, media_end = 0;
    };
    std::vector<SlotState> slot;
    std::vector<int> free_pages;
    std::vector<int> page_ref;      // [kv_pages]

    // snapshots (design A17): pinned mapped host pool
    uint8_t* snap_pool = nullptr;
    size_t snap_bytes = 0;
    size_t snap_off_tail = 0, snap_off_ple = 0, snap_off_dkv = 0, snap_off_dtag = 0;
    std::vector<SnapshotInfo> snap_info;

    // the step-wise prompt read (prompt_start / prompt_run)
    struct PromptJob {
        int slot = -1;
        std::vector<int32_t> tokens;
        int i = 0;          // tokens whose chunks are complete
        int part = 0;       // next part of the current chunk (0: the chunk has not started)
        int c = 0, b = 0;   // rows and bucket of the current chunk
        int end = 0, ring_base = 0;
        bool w4 = false;    // prompt_k8_min: this read runs the NVFP4 chunk graphs
        // images (MediaPlan): every span of the sequence and its device rows; empty: text only
        std::vector<MediaSpan> spans;
        std::vector<const uint16_t*> rows;
    } job;
    bool have_logits = false;
    int logit_rows = 0, last_bucket = 0;
    double launch_us = 0, wait_us = 0;

    // byte model per family
    double fam_bytes[kFamilies]{};
    int fam_kernels[kFamilies]{};

    Result<void> init();
    Result<void> check_ram(const load::LoadPlan& plan);
    void snap_layout();
    Result<void> layout(bool dry, size_t* total);
    Result<void> relayout();
    Result<void> convert_stage2();
    // gu8: the parts are gate and up of the shared expert, rows interleaved by 8 (moe_interleave_gate_up) on the device
    Result<void> convert_w4(const kern::ProdMatrix& m, kern::ProdMatrix* out, const std::vector<W4Part>& parts = {},
                            bool gu8 = false);
    Result<void> w4_open();
    bool w4_skip(std::string_view type, int layer) const;
    std::string w4_skip_note() const;
    Result<bool> w4_side(const kern::ProdMatrix& m, const std::vector<W4Part>& parts, kern::ProdMatrix* out, bool gu8);
    Result<void> do_score(int s, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                          std::span<const uint8_t> force, ScoreRows* out, const MediaPlan* media = nullptr);
    Result<void> describe_layers();
    Result<void> record(int rows, bool full, bool debug, unsigned families, int draft_slots = 0);
    Result<void> record_chunk(int rows, int l0 = 0, int l1 = kLayers, bool score = false, bool nv4 = false);
    Result<void> record_ring(int calls);
    Result<void> record_flush();
    // Lazy GDN commit: replays the pending rows of slot s (-1: of every slot) into its GDN state, so the state holds
    // every committed row (before anything reads the state directly: snapshots, fingerprints, prompt chunks).
    Result<void> flush(int s);
    Result<void> map_pages(int s, int upto);
    int alloc_page();
    void release_page(int p);
    Result<void> do_prompt(int s, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, int nv4 = -1);
    Result<void> job_start(int s, std::span<const int32_t> tokens, int nv4 = -1, const MediaPlan* media = nullptr);
    void extra_add(int s, std::span<const int32_t> tokens);
    Result<void> job_fill_chunk(int cap);
    void job_end_chunk();
    Result<void> job_ring();
    Result<void> job_run(int parts, int* read, bool* finished);
    Result<void> do_snapshot_save(int s, int e);
    Result<void> do_resume(int s, int e, std::span<const int32_t> history, std::span<const int> pages, bool adopt);
    Result<void> launch(const gpu::Graph& g);
    Result<int> fill(std::span<const WindowIn> in, Mode mode);
    void collect(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out);
    Result<void> run_window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, const gpu::Graph* g);
    Result<void> do_reset(int s);
    Result<void> do_profile(int s, int reps, Profile* out);
    Result<void> do_fingerprint(int s, Fingerprint* out);
    void read_row(int row, StepResult* out) const;
    // Tests: the slot's drafter ring (cells and tags) to (save) or from its snapshot.
    Result<void> copy_ring(int s, bool save) {
        uint8_t* kv = reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * ring_kv_bytes();
        uint8_t* tg = reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes;
        uint8_t* sk = snap_ring + static_cast<size_t>(s) * (ring_kv_bytes() + kern::kDraftRingTagBytes);
        uint8_t* st = sk + ring_kv_bytes();
        FP4_CUDA(cudaMemcpyAsync(save ? sk : kv, save ? kv : sk, ring_kv_bytes(), cudaMemcpyDeviceToDevice, stream.get()));
        FP4_CUDA(cudaMemcpyAsync(save ? st : tg, save ? tg : st, kern::kDraftRingTagBytes, cudaMemcpyDeviceToDevice, stream.get()));
        return {};
    }
};

// ------------------------------------------------------------------------------------------------ start-up

Result<void> Core::Impl::init() {
    const auto t0 = Clock::now();
    trace_phase("gpu start");
    auto d = gpu::start();
    if (!d) return std::unexpected(d.error());
    dev = *d;
    if (opt.slots < 1 || opt.slots > 64) return fail("slots must be 1..64, not {}", opt.slots);
    if (opt.max_context < 256 || opt.max_context % 256) return fail("max_context must be a multiple of 256");
    load::LoadOptions lo;
    lo.main_dir = std::filesystem::path(opt.model_dir);
    drafter = opt.drafter;
    if (drafter) lo.drafter_dir = std::filesystem::path(opt.drafter_dir);
    else lo.drafter_dir.clear();
    chunk_cap = 0;
    for (int b = 0; b < kChunkBucketCount; ++b)
        if (kChunkBuckets[b] <= opt.prompt_chunk) chunk_cap = kChunkBuckets[b], chunk_graphs = b + 1;
    if (opt.prompt_chunk > 0 && chunk_cap != opt.prompt_chunk)
        return fail("prompt_chunk must be 0 or one of 64, 256, 1024, 4096, 8192, not {}", opt.prompt_chunk);
    ctile = std::min(256, std::max(chunk_cap, 1));
    ws = std::min(opt.slots, kWS);   // a window holds distinct slots < opt.slots: kernels never look further
    leaf_cap = std::min(2 * ws, kLeafCap);
    have_multi = drafter && opt.multi_draft;
    draft_tiers = 1;
    if (have_multi)   // tier t serves kDraftTier[t - 1] + 1 .. kDraftTier[t] slots
        while (draft_tiers < kDraftTiers && kDraftTier[draft_tiers - 1] < std::min(opt.slots, kMaxWindowSlots)) ++draft_tiers;
    have_parts = chunk_cap > 0 && opt.chunk_parts;
    static_assert(kLayers % kChunkParts == 0);
    if (opt.snapshots < -1 || opt.snapshots > 4096) return fail("snapshots must be -1 (auto) or 0..4096, not {}", opt.snapshots);
    const bool snap_auto = opt.snapshots < 0;
    if (snap_auto) opt.snapshots = kSnapAuto;   // more below if the KV pool grows and the RAM has room
    stage2g = (opt.stage2 < 0 ? stage2_from_env() : static_cast<unsigned>(opt.stage2)) & (kStageAvailable | kStageDenseA8 | kStageDenseW4);
    a8 = (stage2g & kStageDenseA8) != 0;
    w4 = (stage2g & kStageDenseW4) != 0;
    // NIBBLER_HEAD_APPROX=C (src/kern/head README "Approximate head"): the stage-2 head screens with an NVFP4 copy of the
    // head and takes every result from the exact values of the C best screened ids; default 128 (since 2026-12-09, the
    // user's decision), 0: the exact head. Requests that want logprobs and score mode always use the exact head.
    head_approx = kHeadApproxDefault;
    if (const char* e = std::getenv("NIBBLER_HEAD_APPROX"); e && *e) {
        head_approx = std::atoi(e);
        if (head_approx < 0 || head_approx > kern::kHead2ApproxMax)
            return fail("NIBBLER_HEAD_APPROX: {} (0..{})", e, kern::kHead2ApproxMax);
    }
    FP4_TRY(w4_open());   // may switch dense_w4 off (no valid side file): before anything is sized for it
    if (opt.prompt_k8 >= 0) prompt_k8 = w4 && opt.prompt_k8 > 0;
    else {
        const char* e = std::getenv("NIBBLER_PROMPT_K8");
        prompt_k8 = w4 && !(e && std::string_view(e) == "0");
    }
    k8_min = opt.prompt_k8_min;
    if (k8_min < 0) {
        k8_min = kPromptK8MinDefault;
        if (const char* e = std::getenv("NIBBLER_PROMPT_K8_MIN"); e && *e) {
            char* end = nullptr;
            const long nv = std::strtol(e, &end, 10);
            if (*end || nv < 0 || nv > (1 << 24)) return fail("NIBBLER_PROMPT_K8_MIN: {} (tokens, 0 = K8 for every read)", e);
            k8_min = static_cast<int>(nv);
        }
    }
    if (const char* e = std::getenv("NIBBLER_SCORE_FORM"); e && *e) {
        if (std::string_view(e) != "prompt" && std::string_view(e) != "decode")
            return fail("NIBBLER_SCORE_FORM: {} (prompt, decode)", e);
        score_k8 = prompt_k8 && std::string_view(e) == "prompt";
    }
    if (const char* e = std::getenv("NIBBLER_A8_OUT"); e && std::string_view(e) == "0") a8_out = false;
    if (const char* e = std::getenv("NIBBLER_A8_GATE"); e && std::string_view(e) == "0") a8_gate = false;
    // the shared expert on W8A8 too (src/kern/moe): +1.5 % per MoE block in prompt chunks, +2-3 us per layer in
    // decode rounds of 1-4 rows (two more small kernels), so off unless NIBBLER_A8_SHARED=1 (src/kern/prod README)
    if (const char* e = std::getenv("NIBBLER_A8_GROUP"); e && std::string_view(e) == "row") a8g = false;
    // (the shared expert's W8A8 has the row form only)
    if (const char* e = std::getenv("NIBBLER_A8_SHARED"); e && std::string_view(e) == "1") a8_shared = a8 && !a8g;
    // y as f16 halves the routed y of the MoE prompt scratch (256 MiB at 8,192 rows). The gate's stage-1 runs
    // (NIBBLER_GATE_NULL / NIBBLER_GATE_FAKEQ, convert_stage2) drop moe_y after the layout: f32 size for them.
    {
        const char* fq = std::getenv("NIBBLER_GATE_FAKEQ");
        const bool gate_stage1 = std::getenv("NIBBLER_GATE_NULL") || (fq && *fq);
        moe_yfmt = (stage2g & kStageMoeY) && !gate_stage1 ? kern::kMoeYf16 : kern::kMoeYf32;
    }
    if (opt.score && !chunk_cap) return fail("score mode needs the prompt chunk path (prompt_chunk > 0)");
    trace_phase("plan");
    auto plan = load::make_plan(lo);
    if (!plan) return fail_with("plan", plan.error());
    minicpm = plan->config.kind == model::Kind::minicpm;
    if (minicpm && chunk_cap > 4096) {   // an 8192-row MiniCPM chunk (dense attention) can pass the 5 s done-word wait
        chunk_cap = 4096;
        chunk_graphs = 0;
        while (kChunkBuckets[chunk_graphs] < chunk_cap) ++chunk_graphs;
        ++chunk_graphs;
    }
    vocab_ = plan->config.vocab;
    mc_cap = chunk_cap ? chunk_cap : kMaxWindow;
    if (minicpm && opt.max_context > dense::kDenseCells)
        return fail("MiniCPM serves a context of at most {} (dense attention), not {}", dense::kDenseCells,
                    opt.max_context);
    // DSpark (docs/minicpm/05): a MiniCPM drafter is DSpark, never DFlash 2, and the other way round.
    dspark = drafter && plan->drafter_config.dspark;
    if (dspark && !minicpm) return fail("the DSpark drafter serves the MiniCPM model only");
    if (drafter && minicpm && !plan->drafter_config.dspark)
        return fail("the MiniCPM drafter must be a DSpark checkpoint (Qwen3DSparkModel)");
    if (dspark) {   // one DSpark block per round (the first drafted slot); no tiers, no sampled walk
        have_multi = false;
        draft_tiers = 1;
    }
    if (minicpm) {   // MiniCPM (docs/minicpm/04 "Decode speed"): stage 1 (exact BF16 + NVFP4 experts) by
                     // default. The dense matrices (GDN in/out, attention q/k/v/o, lm_head) can be converted
                     // to K8 in place (int8 rows, one f32 scale per row, k8.h; half the weight bytes, the same
                     // K8 arithmetic in windows and chunks), but measured on the engine test every big K8 group
                     // alone moves the top-10 log-probs past the 0.05 bound (gdn_qkvz 0.096, gdn_out 0.152,
                     // attn_qk 0.090, attn_o 0.050, head 0.052; only the tiny gdn_ab and attn_v pass), so K8 is
                     // a measurement knob, not the default: NIBBLER_MC_K8 lists the parts to convert (gdn_ab,
                     // gdn_qkvz, gdn_out, attn_q, attn_k, attn_v, attn_o, head; gdn / attn select their whole
                     // group). The 8-bit activation forms (dense_a8), dense_w4, head2, moe_y and kv8 stay off,
                     // as do the draft tree and the head screen. Set here: the plan above decides the kind.
        leaf_cap = 0;   // no draft tree without the PLE ring (fill() refuses leaves past this cap)
        stage2g = 0;
        if (const char* e = std::getenv("NIBBLER_MC_K8"); e && *e) {
            const std::string list = std::string(",") + e + ",";
            auto has = [&](const char* t) { return list.find(std::string(",") + t + ",") != std::string::npos; };
            mc_k8_gab = has("gdn_ab") || has("gdn");
            mc_k8_gqkvz = has("gdn_qkvz") || has("gdn");
            mc_k8_gout = has("gdn_out") || has("gdn");
            mc_k8_gdn = mc_k8_gab || mc_k8_gqkvz || mc_k8_gout;
            mc_k8_head = has("head");
            stage2g = (mc_k8_gdn ? kStageGdn : 0u) | (has("attn_q") || has("attn") ? kStageAttnQ : 0u) |
                      (has("attn_k") || has("attn") ? kStageAttnK : 0u) |
                      (has("attn_v") || has("attn") ? kStageAttnV : 0u) |
                      (has("attn_o") || has("attn") ? kStageAttnO : 0u);
        }
        a8 = false;
        w4 = false;
        moe_yfmt = kern::kMoeYf32;   // stage 1 layers keep y in f32; the prompt scratch must not be sized f16
                                      // (moe_prompt refuses f32 layers on an f16 scratch)
        // Calibrated int8 (K8) side file for MiniCPM (tools/w4cal --grid int8: GPTQ codes in K8 fragment
        // order + F32 row scales): NIBBLER_MC_K8_FILE=<path> or, by default,
        // <model_dir>\w4\dense-int8.safetensors when it exists. With it, every dense matrix converts from
        // the file in convert_stage2 (the convert lambda's mc_k8f branch) instead of by RTN, and the W4
        // file below is not opened. The file's own directory is indexed, as for the W4 file.
        {
            std::filesystem::path p;
            if (const char* e = std::getenv("NIBBLER_MC_K8_FILE"); e && *e) p = e;
            else p = std::filesystem::path(opt.model_dir) / "w4" / "dense-int8.safetensors";
            std::error_code ec;
            if (std::filesystem::is_regular_file(p, ec)) {
                auto idx = model::TensorIndex::open(p.parent_path());
                if (!idx) return fail("MiniCPM int8 side file {}: {}", p.string(), idx.error().message);
                w4_index = std::make_unique<model::TensorIndex>(std::move(*idx));
                w4_fp = _wfopen(p.c_str(), L"rb");
                if (!w4_fp) return fail("MiniCPM int8 side file {} cannot be opened", p.string());
                mc_k8f = true;
                mc_k8_gab = mc_k8_gqkvz = mc_k8_gout = mc_k8_gdn = mc_k8_head = true;
                stage2g = kStageGdn;   // marker only: the conversions run in the MiniCPM blocks (attn too)
                if (const char* sk = std::getenv("NIBBLER_MC_K8_SKIP"); sk && *sk) {   // measurement: groups
                                                                                        // left BF16
                    const std::string list = std::string(",") + sk + ",";
                    auto has = [&](const char* t) {
                        return list.find(std::string(",") + t + ",") != std::string::npos;
                    };
                    if (has("gdn_ab")) mc_k8_gab = false;
                    if (has("gdn_qkvz")) mc_k8_gqkvz = false;
                    if (has("gdn_out")) mc_k8_gout = false;
                    if (has("gdn")) mc_k8_gab = mc_k8_gqkvz = mc_k8_gout = false;
                    if (has("head")) mc_k8_head = false;
                    mc_k8_gdn = mc_k8_gab || mc_k8_gqkvz || mc_k8_gout;
                    mc_k8_attn_skip = has("attn");
                }
                w4_note = std::format("dense int8 (MiniCPM, GPTQ): side file {}\n", p.string());
                std::fputs(w4_note.c_str(), stderr);
            } else if (std::getenv("NIBBLER_MC_K8_FILE")) {
                return fail("NIBBLER_MC_K8_FILE: {} not found", p.string());
            }
        }
        // Calibrated dense_w4 for MiniCPM (docs/minicpm/04 "Decode speed"): the side file of
        // tools/w4cal (GPTQ over the checkpoint's dense matrices), NIBBLER_MC_W4_FILE=<path> or, by
        // default, <model_dir>\w4\dense-nvfp4.safetensors when it exists. Its dense matrices are
        // converted in place in convert_stage2 (convert_w4 / w4_side, as Qwen4's); without a file the
        // matrices stay exact BF16. The file's own directory is indexed, so its names cannot collide
        // with the checkpoint's.
        if (!mc_k8f) {
            std::filesystem::path p;
            if (const char* e = std::getenv("NIBBLER_MC_W4_FILE"); e && *e) p = e;
            else p = std::filesystem::path(opt.model_dir) / "w4" / "dense-nvfp4.safetensors";
            std::error_code ec;
            if (std::filesystem::is_regular_file(p, ec)) {
                auto idx = model::TensorIndex::open(p.parent_path());
                if (!idx) return fail("MiniCPM dense_w4 side file {}: {}", p.string(), idx.error().message);
                w4_index = std::make_unique<model::TensorIndex>(std::move(*idx));
                w4_fp = _wfopen(p.c_str(), L"rb");
                if (!w4_fp) return fail("MiniCPM dense_w4 side file {} cannot be opened", p.string());
                mc_w4 = true;
                w4_note = std::format("dense_w4 (MiniCPM): side file {}\n", p.string());
                std::fputs(w4_note.c_str(), stderr);
            } else if (std::getenv("NIBBLER_MC_W4_FILE")) {
                return fail("NIBBLER_MC_W4_FILE: {} not found", p.string());
            }
        }
    }
    trace_phase("ram check");
    FP4_TRY(check_ram(*plan));
    ld_pages = opt.max_context / 256;
    ld_scores = (opt.max_context / 4 + 3) & ~3;
    if (const char* fq = std::getenv("NIBBLER_GATE_FAKEQ"); std::getenv("NIBBLER_GATE_NULL") || (fq && *fq))
        stage2g &= ~kStageKv8;   // the gate's stage-1 runs (they drop stage 2 after the layout): BF16 pages
    kv8 = (stage2g & kStageKv8) != 0;
    if (const char* e = std::getenv("NIBBLER_KV8_EMU"); e && *e && !kv8) {   // tests/gate: kv8's values in BF16 pages
        kvq = std::atoi(e);
        if (kvq != 8 && kvq != 16 && kvq != 32 && kvq != 64 && kvq != 128 && kvq != 256)
            return fail("NIBBLER_KV8_EMU must be a group size 8..256 (a power of two), not {}", e);
    }
    page_b = qsa::page_bytes(kv8);
    kv_auto = opt.kv_gib <= 0;
    if (kv_auto) opt.kv_gib = kKvAutoMinGiB;   // grown below, once the block's other buffers are known
    kv_pages = static_cast<int>(opt.kv_gib * kGiB / page_b);
    if (static_cast<double>(kv_pages) * page_b < 433.0 * 1024 * 1024)
        return fail("kv_gib {} is too small (the expert re-layout borrows 433 MiB of the pool)", opt.kv_gib);
    // The kernels' own start-up first: whatever device memory it takes (hc::setup: ~38 MB, measured 2026-12-08)
    // then counts before the arena, whose placement check expects the dedicated counter to grow by the arena alone.
    FP4_CUDA(hc::setup());
    FP4_CUDA(ple::setup());
    size_t mine = 0;
    trace_phase("layout");
    FP4_TRY(layout(true, &mine));
    const size_t weights = plan->device_bytes();
    if (kv_auto) {   // kKvAuto*: the free share above the block (with the minimum pool) and the reserve
        auto used = gpu::adapter_dedicated_used();
        if (!used) return std::unexpected(used.error());
        const double free_share = dev.share_bytes > *used ? static_cast<double>(dev.share_bytes - *used) : 0.0;
        const double spare = free_share - static_cast<double>(weights + mine + (16ull << 20)) - kKvAutoReserveGiB * kGiB;
        const double short_by = static_cast<double>(weights + mine + (16ull << 20)) + kKvAutoHeadroomGiB * kGiB - free_share;
        if (spare > 0) {
            opt.kv_gib = std::min(kKvAutoMaxGiB, kKvAutoMinGiB + spare / kGiB);
            kv_pages = static_cast<int>(opt.kv_gib * kGiB / page_b);
            FP4_TRY(layout(true, &mine));   // the block again, with the larger pool
        } else if (short_by > 0) {   // the minimum pool does not fit: it gives way down to the floor
            opt.kv_gib = std::max(kKvAutoFloorGiB, kKvAutoMinGiB - short_by / kGiB);
            kv_pages = static_cast<int>(opt.kv_gib * kGiB / page_b);
            FP4_TRY(layout(true, &mine));   // the block again, with the smaller pool
        }
        if (snap_auto && opt.kv_gib > kKvAutoMinGiB) {   // the larger snapshot pool only if the RAM has room for it
            opt.snapshots = kSnapAutoLarge;
            if (!check_ram(*plan)) opt.snapshots = kSnapAuto;
        }
    }
    auto a = gpu::Arena::create(weights + mine + (16ull << 20));
    if (!a) return std::unexpected(a.error());   // its messages are for people (the share too small): no prefix
    arena = std::move(*a);
    auto st = gpu::Stream::create(dev.priority_greatest);
    if (!st) return std::unexpected(st.error());
    stream = std::move(*st);
    trace_phase("load");
    auto lw = load::load(std::move(*plan), *arena, stream.get());
    if (!lw) return fail_with("load", lw.error());
    w = std::move(*lw);
    load_s = w->stats().total_s;
    FP4_TRY(layout(false, nullptr));
    auto dw = gpu::DoneWord::create(*arena);
    if (!dw) return std::unexpected(dw.error());
    done = *dw;
    trace_phase("weights");
    FP4_TRY(describe_layers());
    trace_phase("expert relayout");
    FP4_TRY(relayout());
    trace_phase("stage-2 convert");
    FP4_TRY(convert_stage2());
    if (drafter) {
        trace_phase("drafter rings");
        if (dspark) FP4_CUDA(kern::dspark_rings_clear(rings, -1, stream.get()));
        else FP4_CUDA(kern::draft_rings_clear(rings, -1, stream.get()));
    }
    auto pl = arena->verify();
    if (!pl) return std::unexpected(pl.error());
    if (!pl->ok) return fail("placement check failed:\n{}", pl->report);

    slot.resize(static_cast<size_t>(opt.slots));
    saved.resize(static_cast<size_t>(opt.slots));
    page_ref.assign(static_cast<size_t>(kv_pages), 0);
    for (int i = kv_pages - 1; i >= 0; --i) free_pages.push_back(i);
    trace_phase("slots reset");
    for (int s = 0; s < opt.slots; ++s) FP4_TRY(do_reset(s));
    FP4_TRY(hess_init());   // before the chunk graphs, which record its accumulations

    // graphs (design F3): one per bucket and form, built and uploaded once
    trace_phase("graphs: rounds");
    const auto tg = Clock::now();
    size_t nodes_body = 0, nodes_full = 0, nodes_draft = 0, nodes_chunk = 0;
    for (int b = 0; b < kBucketCount; ++b) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll); });
        if (!g) return fail_with(std::format("capturing the {}-row round", kBuckets[b]), g.error());
        g_full[b] = std::move(*g);
        auto gb = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], false, false, kAll); });
        if (!gb) return fail_with(std::format("capturing the {}-row prompt round", kBuckets[b]), gb.error());
        g_body[b] = std::move(*gb);
        nodes_full += g_full[b].nodes(), nodes_body += g_body[b].nodes();
        if (drafter) {
            auto gd = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll, 1); });
            if (!gd) return fail_with(std::format("capturing the {}-row round with the drafter", kBuckets[b]), gd.error());
            g_draft[b] = std::move(*gd);
            nodes_draft += g_draft[b].nodes();
            // the drafter block for 2..4, 5..8 and 9..16 slots, one draft_round call each (A18, I9); a tier needs a
            // bucket that holds one row of each of its slots
            for (int t = 1; t < draft_tiers && kBuckets[b] > kDraftTier[t - 1]; ++t) {
                auto gt = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll, kDraftTier[t]); });
                if (!gt) return fail_with(std::format("capturing a round with the {}-slot drafter", kDraftTier[t]), gt.error());
                g_dtier[t][b] = std::move(*gt);
                nodes_draft += g_dtier[t][b].nodes();
            }
        }
    }
    trace_phase("graphs: prompt chunks");
    for (int b = 0; b < chunk_graphs; ++b) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b]); });
        if (!g) return fail_with(std::format("capturing the {}-row prompt chunk", kChunkBuckets[b]), g.error());
        g_chunk[b] = std::move(*g);
        nodes_chunk += g_chunk[b].nodes();
        if (opt.score) {   // the same chunk with the head on every row (design A7)
            auto gs = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, kLayers, true); });
            if (!gs) return fail_with("capturing a score chunk", gs.error());
            g_score[b] = std::move(*gs);
        }
        if (have_parts && kChunkBuckets[b] <= kPartChunk)   // the same chunk as kChunkParts sub-graphs (D8)
            for (int part = 0; part < kChunkParts; ++part) {
                const int per = kLayers / kChunkParts;
                auto gp = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], part * per, (part + 1) * per); });
                if (!gp) return fail_with("capturing a prompt chunk part", gp.error());
                g_part[b][part] = std::move(*gp);
                nodes_chunk += g_part[b][part].nodes();
            }
    }
    // prompt_k8_min: the NVFP4 chunk (and its parts) of every bucket a read shorter than k8_min can use
    chunk4_graphs = 0;
    if (prompt_k8 && k8_min > 0 && chunk_graphs > 0) trace_phase("graphs: nvfp4 chunks");
    for (int b = 0; prompt_k8 && k8_min > 0 && b < chunk_graphs && (b == 0 || kChunkBuckets[b - 1] < k8_min); ++b) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, kLayers, false, true); });
        if (!g) return fail_with(std::format("capturing the {}-row NVFP4 prompt chunk", kChunkBuckets[b]), g.error());
        g_chunk4[b] = std::move(*g);
        nodes_chunk += g_chunk4[b].nodes();
        if (have_parts && kChunkBuckets[b] <= kPartChunk)
            for (int part = 0; part < kChunkParts; ++part) {
                const int per = kLayers / kChunkParts;
                auto gp = gpu::Graph::capture(stream.get(),
                                              [&] { return record_chunk(kChunkBuckets[b], part * per, (part + 1) * per, false, true); });
                if (!gp) return fail_with("capturing an NVFP4 prompt chunk part", gp.error());
                g_part4[b][part] = std::move(*gp);
                nodes_chunk += g_part4[b][part].nodes();
            }
        chunk4_graphs = b + 1;
    }
    if (drafter && chunk_graphs) {
        trace_phase("graphs: ring commit");
        for (int j = 0; j < kRingGraphs; ++j) {
            auto g = gpu::Graph::capture(stream.get(), [&] { return record_ring(1 << j); });
            if (!g) return fail_with("capturing the ring commit", g.error());
            g_ring[j] = std::move(*g);
        }
    }
    {
        trace_phase("graphs: flush");
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_flush(); });
        if (!g) return fail_with("capturing the GDN flush", g.error());
        g_flush = std::move(*g);
    }
    kernels_full = g_full[0].nodes();
    if (opt.debug) {
        trace_phase("graphs: debug");
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(1, true, true, kAll); });
        if (!g) return fail_with("capturing the debug pass", g.error());
        g_debug = std::move(*g);
    }
    trace_phase("graphs: sync");
    FP4_TRY(stream.sync());
    const double graph_s = seconds_since(tg);

    report = gpu::describe(dev);
    report += std::format("load {:.2f} s ({:.2f} GB/s), expert re-layout {:.2f} s, start-up total {:.2f} s, graphs {:.2f} s: "
                          "{} buckets, 1-row round {} nodes, 32-row round {} nodes; all rounds {} + prompt forms {} + "
                          "drafter rounds {} + prompt chunks {} nodes{}\n",
                          load_s, w->stats().gbps(), relayout_s, seconds_since(t0), graph_s, kBucketCount,
                          g_full[0].nodes(), g_full[kBucketCount - 1].nodes(), nodes_full, nodes_body,
                          nodes_draft, nodes_chunk, opt.debug ? std::format(", debug {} nodes", g_debug.nodes()) : std::string());
    report += std::format("precision: {}{}{}\n", stage_name(stage2g),
                          null_weight ? " with one weight changed by one ulp (NIBBLER_GATE_NULL)" : "",
                          stage2g ? std::format(", converted in {:.2f} s, {:.2f} GB of BF16 bytes left unused in place", convert_s,
                                              k8_freed / 1e9)
                                : std::string());
    if (!w4_count && !w4_kept) report += w4_note;   // dense_w4 off (no valid side file): the warning
    else
        report += w4_note + std::format("dense_w4: {} matrices as NVFP4 ({} from the side file, {} by RTN at load), "
                                        "{:.1f} MB per pass (before {:.1f} MB: K8, BF16 {:.1f} MB){}\n", w4_count,
                                        w4_file_count, w4_count - w4_file_count, w4_bytes / 1e6, w4_k8 / 1e6,
                                        w4_bf16 / 1e6, w4_skip_note());
    if (w4_count || w4_kept)
        report += prompt_k8 ? std::format("prompt_k8: {} of them also K8 for prompt chunks ({:.1f} MB, behind the NVFP4 "
                                          "bytes in place: no extra memory); windows NVFP4, score mode {}\n",
                                          pk8_count, pk8_bytes / 1e6, score_k8 ? "K8 (NIBBLER_SCORE_FORM=prompt)" : "NVFP4")
                            : std::string("prompt_k8: off (prompt chunks NVFP4 like the windows, A1 exact)\n");
    report += std::format("slots {}, context {} per slot, KV pool {} pages = {} tokens ({:.2f} GiB{}, {} {} B per token{}), "
                          "snapshot pool {} x {:.1f} MiB = {:.2f} GiB pinned{}{}\n",
                          opt.slots, opt.max_context, kv_pages, kv_pages * 256, kv_pages * double(page_b) / kGiB,
                          kv_auto ? " auto" : "",
                          kv8 ? "int8" : "BF16", page_b / 256,
                          kvq ? std::format(", values rounded to kv8 with groups of {} (NIBBLER_KV8_EMU)", kvq) : std::string(),
                          opt.snapshots, snap_bytes / 1048576.0, opt.snapshots * double(snap_bytes) / kGiB,
                          have_parts ? ", chunk parts" : "", have_multi ? ", multi-slot drafter" : "");
    report += "placement:\n" + pl->report;
    report += "budget:\n" + arena->budget();
    trace_phase("done");
    return {};
}

// One snapshot entry (A17): [GDN states | TAIL | PLE ring | DFlash ring kv | tags], 4 KiB aligned pieces.
void Core::Impl::snap_layout() {
    auto al = [](size_t b) { return (b + 4095) & ~size_t{4095}; };
    size_t o = al(static_cast<size_t>(30) * gdn::kStateBytes);
    snap_off_tail = o;
    o += al(qsa::kTailFloats * 4);
    snap_off_ple = o;
    o += al(static_cast<size_t>(kRingRows) * kW * 4);
    snap_off_dkv = o;
    if (drafter) o += al(ring_kv_bytes());
    snap_off_dtag = o;
    if (drafter) o += al(kern::kDraftRingTagBytes);
    snap_bytes = o;
}

// The pinned Windows RAM the start takes (the plan's mapped regions: n-gram table and embedding, ~20.3 GiB; the
// snapshot pool, ~2.4 GiB; the loader's read ring and the token history), checked against the free RAM before the
// first allocation, so a machine without the room gets a plain message instead of a CUDA error halfway through the
// load. Pinned pages cannot be paged out, so only what Windows can hand over at once counts (ullAvailPhys).
Result<void> Core::Impl::check_ram(const load::LoadPlan& plan) {
    snap_layout();
    const double tables = static_cast<double>(plan.mapped_bytes());
    const double snaps = static_cast<double>(opt.snapshots) * static_cast<double>(snap_bytes);
    const double other = static_cast<double>(plan.options.slots) * plan.options.block_bytes +
                         static_cast<double>(opt.slots) * opt.max_context * 4 + 64.0 * 1024 * 1024;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return {};   // no answer: the allocations themselves decide
    const double need = tables + snaps + other, avail = static_cast<double>(ms.ullAvailPhys);
    if (need <= avail) return {};
    return fail("not enough free memory (RAM) for the model: it keeps {:.1f} GiB in Windows memory ({:.1f} GiB of "
                "tables, {:.1f} GiB of conversation snapshots, {:.1f} GiB of buffers), but only {:.1f} GiB of the "
                "{:.1f} GiB that Windows has are free. Close other programs and start again. If that is not enough, "
                "give the GPU a smaller memory share so Windows keeps more of the RAM: NVIDIA app > System > Advanced "
                "> GPU memory (at least 32 GB stays needed), then restart the computer",
                need / kGiB, tables / kGiB, snaps / kGiB, other / kGiB, avail / kGiB, ms.ullTotalPhys / kGiB);
}

// The engine's own buffers, in the arena after the weights (dry: only the total).
Result<void> Core::Impl::layout(bool dry, size_t* total) {
    size_t sum = 0;
    Result<void> err{};
    auto take = [&](size_t bytes, std::string_view tag) -> void* {
        bytes = (bytes + 255) & ~size_t{255};
        if (dry) {
            sum += bytes;
            return nullptr;
        }
        auto s = arena->device(bytes, 256, tag);
        if (!s) {
            if (err) err = std::unexpected(s.error());
            return nullptr;
        }
        return s->ptr;
    };
    auto f = [&](size_t n, std::string_view tag) { return static_cast<float*>(take(n * 4, tag)); };
    const int S = opt.slots;
    const size_t N = kRows;
    R = f(N * kW, "engine: row buffers");
    X = f(N * kH, "engine: row buffers");
    Y = f(N * kH, "engine: row buffers");
    Wv = f(N * 4, "engine: row buffers");
    proj = f(N * kGdnProj, "engine: row buffers");
    qs = f(N * 2048, "engine: row buffers");
    stage = f(2 * 30 * N * gdn::kRowFloats, "engine: GDN staging");   // two buffers per layer (lazy commit)
    r = f(N * gdn::kValue, "engine: row buffers");
    q = f(N * qsa::kQg, "engine: row buffers");
    k = f(N * qsa::kKv, "engine: row buffers");
    v = f(N * qsa::kKv, "engine: row buffers");
    ik = f(N * qsa::kIk, "engine: row buffers");
    qn = f(qsa::scratch_qn(kRows), "engine: row buffers");
    iq = f(qsa::scratch_iq(kRows), "engine: row buffers");
    scores = f(N * static_cast<size_t>(ld_scores), "engine: row buffers");
    sel = static_cast<int32_t*>(take(N * qsa::kBudget * 4, "engine: row buffers"));
    hist = static_cast<uint32_t*>(take(qsa::scratch_hist(kRows) * 4, "engine: row buffers"));
    part_o = f(qsa::scratch_part_o(kRows), "engine: row buffers");
    part_ml = f(qsa::scratch_part_ml(kRows), "engine: row buffers");
    rwin = f(qsa::kLayers * qsa::scratch_rwin(kRows), "engine: row buffers");
    u = f(N * qsa::kOut, "engine: row buffers");
    moe_base = take(kern::moe_scratch_bytes(), "engine: scratch");
    ple_e = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    X16 = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    if (w4) X16h = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    Z16 = static_cast<uint16_t*>(take(N * std::max(gdn::kValue, qsa::kOut) * 2, "engine: row buffers"));
    if (a8) {
        Q8 = static_cast<int8_t*>(take(N * std::max(gdn::kValue, qsa::kOut), "engine: row buffers"));
        // row form: [N] and, for the shared expert's hs, [N] more; groups: [N][4096 / 32]
        QS = f(a8g ? N * std::max(gdn::kValue, qsa::kOut) / 32 : 2 * N, "engine: row buffers");
    }
    ple_K = f(N * kW, "engine: row buffers");
    ple_V = f(N * kH, "engine: row buffers");
    if (minicpm) {   // the plain-residual dataflow's buffers ([mc_cap] rows; windows use the prefix)
        const size_t C = static_cast<size_t>(mc_cap);
        mc_h = f(C * kH, "minicpm: residual stream");
        mc_x = f(C * kH, "minicpm: normed input");
        mc_q = f(C * qsa::kOut, "minicpm: rotated queries");
        mc_gate = f(C * qsa::kOut, "minicpm: output gates");
        mc_r = f(C * qsa::kOut, "minicpm: block output");
        mc_g = f(C * kern::kMoeInner, "minicpm: shared gate");
        mc_u = f(C * kern::kMoeInner, "minicpm: shared up");
        mc_hs = f(C * kern::kMoeInner, "minicpm: shared hs");
        mc_sd = f(C * kH, "minicpm: shared down");
        mc_y = f(C * kH, "minicpm: MoE output");
        // The chunk products' 16-bit scratch (prod_rows): every MiniCPM chunk matrix has K <= 4096
        // (gdn::kValue / qsa::kOut), so one [cap][4096] buffer serves them all, one product at a time.
        mc_x16 = static_cast<uint16_t*>(take(C * qsa::kOut * 2, "minicpm: chunk product scratch"));
        mc_zv = f(C, "minicpm: shared gate scalars");
        mc_pos = static_cast<int*>(take(C * 4, "minicpm: row positions"));
        mc_state = static_cast<int*>(take(C * 4, "minicpm: row states"));
        // Flash-decoding partials for the window layers (rows <= kMaxWindow; the chunk layers ignore them).
        mc_part = f(static_cast<size_t>(kMaxWindow) * 2 * dense::kDecodeSplits * 8 * 256,
                    "minicpm: decode attention partials");
        mc_part_ml = f(static_cast<size_t>(kMaxWindow) * 2 * dense::kDecodeSplits * 8 * 2,
                       "minicpm: decode attention partial sums");
        mc_w16 = static_cast<uint16_t*>(take(static_cast<size_t>(kMaxWindow) * qsa::kOut * 2,
                                             "minicpm: w4 window rows"));
        mc_inv = static_cast<double*>(take(32 * 8, "minicpm: rotary frequencies"));
        mc_zero_gu = take(1024ull * 2048 * 2, "minicpm: zero shared gate+up");
        mc_zero_dn = take(2048ull * 512 * 2, "minicpm: zero shared down");
        if (opt.debug) mc_tap = f(kLayers * kH, "minicpm: debug residuals");
    }
    ple_work = take(ple::workspace_bytes(), "engine: scratch");
    hc_work = take(hc::workspace_bytes(), "engine: scratch");
    head_scratch = take(std::max(kern::head_scratch_bytes(), stage2g & kStageHead ? kern::head2_scratch_bytes() : size_t{0}),
                        "engine: scratch");
    if (stage2g & kStageHead) head2_table = static_cast<float2*>(take(kern::head2_table_bytes(), "engine: head table"));
    if ((stage2g & kStageHead) && head_approx > 0) head_screen = take(kern::draft_screen_bytes(0), "engine: head screen (approx)");
    logits = f(N * kVocab, "engine: logits");
    ctl_gpu = static_cast<Control*>(take(sizeof(Control), "engine: control copy"));
    fctl_gpu = static_cast<FlushControl*>(take(sizeof(FlushControl), "engine: control copy"));
    force_dev = nullptr;
    if (drafter) {
        dtaps = f(N * kTapLd, "drafter: taps");
        if (dspark) {
            ds_scratch = take(kern::dspark_scratch_bytes(1), "dspark: scratch");
            dsmodel.scratch_slots = 1;
        } else {
            draft_scratch = take(kern::draft_scratch_bytes(kDraftTier[draft_tiers - 1]), "drafter: scratch");
            draft_screen = take(kern::draft_screen_bytes(draft_vocab_env()), "drafter: head screen");
        }
        rings.kv = static_cast<uint16_t*>(take(static_cast<size_t>(S) * ring_kv_bytes(), "slots: drafter rings"));
        rings.tag = static_cast<int*>(take(static_cast<size_t>(S) * kern::kDraftRingTagBytes, "slots: drafter rings"));
        rings.count = S;
        ring_end = static_cast<int32_t*>(take(static_cast<size_t>(S) * 4, "drafter: ring ends"));
        dslot = static_cast<int32_t*>(take(kWS * 16, "drafter: block slots"));
        qtab = static_cast<kern::DraftQ*>(take(static_cast<size_t>(S) * sizeof(kern::DraftQ), "drafter: sampled drafts"));
        if (chunk_cap) taps_ring = f(static_cast<size_t>(kRingTapRows) * kTapLd, "drafter: prompt taps");
    }
    if (chunk_cap) {   // prompt chunks (A16)
        const size_t C = static_cast<size_t>(chunk_cap);
        cR = f(C * kW, "prompt: streams");
        cX = f(C * kH, "prompt: rows");
        cY = f(C * kH, "prompt: rows");
        cWv = f(C * 4, "prompt: rows");
        cproj = f(C * kGdnProj, "prompt: products");      // GDN [a|b|qkv|z]; QSA q|k|v|ik; PLE K
        // bf16 rows of the products' inputs: hc's mixed rows, and GDN r / QSA u straight from gdn::chunk and
        // qsa::prompt (Layer::out16: rounded once in their epilogues, no f32 rows, no prod_round_rows pass)
        cx16 = static_cast<uint16_t*>(take(C * gdn::kValue * 2, "prompt: products"));
        if (a8) {
            cq8 = static_cast<int8_t*>(take(C * std::max(gdn::kValue, qsa::kOut), "prompt: products"));
            cqs = f(a8g ? C * std::max(gdn::kValue, qsa::kOut) / 32 : 2 * C, "prompt: products");
        }
        cgate = static_cast<unsigned*>(take(30 * 64 * 4, "prompt: control copy"));
        cqn = f(qsa::scratch_qn(chunk_cap), "prompt: attention");
        ciq = f(qsa::scratch_iq(chunk_cap), "prompt: attention");
        csel = static_cast<int32_t*>(take(C * qsa::kBudget * 4, "prompt: attention"));
        crwin = f(qsa::kLayers * qsa::scratch_rwin(chunk_cap), "prompt: attention");
        cscores = f(static_cast<size_t>(ctile) * ld_scores, "prompt: attention");
        chist = static_cast<uint32_t*>(take(qsa::scratch_hist(ctile) * 4, "prompt: attention"));
        cple_e = static_cast<uint16_t*>(take(C * kH * 2, "prompt: PLE"));
        cple_V = f(C * kH, "prompt: PLE");
        emb_x = static_cast<uint16_t*>(take(C * kH * 2, "prompt: image rows"));
        hc_cwork = take(hc::chunk_workspace_bytes(chunk_cap), "prompt: scratch");
        moe_pbase = take(kern::moe_prompt_scratch_bytes(chunk_cap, moe_yfmt), "prompt: MoE scratch");
        cctl_gpu = static_cast<ChunkControl*>(take(sizeof(ChunkControl), "prompt: control copy"));
        if (opt.score) slogits = f(static_cast<size_t>(kScoreBlock) * kVocab, "score: logits");
        rctl_gpu = static_cast<RingControl*>(take(sizeof(RingControl), "prompt: control copy"));
    }
    ring = f(static_cast<size_t>(S + leaf_cap) * kRingRows * kW, "slots: PLE rings");   // + the leaves' spare rings
    leaf_kv = static_cast<uint8_t*>(take(qsa::kLayers * qsa::kLeafKvBytes, "engine: draft tree cells"));
    tail = f(static_cast<size_t>(S) * qsa::kTailFloats, "slots: TAIL");
    gdn_state = f(static_cast<size_t>(S) * 30 * gdn::kStateFloats, "slots: GDN states");
    kv_pool = static_cast<uint8_t*>(take(static_cast<size_t>(kv_pages) * page_b, "KV pool"));
    if (opt.test_hooks) {
        snap_gdn = f(static_cast<size_t>(S) * 30 * gdn::kStateFloats, "test: saved states");
        snap_tail = f(static_cast<size_t>(S) * qsa::kTailFloats, "test: saved states");
        if (drafter)
            snap_ring = static_cast<uint8_t*>(take(static_cast<size_t>(S) * (ring_kv_bytes() + kern::kDraftRingTagBytes),
                                                   "test: saved states"));
        hash_acc = static_cast<unsigned long long*>(take(64, "test: hashes"));
    }
    if (opt.debug) {
        taps.stream0 = f(kW, "debug taps");
        taps.R = f(kLayers * kW, "debug taps");
        taps.Y = f(kLayers * kH, "debug taps");
        taps.w_attn = f(kLayers * 4, "debug taps");
        taps.w_mlp = f(kLayers * 4, "debug taps");
        taps.idx = f(kLayers * 8, "debug taps");
        taps.wts = f(kLayers * 8, "debug taps");
        taps.h = f(kH, "debug taps");
    }
    if (dry) {
        *total = sum;
        return {};
    }
    if (!err) return err;
    moe_s = kern::moe_scratch(moe_base);
    if (minicpm) {   // the rotary frequencies (double 1e7^(-i/32)), constant for every dense layer
        double inv[32];
        for (int i = 0; i < 32; ++i) inv[i] = std::pow(1e7, -(double)i / 32.0);
        FP4_CUDA(cudaMemcpyAsync(mc_inv, inv, sizeof inv, cudaMemcpyHostToDevice, stream.get()));
    }
    if (a8_shared) {   // dense_a8: the K8 shared expert's int8 rows in Q8 / QS (free while the MoE block runs)
        moe_s.a8x = Q8, moe_s.a8xs = QS;
        moe_s.a8h = Q8 + N * kH, moe_s.a8hs = QS + N;
    }
    cple_K = cproj;   // PLE's K [rows][8192] fits the projection buffer (layer 0's PLE runs after its block)
    if (chunk_cap) {
        moe_ps = kern::moe_prompt_scratch(moe_pbase, chunk_cap, moe_yfmt);
        FP4_CUDA(cudaMemset(moe_ps.cnt, 0, kern::kMoeExperts * 4));   // the x16 form of moe_prompt starts from zero counters
        if (a8_shared) {
            const size_t C = static_cast<size_t>(chunk_cap);
            moe_ps.a8x = cq8, moe_ps.a8xs = cqs;
            moe_ps.a8h = cq8 + C * kH, moe_ps.a8hs = cqs + C;
        }
    }
    FP4_CUDA(cudaMemset(ple_work, 0, ple::workspace_bytes()));
    FP4_CUDA(cudaMemset(hc_work, 0, hc::workspace_bytes()));
    if (cgate) FP4_CUDA(cudaMemset(cgate, 0, 30 * 64 * 4));   // the row gate's words start at zero (prod.h RowGate)
    gdn_gate = opt.gdn_gate > 0;
    if (opt.gdn_gate < 0) {
        const char* e = std::getenv("NIBBLER_GDN_GATE");
        gdn_gate = !(e && std::string_view(e) == "0");
    }

    // mapped: control, page table, head results, accept results, token history, forced routing
    trace_phase("layout: mapped buffers");
    auto m1 = arena->mapped(sizeof(Control), "mapped: control");
    if (!m1) return std::unexpected(m1.error());
    ctl = static_cast<Control*>(m1->host), ctl_dev = static_cast<Control*>(m1->dev);
    std::memset(ctl, 0, sizeof(Control));
    auto m2 = arena->mapped(static_cast<size_t>(S) * ld_pages * 4, "mapped: page table");
    if (!m2) return std::unexpected(m2.error());
    pages_host = static_cast<int32_t*>(m2->host), pages_dev = static_cast<int32_t*>(m2->dev);
    std::memset(pages_host, 0, static_cast<size_t>(S) * ld_pages * 4);
    auto m3 = arena->mapped(sizeof(HeadHost), "mapped: head results");
    if (!m3) return std::unexpected(m3.error());
    head_host = static_cast<HeadHost*>(m3->host), head_dev = static_cast<HeadHost*>(m3->dev);
    auto m5 = arena->mapped(sizeof(AcceptOut) * kWS, "mapped: accept results");
    if (!m5) return std::unexpected(m5.error());
    acc_host = static_cast<AcceptOut*>(m5->host), acc_dev = static_cast<AcceptOut*>(m5->dev);
    std::memset(acc_host, 0, sizeof(AcceptOut) * kWS);
    auto m6 = arena->mapped(static_cast<size_t>(S) * opt.max_context * 4, "mapped: token history");
    if (!m6) return std::unexpected(m6.error());
    history_host = static_cast<int32_t*>(m6->host), history_dev = static_cast<int32_t*>(m6->dev);
    std::memset(history_host, 0, static_cast<size_t>(S) * opt.max_context * 4);
    auto m4 = arena->mapped(kLayers * 8 * 4, "mapped: forced routing");
    if (!m4) return std::unexpected(m4.error());
    force_host = static_cast<int32_t*>(m4->host), force_dev = static_cast<int32_t*>(m4->dev);
    for (int i = 0; i < kLayers * 8; ++i) force_host[i] = -1;
    if (const char* e = std::getenv("NIBBLER_TRIM_STATS"); e && *e) {
        auto m8 = arena->mapped(kLayers * kRows * 8 * 4, "mapped: expert stats");
        if (!m8) return std::unexpected(m8.error());
        xstat_host = static_cast<int32_t*>(m8->host), xstat_dev = static_cast<int32_t*>(m8->dev);
    }
    if (drafter && dspark) {
        // DSpark results: [kWS][15] draft ids, [kWS][15] confidences, [kWS] confidence cuts (docs/minicpm/05).
        auto m7 = arena->mapped(kWS * (2 * kern::kDsDrafts + 1) * 4, "mapped: dspark drafts");
        if (!m7) return std::unexpected(m7.error());
        dout_ids_host = static_cast<int32_t*>(m7->host), dout_ids_dev = static_cast<int32_t*>(m7->dev);
        dout_q_host = reinterpret_cast<float*>(dout_ids_host + kWS * kern::kDsDrafts);
        dout_q_dev = reinterpret_cast<float*>(dout_ids_dev + kWS * kern::kDsDrafts);
        ds_count_host = dout_ids_host + 2 * kWS * kern::kDsDrafts;
        ds_count_dev = dout_ids_dev + 2 * kWS * kern::kDsDrafts;
        std::memset(dout_ids_host, 0, kWS * (2 * kern::kDsDrafts + 1) * 4);
    } else if (drafter) {
        constexpr size_t kA = kern::kDraftAlt;
        auto m7 = arena->mapped(kWS * (kDraftCount + kA) * 8, "mapped: drafts");
        if (!m7) return std::unexpected(m7.error());
        dout_ids_host = static_cast<int32_t*>(m7->host), dout_ids_dev = static_cast<int32_t*>(m7->dev);
        dout_q_host = reinterpret_cast<float*>(dout_ids_host + kWS * kDraftCount);
        dout_q_dev = reinterpret_cast<float*>(dout_ids_dev + kWS * kDraftCount);
        dout_alt_host = dout_ids_host + 2 * kWS * kDraftCount, dout_alt_dev = dout_ids_dev + 2 * kWS * kDraftCount;
        dout_altq_host = reinterpret_cast<float*>(dout_alt_host + kWS * kA);
        dout_altq_dev = reinterpret_cast<float*>(dout_alt_dev + kWS * kA);
        std::memset(dout_ids_host, 0, kWS * (kDraftCount + kA) * 8);
        FP4_CUDA(cudaMemset(ring_end, 0, static_cast<size_t>(S) * 4));
        FP4_CUDA(cudaMemset(dslot, 0, kWS * 16));
        FP4_CUDA(cudaMemset(qtab, 0, static_cast<size_t>(S) * sizeof(kern::DraftQ)));
        if (const char* e = std::getenv("NIBBLER_SPEC_Q"); e && std::string_view(e) == "head") spec_src = 1;
        if (const char* e = std::getenv("NIBBLER_SPEC_QT"); e && std::atof(e) > 0) spec_qtemp = static_cast<float>(std::atof(e));
    }
    {   // snapshot pool (A17, snap_layout)
        snap_layout();
        snap_info.assign(static_cast<size_t>(opt.snapshots), SnapshotInfo{});
        if (opt.snapshots > 0) {
            auto ms = arena->mapped(snap_bytes * static_cast<size_t>(opt.snapshots), "mapped: snapshot pool");
            if (!ms) return std::unexpected(ms.error());
            snap_pool = static_cast<uint8_t*>(ms->host);
        }
    }
    {
        auto mf = arena->mapped(sizeof(FlushControl), "mapped: control");
        if (!mf) return std::unexpected(mf.error());
        fctl = static_cast<FlushControl*>(mf->host), fctl_dev = static_cast<FlushControl*>(mf->dev);
        std::memset(fctl, 0, sizeof(FlushControl));
    }
    if (chunk_cap) {
        auto m8 = arena->mapped(sizeof(ChunkControl), "mapped: prompt control");
        if (!m8) return std::unexpected(m8.error());
        cctl = static_cast<ChunkControl*>(m8->host), cctl_dev = static_cast<ChunkControl*>(m8->dev);
        std::memset(cctl, 0, sizeof(ChunkControl));
        if (opt.score) {
            const size_t C = static_cast<size_t>(chunk_cap), K = kScoreTop;
            const size_t words = kScoreCtlWords + C + C * K + C * K + C * K + C + C + C * K + C + 2 * kLayers * C * 8;
            auto ms = arena->mapped(words * 4, "mapped: score rows");
            if (!ms) return std::unexpected(ms.error());
            std::memset(ms->host, 0, words * 4);
            auto carve = [&](void* base) {
                ScoreIo o;
                int32_t* p = static_cast<int32_t*>(base);
                o.ctl = p, p += kScoreCtlWords;
                o.next = p, p += C;
                o.gather = p, p += C * K;
                o.top_id = p, p += C * K;
                o.top_lp = reinterpret_cast<float*>(p), p += C * K;
                o.rest = reinterpret_cast<float*>(p), p += C;
                o.next_lp = reinterpret_cast<float*>(p), p += C;
                o.g_lp = reinterpret_cast<float*>(p), p += C * K;
                o.g_rest = reinterpret_cast<float*>(p), p += C;
                o.force = p, p += kLayers * C * 8;
                o.experts = p;
                return o;
            };
            sio = carve(ms->host), sio_dev = carve(ms->dev);
            std::memset(sio.force, 0xFF, kLayers * C * 8 * 4);   // free routing
        }
        auto m9 = arena->mapped(sizeof(RingControl), "mapped: prompt control");
        if (!m9) return std::unexpected(m9.error());
        rctl = static_cast<RingControl*>(m9->host), rctl_dev = static_cast<RingControl*>(m9->dev);
        std::memset(rctl, 0, sizeof(RingControl));
        if (draft_extra_env()) {   // the slots' prompt ids outside the hot set (src/kern/draft README)
            const size_t xb = static_cast<size_t>(S) * (kern::kDraftExtra + 1) * 4;
            auto mx = arena->mapped(xb, "mapped: drafter prompt ids");
            if (!mx) return std::unexpected(mx.error());
            extra_host = static_cast<int32_t*>(mx->host), extra_dev = static_cast<int32_t*>(mx->dev);
            std::memset(extra_host, 0, xb);
        }
    }
    return {};
}

// Weight pointers and the kernels' layer descriptors.
Result<void> Core::Impl::describe_layers() {
    const model::TextConfig& c = w->plan().config;
    if (c.layers != kLayers || c.hidden != kH) return fail("unexpected config sizes");
    if (minicpm ? (c.vocab != kVocabMc) : (c.vocab != kVocab)) return fail("unexpected vocab size");
    kind = c.layer_kind;
    auto ptr = [&](const std::string& name, uint64_t bytes = 0) -> Result<const void*> {
        const load::WeightRef* r = w->find(name);
        if (!r || !r->ptr) return fail("tensor {} not loaded", name);
        if (bytes && r->info->bytes != bytes) return fail("tensor {} has {} bytes, expected {}", name, r->info->bytes, bytes);
        return static_cast<const void*>(r->ptr);
    };
#define GET(var, name, bytes)                         \
    const void* var;                                  \
    {                                                 \
        auto p_ = ptr(name, bytes);                   \
        if (!p_) return std::unexpected(p_.error());  \
        var = *p_;                                    \
    }
    auto u16 = [](const void* p) { return static_cast<const uint16_t*>(p); };
    auto hcmod = [&](const std::string& base, bool inject, hc::Module* m) -> Result<void> {
        GET(norm, base + ".hc_norm.weight", kW * 2);
        GET(down, base + ".input_mix_weight_down.weight", 256ull * kW * 2);
        GET(up, base + ".input_mix_weight_up.weight", 256ull * kW * 2);
        m->norm = u16(norm), m->down = u16(down), m->up = u16(up), m->inject = nullptr;
        fam_bytes[0] += kW * 2 + 2.0 * 256 * kW * 2;
        if (inject) {
            GET(inj, base + ".block_inject_weight.weight", 4ull * kW * 2);
            m->inject = u16(inj);
            fam_bytes[0] += 4.0 * kW * 2;
        }
        return {};
    };
    std::fill(std::begin(fam_bytes), std::end(fam_bytes), 0.0);
    trace_phase("weights: hyper-connections");
    if (!minicpm) {   // MiniCPM has no hyper-connections: plain residuals + norms instead
        for (int l = 0; l < kLayers; ++l) {
            FP4_TRY(hcmod(lname(l, "attn_hyper_connection"), true, &hc_attn[l]));
            FP4_TRY(hcmod(lname(l, "mlp_hyper_connection"), true, &hc_mlp[l]));
        }
        FP4_TRY(hcmod("model.language_model.hyper_connection_mixer", false, &hc_mixer));
    }

    int ng = 0, nq = 0;
    gdn.clear(), qsa.clear();
    trace_phase("weights: layers");
    for (int l = 0; l < kLayers; ++l) {
        if (kind[l] == model::LayerKind::gdn) {
            if (minicpm) trace_phase(std::format("weights: layer {} gdn", l));
            gdn_index[l] = ng++;
            GdnLayer g;
            GET(pa, lname(l, "linear_attn.in_proj_a.weight"), 32ull * kH * 2);
            GET(pb, lname(l, "linear_attn.in_proj_b.weight"), 32ull * kH * 2);
            GET(pqkv, lname(l, "linear_attn.in_proj_qkv.weight"), 1ull * gdn::kQkv * kH * 2);
            GET(pz, lname(l, "linear_attn.in_proj_z.weight"), 1ull * gdn::kValue * kH * 2);
            GET(po, lname(l, "linear_attn.out_proj.weight"), 1ull * kH * gdn::kValue * 2);
            GET(pconv, lname(l, "linear_attn.conv1d.weight"), 8192ull * 4 * 2);
            GET(palog, lname(l, "linear_attn.A_log"), 64);
            GET(pdt, lname(l, "linear_attn.dt_bias"), 64);
            GET(pnorm, lname(l, "linear_attn.norm.weight"), 256);
            const auto* ba = static_cast<const uint8_t*>(pa);
            // [a; b; qkv; z] stored back to back: one canonical product of 12,352 rows (its own K-plan, A1)
            g.fused = static_cast<const uint8_t*>(pb) == ba + 32 * kH * 2 &&
                      static_cast<const uint8_t*>(pqkv) == ba + 64 * kH * 2 &&
                      static_cast<const uint8_t*>(pz) == ba + (64ull + gdn::kQkv) * kH * 2;
            g.in = bf16_matrix(pa, kGdnProj, kH);
            g.a = bf16_matrix(pa, 32, kH);
            g.b = bf16_matrix(pb, 32, kH);
            g.qkv = bf16_matrix(pqkv, gdn::kQkv, kH);
            g.z = bf16_matrix(pz, gdn::kValue, kH);
            g.out = bf16_matrix(po, kH, gdn::kValue);
            gdn::Layer& L = g.L;
            L.w = {u16(pconv), u16(palog), u16(pdt), u16(pnorm)};
            L.m = proj + kOffM, L.ld_m = kGdnProj;
            L.z = proj + kOffZ, L.ld_z = kGdnProj;
            L.b = proj + kOffB, L.ld_b = kGdnProj;
            L.a = proj + kOffA, L.ld_a = kGdnProj;
            L.state_base = gdn_state + static_cast<size_t>(gdn_index[l]) * gdn::kStateFloats;
            L.state_stride = 30 * gdn::kStateFloats;
            L.stage = stage + static_cast<size_t>(gdn_index[l]) * kRows * gdn::kRowFloats;
            L.stage_b = L.stage + static_cast<size_t>(30) * kRows * gdn::kRowFloats;
            L.qs = qs;
            L.out = r, L.ld_out = gdn::kValue;
            L.o_debug = nullptr;
            L.silu_gate = minicpm;   // MiniCPM's gated output norm (docs/minicpm/02)
            L.slots = ctl_gpu->gslot;
            L.max_slots = ws;
            if (chunk_cap) {   // the chunk form: one sequence, in place, no staging
                gdn::Layer& C = g.Lc;
                C = L;
                C.m = cproj + kOffM, C.z = cproj + kOffZ, C.b = cproj + kOffB, C.a = cproj + kOffA;
                C.stage = nullptr, C.qs = nullptr, C.out = minicpm ? mc_r : nullptr;
                C.ld_out = gdn::kValue;
                C.out16 = minicpm ? nullptr : cx16, C.ld_out16 = gdn::kValue;
                C.slots = cctl_gpu->gslot, C.max_slots = 1;
            }
            g.Lf = L;
            g.Lf.slots = fctl_gpu->gslot, g.Lf.max_slots = opt.slots;
            gdn.push_back(g);
            fam_bytes[1] += (double)kGdnProj * kH * 2 + (double)kH * gdn::kValue * 2 + 8192.0 * 8 + 64 + 64 + 256 +
                            2.0 * gdn::kStateBytes;
        } else if (minicpm) {
            // MiniCPM full attention (docs/minicpm): the same projections, norms, rotary and gate as Qwen4, but
            // dense causal attention over all cells (dense::) instead of the QSA indexer. No indexer tensors,
            // no group keys, no budget.
            trace_phase(std::format("weights: layer {} attn", l));
            qsa_index[l] = nq++;
            QsaLayer a;
            GET(pq, lname(l, "self_attn.q_proj.weight"), 1ull * qsa::kQg * kH * 2);
            GET(pk, lname(l, "self_attn.k_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(pv, lname(l, "self_attn.v_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(po, lname(l, "self_attn.o_proj.weight"), 1ull * kH * qsa::kOut * 2);
            GET(nq_, lname(l, "self_attn.q_norm.weight"), 512);
            GET(nk_, lname(l, "self_attn.k_norm.weight"), 512);
            a.q = bf16_matrix(pq, qsa::kQg, kH);
            a.k = bf16_matrix(pk, qsa::kKv, kH);
            a.v = bf16_matrix(pv, qsa::kKv, kH);
            a.o = bf16_matrix(po, kH, qsa::kOut);
            qsa.push_back(a);
            dense::Layer dw{};
            dw.layer = qsa_index[l];
            dw.q = q, dw.ld_q = qsa::kQg;
            dw.k = k, dw.ld_k = qsa::kKv;
            dw.v = v, dw.ld_v = qsa::kKv;
            dw.qn = u16(nq_), dw.kn = u16(nk_);
            dw.inv = mc_inv;
            dw.pool = kv_pool, dw.pages = pages_dev, dw.ld_pages = ld_pages;
            dw.Q = mc_q, dw.gate = mc_gate, dw.O = mc_r;
            dw.slots = ctl_gpu->qslot, dw.max_slots = std::min(kQsaSlots, ws);
            dw.row_pos = mc_pos, dw.row_state = mc_state;
            dw.part = mc_part, dw.part_ml = mc_part_ml;   // window rows: flash decoding (dense.cu)
            dense::Layer dc = dw;
            dc.q = cproj + kCq, dc.ld_q = kGdnProj;
            dc.k = cproj + kCk, dc.ld_k = kGdnProj;
            dc.v = cproj + kCv, dc.ld_v = kGdnProj;
            dc.slots = cctl_gpu->qslot, dc.max_slots = 1;
            mc_attn[l] = McAttn{dw, dc};
            fam_bytes[2] += ((double)qsa::kQg + 2 * qsa::kKv) * kH * 2 + (double)kH * qsa::kOut * 2 + 1536;
        } else {
            qsa_index[l] = nq++;
            QsaLayer a;
            GET(pq, lname(l, "self_attn.q_proj.weight"), 1ull * qsa::kQg * kH * 2);
            GET(pk, lname(l, "self_attn.k_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(pv, lname(l, "self_attn.v_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(pik, lname(l, "self_attn.indexer.index_qk_proj.weight"), 1ull * qsa::kIk * kH * 2);
            GET(po, lname(l, "self_attn.o_proj.weight"), 1ull * kH * qsa::kOut * 2);
            GET(nq_, lname(l, "self_attn.q_norm.weight"), 512);
            GET(nk_, lname(l, "self_attn.k_norm.weight"), 512);
            GET(niq, lname(l, "self_attn.indexer.q_layernorm.weight"), 256);
            GET(nik, lname(l, "self_attn.indexer.k_layernorm.weight"), 256);
            a.q = bf16_matrix(pq, qsa::kQg, kH);
            a.k = bf16_matrix(pk, qsa::kKv, kH);
            a.v = bf16_matrix(pv, qsa::kKv, kH);
            a.ik = bf16_matrix(pik, qsa::kIk, kH);
            a.o = bf16_matrix(po, kH, qsa::kOut);
            qsa::Layer& L = a.L;
            L.layer = qsa_index[l];
            L.budget = qsa::kBudget;
            L.w = {u16(nq_), u16(nk_), u16(niq), u16(nik)};
            L.q = q, L.ld_q = qsa::kQg;
            L.k = k, L.ld_k = qsa::kKv;
            L.v = v, L.ld_v = qsa::kKv;
            L.ik = ik, L.ld_ik = qsa::kIk;
            L.pool = kv_pool, L.pages = pages_dev, L.ld_pages = ld_pages;
            L.tail = tail;
            L.qn = qn, L.iq = iq, L.scores = scores, L.ld_scores = ld_scores, L.sel = sel, L.hist = hist;
            L.part_o = part_o, L.part_ml = part_ml;
            L.rwin = rwin + static_cast<size_t>(qsa_index[l]) * qsa::scratch_rwin(kRows);
            L.out = u, L.ld_out = qsa::kOut;
            L.slots = ctl_gpu->qslot, L.max_slots = std::min(kQsaSlots, ws + leaf_cap);
            L.leaf_kv = leaf_kv + static_cast<size_t>(qsa_index[l]) * qsa::kLeafKvBytes;
            L.kv8 = kv8, L.kvq = kvq;
            if (chunk_cap) {   // the chunk form (qsa::prompt): its own scratch for chunk_cap rows
                qsa::Layer& C = a.Lc;
                C = L;
                C.q = cproj + kCq, C.ld_q = kGdnProj;
                C.k = cproj + kCk, C.ld_k = kGdnProj;
                C.v = cproj + kCv, C.ld_v = kGdnProj;
                C.ik = cproj + kCik, C.ld_ik = kGdnProj;
                C.qn = cqn, C.iq = ciq, C.scores = cscores, C.sel = csel, C.hist = chist;
                C.part_o = nullptr, C.part_ml = nullptr;
                C.rwin = crwin + static_cast<size_t>(qsa_index[l]) * qsa::scratch_rwin(chunk_cap);
                C.out = nullptr, C.out16 = cx16, C.ld_out16 = qsa::kOut;
                C.slots = cctl_gpu->qslot, C.max_slots = 1;
                C.leaf_kv = nullptr;
                // images: the rows' (t, h, w) from the chunk control when pos3_on (windows: none, pos + delta)
                C.pos3 = &cctl_gpu->pos3[0][0], C.pos3_on = &cctl_gpu->pos3_on;
            }
            qsa.push_back(a);
            fam_bytes[2] += ((double)qsa::kQg + 2 * qsa::kKv + qsa::kIk) * kH * 2 + (double)kH * qsa::kOut * 2 + 1536;
        }
        // MoE (codes and scales get their moe layout in relayout())
        GET(prouter, lname(l, "mlp.gate.weight"), 256ull * kH * 2);
        GET(pgate, lname(l, "mlp.shared_expert_gate.weight"), 1ull * kH * 2);
        if (minicpm) {
            trace_phase(std::format("weights: layer {} moe", l));
            // MiniCPM: routed experts NVFP4 as Qwen4's, but gate and up global scales differ (one scale each);
            // the shared expert is NVFP4 too (three separate products, in mc_sh_*), and moe()'s shared path is
            // skipped (no_shared: it read the zero buffers below only to add exactly 0).
            const load::ExpertLayer ex = w->experts(l);
            kern::MoeLayer& M = moe[l];
            M.router = prouter, M.gate_vec = pgate, M.sh_gu = mc_zero_gu, M.sh_down = mc_zero_dn;
            M.no_shared = true;
            M.gu_codes = ex.codes, M.gu_scales = ex.scales;
            M.dn_codes = ex.codes + kern::kMoeGuCodeBytes * kern::kMoeExperts;
            M.dn_scales = ex.scales + kern::kMoeGuScaleBytes * kern::kMoeExperts;
            M.gu_scale2 = ex.scale2;   // rewritten as [gate 256 | down 256 | up 256] in relayout()
            M.gu_up_scale2 = ex.scale2 + 2 * kern::kMoeExperts;
            M.gu_chains = 8;   // MiniCPM: the M1 proof's gate/up accumulation (prod_chains of the standalone matrix)
            M.dn_scale2 = ex.scale2 + kern::kMoeExperts;
            M.force = nullptr;
            for (int p = 0; p < 3; ++p) {
                const load::SharedMatrix sm = w->shared(l, p);
                kern::ProdMatrix& m = p == 0 ? mc_sh_gu[l] : p == 1 ? mc_sh_up[l] : mc_sh_dn[l];
                m.fmt = kern::WFmt::nvfp4;
                m.M = p == 2 ? kH : kern::kMoeInner;
                m.K = p == 2 ? kern::kMoeInner : kH;
                m.chains = kern::prod_chains(kern::WFmt::nvfp4, m.M, m.K);
                m.w = sm.codes, m.s = sm.scales, m.scale2 = sm.scale2_host;
            }
            GET(pinln, lname(l, "input_layernorm.weight"), 4096);
            mc_inln[l] = u16(pinln);
            GET(ppostln, lname(l, "post_attention_layernorm.weight"), 4096);
            mc_postln[l] = u16(ppostln);
            fam_bytes[3] += (256.0 + 1 + 1024 + 2048.0 * 512 / 2048) * kH * 2 + 8.0 * kExpertBytes;
        } else {
            GET(psg, lname(l, "mlp.shared_expert.gate_proj.weight"), 512ull * kH * 2);
            GET(psu, lname(l, "mlp.shared_expert.up_proj.weight"), 512ull * kH * 2);
            GET(psd, lname(l, "mlp.shared_expert.down_proj.weight"), 1ull * kH * 512 * 2);
            if (static_cast<const uint8_t*>(psu) != static_cast<const uint8_t*>(psg) + 512ull * kH * 2)
                return fail("layer {}: shared expert gate_proj and up_proj are not stored back to back", l);
            const load::ExpertLayer ex = w->experts(l);
            kern::MoeLayer& M = moe[l];
            M.router = prouter, M.gate_vec = pgate, M.sh_gu = psg, M.sh_down = psd;
            M.gu_codes = ex.codes, M.gu_scales = ex.scales;
            M.dn_codes = ex.codes + kern::kMoeGuCodeBytes * kern::kMoeExperts;
            M.dn_scales = ex.scales + kern::kMoeGuScaleBytes * kern::kMoeExperts;
            M.gu_scale2 = ex.scale2;                                  // rewritten as [gu 256 | dn 256 | up 256]
            M.dn_scale2 = ex.scale2 + kern::kMoeExperts;
            M.force = nullptr;
            fam_bytes[3] += (256.0 + 1 + 1024 + 2048.0 * 512 / 2048) * kH * 2 + 8.0 * kExpertBytes;
        }
    }
    // PLE (layer c.ple_layer; MiniCPM has none: no PLE, no n-gram table, ple_layer is -1)
    trace_phase("weights: ple");
    if (!minicpm) {
        const int l = c.ple_layer;
        GET(pk, lname(l, "ple.key_proj.weight"), 8192ull * kH * 2);
        GET(pv, lname(l, "ple.value_proj.weight"), 1ull * kH * kH * 2);
        GET(pnk, lname(l, "ple.norm_key.weight"), kW * 2);
        GET(pnq, lname(l, "ple.norm_query.weight"), kW * 2);
        GET(pnc, lname(l, "ple.norm_conv.weight"), kW * 2);
        GET(pconv, lname(l, "ple.conv1d.weight"), 8192ull * 4 * 2);
        ple_key = bf16_matrix(pk, kW, kH);
        ple_value = bf16_matrix(pv, kH, kH);
        ple::Consts cs{};
        auto host = [&](const std::string& name, void* dst, size_t bytes) -> Result<void> {
            const load::WeightRef* r = w->find(name);
            if (!r || !r->host || r->info->bytes != bytes) return fail("constant {} not available on the host", name);
            std::memcpy(dst, r->host, bytes);
            return {};
        };
        FP4_TRY(host(lname(l, "ple.ple_embedding.layer_multipliers"), cs.m, 24));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_heads_vocab_sizes"), cs.P, 128));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_heads_offsets"), cs.O, 128));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_embedding.weight_scale"), &cs.scale, 4));
        const load::Region& tbl = w->plan().regions[w->plan().ngram_region];
        if (tbl.bytes != ple::kTableRows * ple::kRowBytes) return fail("n-gram table has {} bytes", tbl.bytes);
        ple_gather.table = static_cast<const uint8_t*>(tbl.ptr);
        ple_gather.c = cs;
        ple_gather.rows = ctl_gpu->prow;
        ple_gather.nrows = &ctl_gpu->nrows;
        ple_gather.e = ple_e;
        ple_gather.g = nullptr;
        ple::Mix& m = ple_mix;
        m.w = {u16(pnk), u16(pnq), u16(pnc), u16(pconv)};
        m.rows = ctl_gpu->prow;
        m.nrows = &ctl_gpu->nrows;
        m.R = R;
        m.y = Y;
        m.w_in = Wv;
        m.K = ple_K;
        m.V = ple_V;
        m.ring = ring;
        m.ring_rows = kRingRows;
        m.work = ple_work;
        fam_bytes[4] = (8192.0 + 2048) * kH * 2 + 3.0 * kW * 2 + 8192.0 * 8 + 16 * 128;
    }
    trace_phase("weights: head");
    GET(phead, "lm_head.weight", 1ull * vocab_ * kH * 2);
    lm_head = phead;
    fam_bytes[5] = (double)vocab_ * kH * 2;
    fam_bytes[6] = drafter ? 2048.0 * 10240 * 2 + 5.0 * 2 * 256 * 2048 * 2 : 0;   // ring commit: fc, k, v
    GET(pemb, "model.language_model.embed_tokens.weight", 1ull * vocab_ * kH * 2);
    embed = u16(pemb);
    if (minicpm) {
        mc_head = bf16_matrix(phead, vocab_, kH);
        GET(pfin, "model.language_model.norm.weight", kH * 2);
        mc_finln = u16(pfin);
    }
#undef GET
    trace_phase("weights: drafter");
    if (drafter && dspark) {   // DSpark for MiniCPM (docs/minicpm/05)
        kern::DsWeights dw{};
        Result<void> err{};
        auto D = [&](const std::string& name) -> const uint16_t* {
            const load::WeightRef* r = w->find_drafter(name);
            if (!r || !r->ptr) {
                if (err) err = fail("dspark tensor {} not loaded", name);
                return nullptr;
            }
            return static_cast<const uint16_t*>(r->ptr);
        };
        dw.fc = D("fc.weight");
        dw.hidden_norm = D("hidden_norm.weight");
        for (int l = 0; l < kern::kDsLayers; ++l) {
            const std::string p = std::format("layers.{}.", l);
            kern::DsLayerWeights& y = dw.layer[l];
            y.input_norm = D(p + "input_layernorm.weight");
            y.q_proj = D(p + "self_attn.q_proj.weight");
            y.k_proj = D(p + "self_attn.k_proj.weight");
            y.v_proj = D(p + "self_attn.v_proj.weight");
            y.q_norm = D(p + "self_attn.q_norm.weight");
            y.k_norm = D(p + "self_attn.k_norm.weight");
            y.o_proj = D(p + "self_attn.o_proj.weight");
            y.post_norm = D(p + "post_attention_layernorm.weight");
            y.gate_proj = D(p + "mlp.gate_proj.weight");
            y.up_proj = D(p + "mlp.up_proj.weight");
            y.down_proj = D(p + "mlp.down_proj.weight");
        }
        dw.norm = D("norm.weight");
        dw.markov_w1 = D("markov_head.markov_w1.weight");
        dw.markov_w2 = D("markov_head.markov_w2.weight");
        dw.conf_w = D("confidence_head.proj.weight");
        dw.conf_b = D("confidence_head.proj.bias");
        dw.embed = embed;
        dw.lm_head = static_cast<const uint16_t*>(lm_head);
        dw.mask_token = w->plan().drafter_config.mask_token;
        dw.vocab = vocab_;
        if (!err) return err;
        dsmodel = kern::dspark_model(dw);
        dsmodel.scratch_slots = 1;
    } else if (drafter) {   // DFlash 2 as shipped (src/kern/draft README "What the engine calls" 1)
        kern::DraftWeights dw{};
        Result<void> err{};
        auto D = [&](const std::string& name) -> const uint16_t* {
            const load::WeightRef* r = w->find_drafter(name);
            if (!r || !r->ptr) {
                if (err) err = fail("drafter tensor {} not loaded", name);
                return nullptr;
            }
            return static_cast<const uint16_t*>(r->ptr);
        };
        dw.fc = D("fc.weight");
        dw.hidden_norm = D("hidden_norm.weight");
        for (int l = 0; l < kern::kDraftLayers; ++l) {
            const std::string p = std::format("layers.{}.", l);
            kern::DraftLayerWeights& y = dw.layer[l];
            y.input_norm = D(p + "input_layernorm.weight");
            y.attn_conv_base = D(p + "attention_conv.base_kernel");
            y.attn_conv_proj = D(p + "attention_conv.kernel_projection.weight");
            y.q_proj = D(p + "self_attn.q_proj.weight");
            y.k_proj = D(p + "self_attn.k_proj.weight");
            y.v_proj = D(p + "self_attn.v_proj.weight");
            y.q_norm = D(p + "self_attn.q_norm.weight");
            y.k_norm = D(p + "self_attn.k_norm.weight");
            y.o_proj = D(p + "self_attn.o_proj.weight");
            y.post_norm = D(p + "post_attention_layernorm.weight");
            y.mlp_conv_base = D(p + "mlp_conv.base_kernel");
            y.mlp_conv_proj = D(p + "mlp_conv.kernel_projection.weight");
            y.gate_proj = D(p + "mlp.gate_proj.weight");
            y.up_proj = D(p + "mlp.up_proj.weight");
            y.down_proj = D(p + "mlp.down_proj.weight");
        }
        dw.norm = D("norm.weight");
        dw.hidden_proj = D("candidate_selector.hidden_projection.weight");
        dw.pred_codebook = D("candidate_selector.predecessor_codebook");
        dw.succ_codebook = D("candidate_selector.successor_codebook");
        dw.embed = embed;
        dw.lm_head = static_cast<const uint16_t*>(lm_head);
        if (!err) return err;
        dmodel = kern::draft_model(dw);
        dmodel.scratch_slots = kDraftTier[draft_tiers - 1];
        // The fast drafter (screened head, NVFP4 matrices, tensor-core attention): drafts only, never output tokens,
        // so it is judged by acceptance (A7 gate passed). NIBBLER_DRAFT16=1 keeps the 16-bit drafter. Before any capture.
        if (!std::getenv("NIBBLER_DRAFT16")) {
            const std::vector<int> order = draft_vocab_order();
            FP4_CUDA(kern::draft_screen_build(dmodel, draft_screen, stream.get(), draft_vocab_env(), order.data(),
                                              static_cast<int>(order.size())));
            if (dmodel.hot && extra_host) {   // the prompt ids outside the hot set: the host needs the set
                std::vector<int> ids(static_cast<size_t>(dmodel.screen.M));
                FP4_CUDA(cudaMemcpy(ids.data(), dmodel.hot, ids.size() * 4, cudaMemcpyDeviceToHost));
                hot_host.assign(kVocab, 0);
                for (int id : ids) hot_host[static_cast<size_t>(id)] = 1;
                dmodel.extra = extra_dev;
                dmodel.extra_n = extra_dev + static_cast<size_t>(rings.count) * kern::kDraftExtra;
            }
            FP4_CUDA(kern::draft_compress(dmodel, draft_scratch, stream.get()));
        }
    }
    if (ng != 30 || nq != qsa::kLayers) return fail("layer plan: {} GDN and {} attention layers", ng, nq);
    return {};
}

// The routed experts and the shared expert into the forms src/kern/moe reads (one copy, in place). The KV pool is
// the scratch: nothing lives there before the first request.
Result<void> Core::Impl::relayout() {
    const auto t = Clock::now();
    const int E = kern::kMoeExperts;
    std::vector<float> s2(3ull * E);
    for (int l = 0; l < kLayers; ++l) {
        const load::ExpertLayer ex = w->experts(l);
        if (ex.code_stride != 1572864 || ex.scale_stride != 196608 || ex.down_codes != kern::kMoeGuCodeBytes ||
            ex.down_scales != kern::kMoeGuScaleBytes)
            return fail("layer {}: unexpected expert layout of the loader", l);
        FP4_CUDA(relayout_experts(const_cast<uint8_t*>(ex.codes), const_cast<uint8_t*>(ex.scales), E, kv_pool,
                                  stream.get()));
        // weight_scale_2 [e][gate, up, down] -> [gate 256 | down 256 | up 256]; Qwen4's gate == up is what moe
        // assumes, MiniCPM keeps its own gate and up scales (moe's gu_up_scale2).
        for (int e = 0; e < E; ++e) {
            const float g = ex.scale2_host[3 * e], up = ex.scale2_host[3 * e + 1], dn = ex.scale2_host[3 * e + 2];
            if (!minicpm && g != up) return fail("layer {} expert {}: gate and up weight_scale_2 differ ({} vs {})", l, e, g, up);
            s2[e] = g, s2[E + e] = dn, s2[2 * E + e] = up;
        }
        FP4_CUDA(cudaMemcpyAsync(const_cast<float*>(ex.scale2), s2.data(), s2.size() * 4, cudaMemcpyHostToDevice, stream.get()));
        FP4_CUDA(cudaStreamSynchronize(stream.get()));   // s2 is reused, the scratch too
        if (!minicpm) FP4_CUDA(interleave_shared(static_cast<uint16_t*>(const_cast<void*>(moe[l].sh_gu)), kv_pool, stream.get()));
    }
    FP4_TRY(stream.sync());
    relayout_s = seconds_since(t);
    return {};
}

namespace {

// Host E4M3 / E2M1 of the dense_w4 side file's RTN rows (the GDN in_proj_a / _b rows it does not hold): the same rule
// as draft.cu's quantiser (screen_scale without search, e2m1_code).
float e4m3_host(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(static_cast<float>(m), -9);
    return b & 0x80 ? -v : v;
}
int e4m3_rn_host(float x) {   // x >= 0: the nearest E4M3 byte (ties to the even byte), saturating at 448
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 0x7E;
    int best = 0;
    float bd = INFINITY;
    for (int b = 0; b <= 0x7E; ++b) {
        const float d = std::fabs(e4m3_host(b) - x);
        if (d < bd || (d == bd && !(b & 1))) bd = d, best = b;
    }
    return best;
}
uint32_t e2m1_host(float x) {
    const float a = std::fabs(x);
    const uint32_t m = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f);
    return (x < 0.f && m ? 8u : 0u) | m;
}

// SHA-256 of a file (Windows CNG), lower-case hex; empty on failure.
std::string sha256_file(const std::filesystem::path& p) {
    std::FILE* f = _wfopen(p.c_str(), L"rb");
    if (!f) return {};
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE h = nullptr;
    std::string hex;
    if (BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0)) &&
        BCRYPT_SUCCESS(BCryptCreateHash(alg, &h, nullptr, 0, nullptr, 0, 0))) {
        std::vector<uint8_t> buf(16u << 20);
        bool ok = true;
        for (size_t n; ok && (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;)
            ok = BCRYPT_SUCCESS(BCryptHashData(h, buf.data(), static_cast<ULONG>(n), 0));
        uint8_t d[32];
        if (ok && BCRYPT_SUCCESS(BCryptFinishHash(h, d, 32, 0)))
            for (uint8_t b : d) hex += std::format("{:02x}", b);
    }
    if (h) BCryptDestroyHash(h);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    std::fclose(f);
    return hex;
}

}  // namespace

// dense_w4 side file (coordinator, 2026-12-09; defaults since branch pr-w4def): a safetensors file with calibrated
// NVFP4 values of the dense matrices (GPTQ; names of the BF16 tensors they replace: <name>.weight U8 [N][K/2] (low
// nibble = even column), .weight_scale E4M3 [N][K/16], .weight_scale_2 F32), CoreOptions::w4_file (by default our
// own file, every dense_w4 matrix: <models>\w4\ or this machine's folder), NIBBLER_W4_FILE=<path> another one.
// Checked by SHA-256 (NIBBLER_W4_SHA256, default any of kW4Known). A missing or unreadable file or a wrong checksum
// turns dense_w4 OFF (K8 as without it, a WARNING line in the start log): never RTN for the serving set. NIBBLER_W4_FILE=rtn: every matrix by RTN at load (test
// form). In a checked file a matrix it lacks is made by RTN (the HDCharles file has no index q/k, GDN _a / _b).
// NIBBLER_W4_SKIP=<type>[@a[-b]],... (2026-12-09, which matrix types cost dense_w4's quality): those matrices stay K8
// under dense_w4; unset: kW4DefaultSkip (the gate's choice); `none`: nothing. Types gdn_in (the fused in_proj),
// gdn_out, attn_q, attn_k, attn_o, shared (gate+up and down); and attn_v, attn_ik (the index q/k projection), attn_o
// of layers 11, 15, 19: those stay BF16 (branch pr-w4dec); a..b model layers (0..39), every layer of the type without
// them. Calls with an unknown type are refused by w4_open.
static bool w4_skip_parse(std::string_view s, std::string_view type, int layer, std::string* bad) {
    static constexpr std::string_view kTypes[] = {"gdn_in", "gdn_out", "attn_q", "attn_k", "attn_o",
                                                  "attn_v", "attn_ik", "shared"};
    bool hit = false;
    for (size_t a0 = 0; a0 < s.size();) {
        size_t a1 = s.find(',', a0);
        if (a1 == std::string_view::npos) a1 = s.size();
        std::string_view tok = s.substr(a0, a1 - a0);
        a0 = a1 + 1;
        if (tok.empty()) continue;
        int lo = 0, hi = 1 << 20;
        if (const size_t at = tok.find('@'); at != std::string_view::npos) {
            const std::string r(tok.substr(at + 1));
            lo = hi = std::atoi(r.c_str());
            if (const size_t d = r.find('-'); d != std::string::npos) hi = std::atoi(r.c_str() + d + 1);
            tok = tok.substr(0, at);
        }
        if (bad && std::find(std::begin(kTypes), std::end(kTypes), tok) == std::end(kTypes)) *bad = std::string(tok);
        if (tok == type && layer >= lo && layer <= hi) hit = true;
    }
    return hit;
}

bool Core::Impl::w4_skip(std::string_view type, int layer) const {
    return w4 && !w4_skip_list.empty() && w4_skip_parse(w4_skip_list, type, layer, nullptr);
}

std::string Core::Impl::w4_skip_note() const {
    if (!w4 || w4_skip_list.empty()) return {};
    return std::format("; {}{}: {} matrices stay K8 (BF16 ones stay BF16)", w4_skip_env ? "NIBBLER_W4_SKIP=" : "skip ",
                       w4_skip_list, w4_kept) + (w4_skip_env ? "" : " (default)");
}

// At open, before the layout (so a refused file leaves the int29 form exactly, X16h included): the skip list, then
// the side file. dense_w4 runs only with a checked file (or NIBBLER_W4_FILE=rtn): otherwise it is switched off here.
Result<void> Core::Impl::w4_open() {
    if (!w4) return {};
    const char* sk = std::getenv("NIBBLER_W4_SKIP");
    w4_skip_env = sk != nullptr;
    w4_skip_list = !sk ? kW4DefaultSkip : std::string_view(sk) == "none" ? "" : sk;
    if (!w4_skip_list.empty()) {
        std::string bad;
        w4_skip_parse(w4_skip_list, "", -1, &bad);
        if (!bad.empty()) return fail("NIBBLER_W4_SKIP: {} (none, or gdn_in, gdn_out, attn_q, attn_k, attn_o, attn_v, attn_ik, shared, each [@a[-b]])", bad);
    }
    const char* e = std::getenv("NIBBLER_W4_FILE");
    if (e && std::string_view(e) == "rtn") {
        w4_note = "dense_w4: NIBBLER_W4_FILE=rtn: every matrix by RTN at load (a test form, not the gated values)\n";
        std::fputs(w4_note.c_str(), stderr);
        return {};
    }
    const std::filesystem::path p(e && *e ? std::string(e) : opt.w4_file);
    const char* es = std::getenv("NIBBLER_W4_SHA256");
    auto off = [&](const std::string& why) -> Result<void> {
        w4 = false;
        stage2g &= ~kStageDenseW4;
        w4_index.reset();
        if (w4_fp) std::fclose(w4_fp), w4_fp = nullptr;
        w4_note = std::format("WARNING: dense_w4 is OFF: {}. The dense matrices stay K8 / BF16 as without dense_w4 "
                              "(no RTN fallback; the server works, slower). --w4-file, NIBBLER_W4_FILE / "
                              "NIBBLER_W4_SHA256 choose the file; an installed server has it in <models>\\w4\\.\n", why);
        std::fputs(w4_note.c_str(), stderr);
        return {};
    };
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return off(std::format("side file {} not found", p.string()));
    const auto t = Clock::now();
    const std::string got = sha256_file(p);
    std::string what, want;
    if (es && *es) {
        want = es;
        if (got == want) what = "NIBBLER_W4_SHA256";
    } else {
        for (const W4Known& known : kW4Known) {
            want += (want.empty() ? "" : " or ") + std::string(known.sha, 8) + "...";
            if (got == known.sha) what = known.what;
        }
    }
    if (what.empty())
        return off(std::format("side file {}: sha256 {} is not {}", p.string(), got.empty() ? "(unreadable)" : got, want));
    auto idx = model::TensorIndex::open(p.parent_path());
    if (!idx) return off(std::format("side file {}: {}", p.string(), idx.error().message));
    w4_index = std::make_unique<model::TensorIndex>(std::move(*idx));
    w4_fp = _wfopen(p.c_str(), L"rb");
    if (!w4_fp) return off(std::format("side file {} cannot be opened", p.string()));
    w4_note = std::format("dense_w4: side file {} ({}, sha256 checked in {:.2f} s)\n", p.string(), what, seconds_since(t));
    return {};
}

// The matrix's rows from the side file: parts in row order, each a file tensor (all of one matrix sharing one
// weight_scale_2) or RTN rows (empty name: quantised here from the BF16 rows with the file's scale2; false if one of
// their blocks would saturate). Natural layout -> K3 fragment order (prod_nvfp4_layout) -> over the BF16 bytes.
// false (with a line in w4_note): something does not fit, the caller makes the matrix by RTN.
Result<bool> Core::Impl::w4_side(const kern::ProdMatrix& m, const std::vector<W4Part>& parts, kern::ProdMatrix* out,
                                  bool gu8) {
    const int M = m.M, K = m.K;
    auto no = [&](const std::string& why) -> Result<bool> {
        w4_note += std::format("dense_w4: {}x{} ({}): {}: RTN\n", M, K, parts.empty() ? "" : parts.back().name, why);
        return false;
    };
    auto rd = [&](const model::TensorInfo* ti, void* dst) {
        return _fseeki64(w4_fp, static_cast<long long>(ti->offset), SEEK_SET) == 0 &&
               std::fread(dst, 1, ti->bytes, w4_fp) == ti->bytes;
    };
    FP4_TRY(stream.sync());   // earlier conversions run on the stream; the copies below are plain cudaMemcpy
    float s2 = 0.f;
    for (const W4Part& p : parts) {
        if (p.name.empty()) continue;
        const model::TensorInfo* t2 = w4_index->find(p.name + ".weight_scale_2");
        if (!t2 || t2->dtype != model::DType::f32 || t2->bytes != 4) return no("no weight_scale_2");
        float sv2 = 0.f;
        if (!rd(t2, &sv2)) return no("read error");
        if (s2 != 0.f && sv2 != s2) return no("weight_scale_2 differs between the parts");
        s2 = sv2;
    }
    if (!(s2 > 0.f)) return no("no file part");
    std::vector<uint8_t> codes(static_cast<size_t>(M) * K / 2), scales(static_cast<size_t>(M) * K / 16);
    std::vector<uint16_t> bf;
    int row = 0;
    for (const W4Part& p : parts) {
        uint8_t* c = codes.data() + static_cast<size_t>(row) * K / 2;
        uint8_t* sc = scales.data() + static_cast<size_t>(row) * K / 16;
        if (!p.name.empty()) {
            const model::TensorInfo* tw = w4_index->find(p.name + ".weight");
            const model::TensorInfo* ts = w4_index->find(p.name + ".weight_scale");
            if (!tw || tw->dtype != model::DType::u8 || tw->ndim != 2 || tw->shape[0] != p.rows || tw->shape[1] != K / 2)
                return no(std::format("{}.weight missing or not U8 [{}][{}]", p.name, p.rows, K / 2));
            if (!ts || ts->dtype != model::DType::f8_e4m3 || ts->ndim != 2 || ts->shape[0] != p.rows || ts->shape[1] != K / 16)
                return no(std::format("{}.weight_scale missing or not E4M3 [{}][{}]", p.name, p.rows, K / 16));
            if (!rd(tw, c) || !rd(ts, sc)) return no("read error");
        } else {   // RTN rows with the file's scale2 (the device rows are still BF16 here)
            bf.resize(static_cast<size_t>(p.rows) * K);
            FP4_CUDA(cudaMemcpy(bf.data(), static_cast<const uint16_t*>(m.w) + static_cast<size_t>(row) * K, bf.size() * 2,
                                cudaMemcpyDeviceToHost));
            for (int rr = 0; rr < p.rows; ++rr)
                for (int b = 0; b < K / 16; ++b) {
                    float x[16], a = 0.f;
                    for (int j = 0; j < 16; ++j) {
                        x[j] = std::bit_cast<float>(static_cast<uint32_t>(bf[static_cast<size_t>(rr) * K + 16 * b + j]) << 16);
                        a = std::max(a, std::fabs(x[j]));
                    }
                    const float want = a / 6.f / s2;
                    if (want > 448.f) return no(std::format("RTN rows would saturate (block amax {} > 6 x 448 x scale2)", a));
                    const int sb = e4m3_rn_host(want);
                    const float sv = e4m3_host(sb) * s2;
                    sc[static_cast<size_t>(rr) * K / 16 + b] = static_cast<uint8_t>(sb);
                    for (int j = 0; j < 16; j += 2) {
                        const uint32_t lo = sv > 0.f ? e2m1_host(x[j] / sv) : 0u, hi = sv > 0.f ? e2m1_host(x[j + 1] / sv) : 0u;
                        c[static_cast<size_t>(rr) * K / 2 + 8 * b + j / 2] = static_cast<uint8_t>(lo | hi << 4);
                    }
                }
        }
        row += p.rows;
    }
    if (row != M) return no(std::format("parts hold {} rows, not {}", row, M));
    if (gu8) {   // [gate; up] -> fused row 16 i + j = gate row 8 i + j, 16 i + 8 + j = up row 8 i + j (the device's order)
        if (parts.size() != 2 || parts[0].rows != M / 2 || parts[1].rows != M / 2 || M % 16) return no("not gate + up");
        const std::vector<uint8_t> c0 = codes, s0 = scales;
        const size_t cb = static_cast<size_t>(K) / 2, sb = static_cast<size_t>(K) / 16;
        for (int fr = 0; fr < M; ++fr) {
            const int src = (fr & 8) ? M / 2 + 8 * (fr >> 4) + (fr & 7) : 8 * (fr >> 4) + (fr & 7);
            std::memcpy(codes.data() + fr * cb, c0.data() + src * cb, cb);
            std::memcpy(scales.data() + fr * sb, s0.data() + src * sb, sb);
        }
    }
    std::vector<uint8_t> cf(codes.size()), sf(scales.size());
    kern::prod_nvfp4_layout(codes.data(), scales.data(), M, K, cf.data(), sf.data());
    uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
    FP4_CUDA(cudaMemcpy(dst, cf.data(), cf.size(), cudaMemcpyHostToDevice));
    FP4_CUDA(cudaMemcpy(dst + cf.size(), sf.data(), sf.size(), cudaMemcpyHostToDevice));
    *out = kern::ProdMatrix{kern::WFmt::nvfp4, M, K, kern::prod_chains(kern::WFmt::nvfp4, M, K), dst, dst + cf.size(), s2};
    return true;
}

// dense_w4 calibration (NIBBLER_W4_HESS=<dir>, a debug switch, default off; 2026-12-09, branch pr-w4cal): one f32
// H = X^T X per input of a dense_w4 matrix (GDN in_proj input and out_proj input, attention q/k/v/index input and
// o_proj input, all 40 layers: 3.35 GB of device memory outside the arena; branch pr-w4def: also the shared expert's
// input (gate+up, sh_in) and its hs (down, sh_down) in the layers whose shared expert is K8, 0..19), accumulated by
// the prompt chunk graphs (record_chunk, prompt and score alike) from the bf16 rows the products read. Needs the bf16
// rows, so not with dense_w4 itself (calibrate on the serving set: the upstream values are the BF16 / K8 ones).
// NIBBLER_W4_HESS_SET=<what>,... captures only those kinds (gdn_in, gdn_out, attn_in, attn_o, sh_in, sh_down).
// Core::hess_dump writes the matrices (tools/w4cal).
Result<void> Core::Impl::hess_init() {
    const char* e = std::getenv("NIBBLER_W4_HESS");
    if (!e || !*e) return {};
    if (w4) return fail("NIBBLER_W4_HESS: calibrate without dense_w4 (its rows are f16)");
    if (!chunk_cap) return fail("NIBBLER_W4_HESS needs the prompt chunk path");
    hess_dir = e;
    const char* hs = std::getenv("NIBBLER_W4_HESS_SET");
    const std::string set = hs && *hs ? std::string(",") + hs + "," : std::string();
    auto add = [&](int l, int which, int K, const char* w) {
        hess_at[l][which] = -1;
        if (!set.empty() && set.find(std::string(",") + w + ",") == std::string::npos) return;
        hess_at[l][which] = static_cast<int>(hess.size());
        hess.push_back({l, K, w, nullptr});
    };
    for (int l = 0; l < kLayers; ++l) {
        const bool g = kind[l] == model::LayerKind::gdn;
        add(l, 0, kH, g ? "gdn_in" : "attn_in");
        add(l, 1, g ? gdn::kValue : qsa::kOut, g ? "gdn_out" : "attn_o");
        hess_at[l][2] = hess_at[l][3] = -1;
        if (moe[l].sh_gu8.w) {   // the K8 shared expert (kStageShared): its inputs are the bf16 xb and hs
            add(l, 2, kH, "sh_in");
            add(l, 3, kern::kMoeInner, "sh_down");
        }
    }
    if (minicpm) {   // the lm_head input (the final norm's output; record_chunk accumulates it, see mc_hacc)
        mc_hess_head = static_cast<int>(hess.size());
        hess.push_back({kLayers, kH, "head_in", nullptr});
    }
    if (hess.empty()) return fail("NIBBLER_W4_HESS_SET={} selects nothing", hs ? hs : "");
    size_t total = 0;
    for (Hess& h : hess) {
        const size_t b = static_cast<size_t>(h.K) * h.K * 4;
        FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&h.H), b));
        FP4_CUDA(cudaMemset(h.H, 0, b));
        total += b;
    }
    FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&hess_n), hess.size() * 8));
    FP4_CUDA(cudaMemset(hess_n, 0, hess.size() * 8));
    std::fprintf(stderr, "NIBBLER_W4_HESS: %zu input Hessians, %.2f GB, dump to %s\n", hess.size(), total / 1e9, e);
    return {};
}

// dense_w4: one BF16 matrix -> NVFP4 in place (codes, then the E4M3 scales, in the tensor's own bytes; K3 fragment
// order of src/kern/prod). From the side file when one is open (w4_side, `parts`); else with draft.h nvfp4_compress:
// scale2 = amax / (6 448), per 16 values e4m3(amax_16 / 6 / scale2), codes rounded to the nearest E2M1 value
// (NIBBLER_W4_SEARCH=1: the drafter's +-1 scale search by squared error). No kernel depends on where they came from.
Result<void> Core::Impl::convert_w4(const kern::ProdMatrix& m, kern::ProdMatrix* out, const std::vector<W4Part>& parts,
                                     bool gu8) {
    if (m.fmt != kern::WFmt::bf16 || m.M % 16 || m.K % 256) return fail("dense_w4: {}x{} cannot be NVFP4", m.M, m.K);
    if (w4_index && !parts.empty()) {
        const int M = m.M, K = m.K;
        auto sr = w4_side(m, parts, out, gu8);
        if (!sr) return std::unexpected(sr.error());
        if (*sr) {
            w4_k8 += static_cast<double>(kern::k8_bytes(M, K));
            w4_bytes += static_cast<double>(M) * K * 9 / 16;
            ++w4_count, ++w4_file_count;
            return {};
        }
    }
    const size_t need = static_cast<size_t>(m.M) * m.K / 16 * 9 + 256;
    if (static_cast<double>(kv_pages) * page_b < static_cast<double>(need)) return fail("KV pool too small for the conversion");
    static const bool search = [] {
        const char* e = std::getenv("NIBBLER_W4_SEARCH");
        return e && std::string_view(e) == "1";
    }();
    FP4_CUDA(kern::nvfp4_compress(static_cast<const uint16_t*>(m.w), m.M, m.K, kv_pool, stream.get(), out, search));
    w4_k8 += static_cast<double>(kern::k8_bytes(m.M, m.K));
    w4_bytes += static_cast<double>(m.M) * m.K * 9 / 16;
    ++w4_count;
    return {};
}

// Stage 2 (design A6): the selected groups' BF16 matrices become K8 matrices in place - codes and row scales in the
// first k8_bytes of the tensor's own bytes (one copy; the rest of the BF16 bytes stays unused). The quantization
// writes to the KV pool (nothing lives there before the first request), then the result is copied over the tensor.
Result<void> Core::Impl::convert_stage2() {
    const auto t = Clock::now();
    cudaStream_t cs = stream.get();
    auto convert = [&](const kern::ProdMatrix& m, kern::K8Matrix* out) -> Result<void> {
        if (mc_k8f) {   // MiniCPM calibrated int8: the file's fragment-order codes and F32 row scales of
                        // mc_k8_name over the tensor's front bytes (k8_bytes layout), no RTN.
            const model::TensorInfo* tw = w4_index->find(mc_k8_name + ".weight");
            const model::TensorInfo* ts = w4_index->find(mc_k8_name + ".weight_scale");
            if (!tw || !ts) return {};   // not in the file (a partial file, sequential calibration): BF16
            if (tw->dtype != model::DType::u8 || tw->ndim != 2 || tw->shape[0] != m.M || tw->shape[1] != m.K ||
                ts->dtype != model::DType::f32 || ts->ndim != 1 || ts->shape[0] != m.M)
                return fail("MiniCPM int8 side file: {} has the wrong shape for {}x{}", mc_k8_name, m.M, m.K);
            auto rd = [&](const model::TensorInfo* ti, void* dst, size_t bytes) {
                return _fseeki64(w4_fp, static_cast<long long>(ti->offset), SEEK_SET) == 0 &&
                       std::fread(dst, 1, bytes, w4_fp) == bytes;
            };
            FP4_TRY(stream.sync());   // earlier conversions run on the stream; the copies below are plain
            std::vector<uint8_t> codes(static_cast<size_t>(m.M) * m.K);
            std::vector<float> scales(static_cast<size_t>(m.M));
            if (!rd(tw, codes.data(), codes.size()) || !rd(ts, scales.data(), scales.size() * 4))
                return fail("MiniCPM int8 side file: {} read error", mc_k8_name);
            uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
            FP4_CUDA(cudaMemcpy(dst, codes.data(), codes.size(), cudaMemcpyHostToDevice));
            FP4_CUDA(cudaMemcpy(dst + codes.size(), scales.data(), scales.size() * 4, cudaMemcpyHostToDevice));
            *out = kern::K8Matrix{m.M, m.K, kern::prod8_chains(m.M, m.K), dst,
                                  reinterpret_cast<const float*>(dst + codes.size())};
            k8_freed += static_cast<double>(m.M) * m.K * 2 - static_cast<double>(kern::k8_bytes(m.M, m.K));
            return {};
        }
        const size_t b8 = kern::k8_bytes(m.M, m.K);
        if (static_cast<double>(kv_pages) * page_b < static_cast<double>(b8)) return fail("KV pool too small for the conversion");
        uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
        FP4_CUDA(kern::prod8_quantize(static_cast<const uint16_t*>(m.w), m.M, m.K, kv_pool,
                                      reinterpret_cast<float*>(kv_pool + static_cast<size_t>(m.M) * m.K), cs));
        FP4_CUDA(cudaMemcpyAsync(dst, kv_pool, b8, cudaMemcpyDeviceToDevice, cs));
        *out = kern::K8Matrix{m.M, m.K, kern::prod8_chains(m.M, m.K), dst,
                              reinterpret_cast<const float*>(dst + static_cast<size_t>(m.M) * m.K)};
        k8_freed += static_cast<double>(m.M) * m.K * 2 - static_cast<double>(b8);
        return {};
    };
    // prompt_k8: one BF16 matrix -> NVFP4 (convert_w4, the front of its bytes) AND K8 (behind it, at the next 256 B:
    // 9/16 + 1 of the BF16 2 bytes per value, so both fit in place). K8 is quantized first (into the KV pool, behind
    // what convert_w4's RTN path uses there), then copied behind the NVFP4 bytes: the same values as convert() gives.
    auto both = [&](const kern::ProdMatrix& m, kern::ProdMatrix* out4, kern::K8Matrix* out8,
                    const std::vector<W4Part>& parts) -> Result<void> {
        const int M = m.M, K = m.K;
        const size_t mk = static_cast<size_t>(M) * K, b8 = kern::k8_bytes(M, K);
        const size_t at = (mk / 16 * 9 + 255) / 256 * 256, so = (mk / 16 * 9 + 256 + 255) / 256 * 256;
        if (at + b8 > mk * 2) return fail("prompt_k8: {}x{}: NVFP4 + K8 do not fit in the BF16 bytes", M, K);
        if (static_cast<double>(kv_pages) * page_b < static_cast<double>(so + b8)) return fail("KV pool too small for the conversion");
        uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
        FP4_CUDA(kern::prod8_quantize(static_cast<const uint16_t*>(m.w), M, K, kv_pool + so,
                                      reinterpret_cast<float*>(kv_pool + so + mk), cs));
        FP4_TRY(convert_w4(m, out4, parts));   // syncs the stream before it writes (w4_side) / runs on it (RTN)
        FP4_CUDA(cudaMemcpyAsync(dst + at, kv_pool + so, b8, cudaMemcpyDeviceToDevice, cs));
        FP4_TRY(stream.sync());
        *out8 = kern::K8Matrix{M, K, kern::prod8_chains(M, K), dst + at, reinterpret_cast<const float*>(dst + at + mk)};
        ++pk8_count, pk8_bytes += static_cast<double>(b8);
        return {};
    };
    if (const char* nv = std::getenv("NIBBLER_GATE_NULL"); nv && !gdn.empty()) {
        // the gate's null candidates (tests/gate/README.md): stage 1 with one ulp of one weight changed, to measure
        // the noise floor of the gate metrics. 1: the first GDN layer's in_proj_a row 0, column 0; n > 1: a weight
        // of a GDN in_proj (a, b, qkv, z) picked by a hash of n
        const int nsel = std::max(1, std::atoi(nv));
        size_t layer = 0, off = 0;
        if (nsel > 1) {
            uint64_t h = static_cast<uint64_t>(nsel) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
            layer = h % gdn.size();
            h *= 0x94D049BB133111EBull, h ^= h >> 31;
            off = h % (static_cast<size_t>(gdn[layer].fused ? kGdnProj : 32) * kH);
        }
        uint16_t u1 = 0;
        auto* w0 = static_cast<uint16_t*>(const_cast<void*>(gdn[layer].fused ? gdn[layer].in.w : gdn[layer].a.w)) + off;
        FP4_CUDA(cudaMemcpy(&u1, w0, 2, cudaMemcpyDeviceToHost));
        u1 ^= 1;
        FP4_CUDA(cudaMemcpy(w0, &u1, 2, cudaMemcpyHostToDevice));
        stage2g = 0, w4 = false;
        null_weight = true;
    }
    if (const char* fq = std::getenv("NIBBLER_GATE_FAKEQ"); fq && *fq) {
        // gate audit (tests/gate/README.md): stage 1 with parts of the K8 groups replaced by their int8-row values
        // (K8's amax / 127 scale and RN codes, q * s rounded back to BF16): which part of a group costs the quality.
        // A list of gdn.ab (in_proj_a and _b), gdn.qkvz, gdn.out, attn.qkv, attn.q, attn.k, attn.v, attn.o. The attn
        // parts take options: .gN a power-of-two scale 2^-e per N values of a row (e <= 15, the largest with
        // amax_group 2^e <= amax_row: the K8 group form of design A6), .bB codes of B bits (default 8), .dK the
        // scale times 1 + K / 1000 (the same precision, other roundings), @a-b or @a only attention layers a..b (0..9).
        const std::string parts = std::string(",") + fq + ",";
        auto has = [&](const std::string& p) { return parts.find("," + p + ",") != std::string::npos; };
        std::vector<uint16_t> buf;
        auto fake = [&](const void* w, size_t row0, size_t rows, size_t K, size_t group = 0, int bits = 8,
                        float stretch = 1.f) -> Result<void> {
            const float lv = static_cast<float>((1 << (bits - 1)) - 1);
            auto* p = static_cast<uint16_t*>(const_cast<void*>(w)) + row0 * K;
            buf.resize(rows * K);
            FP4_CUDA(cudaMemcpy(buf.data(), p, buf.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t r = 0; r < rows; ++r) {
                uint16_t* row = buf.data() + r * K;
                auto f = [](uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); };
                float amax = 0.f;
                for (size_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(f(row[c])));
                const float s = amax / lv * stretch;
                const size_t gs = group ? group : K;
                for (size_t g0 = 0; g0 < K && s > 0.f; g0 += gs) {
                    float ga = 0.f;
                    for (size_t c = g0; c < g0 + gs; ++c) ga = std::max(ga, std::fabs(f(row[c])));
                    int e = 0;
                    while (group && e < 15 && ga > 0.f && std::ldexp(ga, e + 1) <= amax) ++e;
                    const float sg = std::ldexp(s, -e);
                    for (size_t c = g0; c < g0 + gs; ++c) {
                        const float q = std::clamp(std::nearbyint(f(row[c]) / sg), -lv, lv);
                        const uint32_t u = std::bit_cast<uint32_t>(q * sg);
                        row[c] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // RN to bf16
                    }
                }
            }
            FP4_CUDA(cudaMemcpy(p, buf.data(), buf.size() * 2, cudaMemcpyHostToDevice));
            return {};
        };
        for (const GdnLayer& g : gdn) {
            if (has("gdn.ab")) {
                FP4_TRY(fake(g.a.w, 0, 32, kH));
                FP4_TRY(fake(g.b.w, 0, 32, kH));
            }
            if (has("gdn.qkvz")) {
                FP4_TRY(fake(g.qkv.w, 0, gdn::kQkv, kH));
                FP4_TRY(fake(g.z.w, 0, gdn::kValue, kH));
            }
            if (has("gdn.out")) FP4_TRY(fake(g.out.w, 0, kH, gdn::kValue));
        }
        for (size_t li = 0; li < qsa.size(); ++li) {
            const QsaLayer& a = qsa[li];
            if (has("attn.qkv")) {
                FP4_TRY(fake(a.q.w, 0, static_cast<size_t>(a.q.M), static_cast<size_t>(a.q.K)));
                FP4_TRY(fake(a.k.w, 0, static_cast<size_t>(a.k.M), static_cast<size_t>(a.k.K)));
                FP4_TRY(fake(a.v.w, 0, static_cast<size_t>(a.v.M), static_cast<size_t>(a.v.K)));
            }
            for (size_t a0 = 1; a0 < parts.size();) {   // the tokens attn.<q|k|v|o>[.gN][.bB][@a[-b]]
                const size_t a1 = parts.find(',', a0);
                const std::string tok = parts.substr(a0, a1 - a0);
                a0 = a1 + 1;
                if (tok.size() < 6 || !tok.starts_with("attn.") || (tok.size() > 6 && tok[6] != '.' && tok[6] != '@')) continue;
                const kern::ProdMatrix* m = tok[5] == 'q' ? &a.q : tok[5] == 'k' ? &a.k : tok[5] == 'v' ? &a.v : tok[5] == 'o' ? &a.o : nullptr;
                if (!m) continue;
                size_t group = 0;
                int bits = 8, lo = 0, hi = 9;
                if (const size_t g = tok.find(".g"); g != std::string::npos) group = std::strtoul(tok.c_str() + g + 2, nullptr, 10);
                if (const size_t b = tok.find(".b"); b != std::string::npos) bits = std::atoi(tok.c_str() + b + 2);
                float stretch = 1.f;   // .dK: the scale times 1 + K / 1000 (another rounding of the same precision)
                if (const size_t d = tok.find(".d"); d != std::string::npos) stretch = 1.f + std::atoi(tok.c_str() + d + 2) / 1000.f;
                if (const size_t at = tok.find('@'); at != std::string::npos) {
                    lo = hi = std::atoi(tok.c_str() + at + 1);
                    if (const size_t d = tok.find('-', at); d != std::string::npos) hi = std::atoi(tok.c_str() + d + 1);
                }
                if (static_cast<int>(li) < lo || static_cast<int>(li) > hi || bits < 2 || bits > 16 || (group && m->K % group)) continue;
                FP4_TRY(fake(m->w, 0, static_cast<size_t>(m->M), static_cast<size_t>(m->K), group, bits, stretch));
            }
        }
        stage2g = 0, w4 = false;
        null_weight = true;
    }
    if ((stage2g & kStageGdn) && !minicpm) {
        bool all_fused = true;
        for (const GdnLayer& g : gdn) all_fused = all_fused && g.fused;
        if (!all_fused) stage2g &= ~kStageGdn;   // the K8 path needs [a; b; qkv; z] back to back (this checkpoint has it)
        else {
            for (int l = 0; l < kLayers; ++l) {
                if (kind[l] != model::LayerKind::gdn) continue;
                GdnLayer& g = gdn[gdn_index[l]];
                // dense_w4: NVFP4 instead of K8 (in / out become K3 matrices), each unless NIBBLER_W4_SKIP keeps it
                // K8 (then in8 / out8 hold it and the other one is NVFP4); the side file has in_proj_qkv and _z
                // (one scale2), not _a / _b: those rows by RTN with that scale2
                const double in_mk = (double)kGdnProj * kH, out_mk = (double)kH * gdn::kValue;
                // (a side file may hold _a and _b too, with the same scale2: then those rows come from it as well)
                if (w4 && !w4_skip("gdn_in", l)) {
                    const std::string na = lname(l, "linear_attn.in_proj_a"), nb = lname(l, "linear_attn.in_proj_b");
                    const bool ab = w4_index && w4_index->find(na + ".weight") && w4_index->find(nb + ".weight");
                    std::vector<W4Part> parts;
                    if (ab) parts = {{na, 32}, {nb, 32}};
                    else parts = {{"", 64}};
                    parts.push_back({lname(l, "linear_attn.in_proj_qkv"), gdn::kQkv});
                    parts.push_back({lname(l, "linear_attn.in_proj_z"), gdn::kValue});
                    if (prompt_k8) FP4_TRY(both(g.in, &g.in, &g.in8, parts));   // in8: prompt chunks only
                    else FP4_TRY(convert_w4(g.in, &g.in, parts));
                    g.w4 = true;
                    fam_bytes[1] -= in_mk * (2 - 9.0 / 16);
                } else {
                    FP4_TRY(convert(g.in, &g.in8));
                    w4_kept += w4;
                    fam_bytes[1] -= in_mk - 4.0 * kGdnProj;
                }
                if (w4 && !w4_skip("gdn_out", l)) {
                    if (prompt_k8) FP4_TRY(both(g.out, &g.out, &g.out8, {{lname(l, "linear_attn.out_proj"), kH}}));
                    else FP4_TRY(convert_w4(g.out, &g.out, {{lname(l, "linear_attn.out_proj"), kH}}));
                    g.Lc.out16_h = true;   // prompt chunks: r as f16(bf16(r)), decode's Z16 rows (round_z)
                    fam_bytes[1] -= out_mk * (2 - 9.0 / 16);
                } else {
                    FP4_TRY(convert(g.out, &g.out8));
                    w4_kept += w4;
                    fam_bytes[1] -= out_mk - 4.0 * kH;
                }
                g.k8 = g.in8.w || g.out8.w;
            }
        }
    }
    if (minicpm && mc_k8_gdn) {   // MiniCPM dense matrices -> K8 (docs/minicpm/04): each GDN layer's four
                                  // in_proj parts and out_proj (the separate matrices its record paths run).
        for (int l = 0; l < kLayers; ++l) {
            if (kind[l] != model::LayerKind::gdn) continue;
            GdnLayer& g = gdn[gdn_index[l]];
            if (mc_k8_gab) {
                mc_k8_name = lname(l, "linear_attn.in_proj_a");
                FP4_TRY(convert(g.a, &g.a8));
                mc_k8_name = lname(l, "linear_attn.in_proj_b");
                FP4_TRY(convert(g.b, &g.b8));
                fam_bytes[1] -= 64.0 * kH - 4.0 * 64;
            }
            if (mc_k8_gqkvz) {
                mc_k8_name = lname(l, "linear_attn.in_proj_qkv");
                FP4_TRY(convert(g.qkv, &g.qkv8));
                mc_k8_name = lname(l, "linear_attn.in_proj_z");
                FP4_TRY(convert(g.z, &g.z8));
                fam_bytes[1] -= (double)(gdn::kQkv + gdn::kValue) * kH - 4.0 * (gdn::kQkv + gdn::kValue);
            }
            if (mc_k8_gout) {
                mc_k8_name = lname(l, "linear_attn.out_proj");
                FP4_TRY(convert(g.out, &g.out8));
                fam_bytes[1] -= (double)kH * gdn::kValue - 4.0 * kH;
            }
        }
    }
    if (minicpm && mc_k8f && !mc_k8_attn_skip) {   // the attention matrices from the int8 side file
                                                   // (stage2g's attn bits stay clear for MiniCPM, so the
                                                   // Qwen4 part() conversion below does not RTN them)
        for (int l = 0; l < kLayers; ++l) {
            if (kind[l] == model::LayerKind::gdn) continue;
            QsaLayer& a = qsa[qsa_index[l]];
            mc_k8_name = lname(l, "self_attn.q_proj");
            FP4_TRY(convert(a.q, &a.q8));
            mc_k8_name = lname(l, "self_attn.k_proj");
            FP4_TRY(convert(a.k, &a.k8m));
            mc_k8_name = lname(l, "self_attn.v_proj");
            FP4_TRY(convert(a.v, &a.v8));
            mc_k8_name = lname(l, "self_attn.o_proj");
            FP4_TRY(convert(a.o, &a.o8));
            fam_bytes[2] -= (double)(qsa::kQg + 2 * qsa::kKv) * kH - 4.0 * (qsa::kQg + 2 * qsa::kKv) +
                            (double)kH * qsa::kOut - 4.0 * kH;
        }
    }
    if (minicpm && mc_k8_head &&
        static_cast<double>(kv_pages) * page_b >= static_cast<double>(kern::k8_bytes(mc_head.M, mc_head.K))) {
        // lm_head -> K8 (when the KV pool can hold its conversion scratch; else the head stays BF16).
        mc_k8_name = "lm_head";
        FP4_TRY(convert(mc_head, &mc_head8));
        fam_bytes[5] -= (double)mc_head.M * mc_head.K - 4.0 * mc_head.M;
    }
    if (minicpm && mc_w4) {   // MiniCPM dense matrices -> calibrated NVFP4 in place (the side file opened in
                              // open(); convert_w4 takes each matrix's rows from it, else RTN). The four GDN
                              // in_proj parts convert separately: the solver wrote them with the fused
                              // group's one scale2, which each part's file tensors carry.
                              // NIBBLER_MC_W4_SKIP=<types> (measurement): those types stay BF16.
        const std::string mc_skip = [] {
            const char* e = std::getenv("NIBBLER_MC_W4_SKIP");
            return e && *e ? std::string(",") + e + "," : std::string();
        }();
        auto mc_w4s = [&](const char* t) {
            return mc_skip.find(std::string(",") + t + ",") != std::string::npos;
        };
        for (int l = 0; l < kLayers; ++l) {
            if (kind[l] == model::LayerKind::gdn) {
                GdnLayer& g = gdn[gdn_index[l]];
                if (!mc_w4s("gdn_in")) {
                    FP4_TRY(convert_w4(g.a, &g.a, {{lname(l, "linear_attn.in_proj_a"), 32}}));
                    FP4_TRY(convert_w4(g.b, &g.b, {{lname(l, "linear_attn.in_proj_b"), 32}}));
                    FP4_TRY(convert_w4(g.qkv, &g.qkv, {{lname(l, "linear_attn.in_proj_qkv"), gdn::kQkv}}));
                    FP4_TRY(convert_w4(g.z, &g.z, {{lname(l, "linear_attn.in_proj_z"), gdn::kValue}}));
                    fam_bytes[1] -= (double)kGdnProj * kH * (2 - 9.0 / 16);
                }
                if (!mc_w4s("gdn_out")) {
                    FP4_TRY(convert_w4(g.out, &g.out, {{lname(l, "linear_attn.out_proj"), kH}}));
                    fam_bytes[1] -= (double)kH * gdn::kValue * (2 - 9.0 / 16);
                }
            } else {
                QsaLayer& a = qsa[qsa_index[l]];
                if (!mc_w4s("attn_q")) {
                    FP4_TRY(convert_w4(a.q, &a.q, {{lname(l, "self_attn.q_proj"), qsa::kQg}}));
                    fam_bytes[2] -= (double)qsa::kQg * kH * (2 - 9.0 / 16);
                }
                if (!mc_w4s("attn_k")) {
                    FP4_TRY(convert_w4(a.k, &a.k, {{lname(l, "self_attn.k_proj"), qsa::kKv}}));
                    fam_bytes[2] -= (double)qsa::kKv * kH * (2 - 9.0 / 16);
                }
                if (!mc_w4s("attn_v")) {
                    FP4_TRY(convert_w4(a.v, &a.v, {{lname(l, "self_attn.v_proj"), qsa::kKv}}));
                    fam_bytes[2] -= (double)qsa::kKv * kH * (2 - 9.0 / 16);
                }
                if (!mc_w4s("attn_o")) {
                    FP4_TRY(convert_w4(a.o, &a.o, {{lname(l, "self_attn.o_proj"), kH}}));
                    fam_bytes[2] -= (double)kH * qsa::kOut * (2 - 9.0 / 16);
                }
            }
        }
        if (!mc_w4s("head")) {
            FP4_TRY(convert_w4(mc_head, &mc_head, {{"lm_head", vocab_}}));
            fam_bytes[5] -= (double)vocab_ * kH * (2 - 9.0 / 16);
        }
    }
    // The model layers whose part a group converts (bit l = layer l): o_proj and the shared expert only where the gate
    // measured them harmless (tests/gate/README.md, M9: their forced delta NLL is spread over the layers, about
    // +0.001 to +0.004 per layer for o_proj in layers 11-19 and +0.0026 for the shared expert of layers 20-39).
    // Gate audit: NIBBLER_GATE_LAYERS=a-b (or a) converts the attn parts and the shared expert in layers a..b instead.
    uint64_t mask_qkv = ~0ull, mask_o = minicpm ? ~0ull : kAttnOLayers, mask_shared = kSharedLayers;
    if (const char* gl = std::getenv("NIBBLER_GATE_LAYERS"); gl && *gl) {
        const int lo = std::atoi(gl);
        const char* d = std::strchr(gl, '-');
        const int hi = d ? std::atoi(d + 1) : lo;
        uint64_t m = 0;
        for (int l = std::max(lo, 0); l <= std::min(hi, kLayers - 1); ++l) m |= 1ull << l;
        mask_qkv = mask_o = mask_shared = m;
    }
    if (stage2g & kStageAttn) {   // each part on its own (q, k, v, o), so the gate can judge them one by one
        auto part = [&](unsigned bit, kern::ProdMatrix QsaLayer::*bf, kern::K8Matrix QsaLayer::*k8, uint64_t mask) -> Result<void> {
            if (!(stage2g & bit)) return {};
            for (int l = 0; l < kLayers; ++l) {
                if (kind[l] == model::LayerKind::gdn || !(mask >> l & 1)) continue;
                QsaLayer& a = qsa[qsa_index[l]];
                const kern::ProdMatrix& m = a.*bf;
                const double mk = static_cast<double>(m.M) * m.K;
                const char* skip_t = bit == kStageAttnQ ? "attn_q" : bit == kStageAttnK ? "attn_k" : "attn_o";
                if (w4 && bit != kStageAttnV && w4_skip(skip_t, l)) ++w4_kept;   // NIBBLER_W4_SKIP: stays K8
                else if (w4 && bit != kStageAttnV) {   // dense_w4: the BF16 matrix becomes an NVFP4 one (K3), no K8
                    const char* nm = bit == kStageAttnQ ? "self_attn.q_proj" : bit == kStageAttnK ? "self_attn.k_proj"
                                                                                                  : "self_attn.o_proj";
                    if (prompt_k8) FP4_TRY(both(m, &(a.*bf), &(a.*k8), {{lname(l, nm), m.M}}));   // k8: prompt chunks
                    else FP4_TRY(convert_w4(m, &(a.*bf), {{lname(l, nm), m.M}}));
                    if (bit == kStageAttnO) {
                        a.Lc.out16_h = true;   // prompt chunks: u as f16(bf16(u))
                        // decode windows: the merge writes f16(bf16(u)) into Z16 itself (no round_z pass before o_proj)
                        a.L.out16 = Z16, a.L.ld_out16 = qsa::kOut, a.L.out16_h = true;
                    }
                    fam_bytes[2] -= mk * (2 - 9.0 / 16);
                    continue;
                }
                fam_bytes[2] -= mk - 4.0 * m.M;
                FP4_TRY(convert(a.*bf, &(a.*k8)));
            }
            return {};
        };
        FP4_TRY(part(kStageAttnQ, &QsaLayer::q, &QsaLayer::q8, mask_qkv));
        FP4_TRY(part(kStageAttnK, &QsaLayer::k, &QsaLayer::k8m, mask_qkv));
        FP4_TRY(part(kStageAttnV, &QsaLayer::v, &QsaLayer::v8, mask_qkv));
        FP4_TRY(part(kStageAttnO, &QsaLayer::o, &QsaLayer::o8, mask_o));
    }
    // dense_w4, more coverage (2026-12-09, branch pr-w4dec): the attention matrices still BF16 after the groups above
    // - v_proj (attn_v is not in the serving set), the index q/k projection (side file since pr-w4def) and o_proj of
    // the layers outside kAttnOLayers (11, 15, 19) - as NVFP4 too, in every attention layer. NIBBLER_W4_SKIP types
    // attn_v, attn_ik, attn_o (@11 etc.) leave those BF16.
    if (w4) {
        const kern::K8Matrix none{};
        for (int l = 0; l < kLayers; ++l) {
            if (kind[l] == model::LayerKind::gdn) continue;
            QsaLayer& a = qsa[qsa_index[l]];
            auto one = [&](kern::ProdMatrix& m, const kern::K8Matrix& m8, const char* nm, const char* tag) -> Result<bool> {
                if (w4_skip(tag, l) || m.fmt != kern::WFmt::bf16 || m8.w) return false;
                const double mk = static_cast<double>(m.M) * m.K;
                std::vector<W4Part> parts;
                if (nm) parts.push_back({lname(l, nm), m.M});
                const size_t k8b = kern::k8_bytes(m.M, m.K);
                FP4_TRY(convert_w4(m, &m, parts));
                fam_bytes[2] -= mk * (2 - 9.0 / 16);
                w4_k8 += mk * 2 - static_cast<double>(k8b);   // the bytes before: BF16, not K8
                w4_bf16 += mk * 2;
                return true;
            };
            FP4_TRY(one(a.v, a.v8, "self_attn.v_proj", "attn_v"));
            FP4_TRY(one(a.ik, none, "self_attn.indexer.index_qk_proj", "attn_ik"));
            auto o = one(a.o, a.o8, "self_attn.o_proj", "attn_o");
            if (!o) return std::unexpected(o.error());
            if (*o) {
                a.Lc.out16_h = true;   // prompt chunks: u as f16(bf16(u))
                // decode windows: the merge writes f16(bf16(u)) into Z16 itself (no round_z pass before o_proj)
                a.L.out16 = Z16, a.L.ld_out16 = qsa::kOut, a.L.out16_h = true;
            }
        }
    }
    if (stage2g & kStageShared) {   // shared expert gate+up (interleaved by relayout) and down as K8, with the BF16
                                    // K-plans of moe_plans() (src/kern/moe README "Shared expert as K8")
        const kern::MoePlans pl = kern::moe_plans();
        for (int l = 0; l < kLayers; ++l) {
            if (!(mask_shared >> l & 1)) continue;
            kern::MoeLayer& M = moe[l];
            const double mk = 1024.0 * kH + static_cast<double>(kH) * kern::kMoeInner;
            if (w4 && !w4_skip("shared", l)) {   // dense_w4: NVFP4 instead of K8, gate/up rows interleaved like the
                                                 // relayout (src/kern/moe README "Shared expert as NVFP4"); K-plans 8, 2
                FP4_TRY(convert_w4(bf16_matrix(M.sh_gu, 1024, kH), &M.sh_gu4,
                                   {{lname(l, "mlp.shared_expert.gate_proj"), 512}, {lname(l, "mlp.shared_expert.up_proj"), 512}},
                                   true));
                FP4_TRY(convert_w4(bf16_matrix(M.sh_down, kH, kern::kMoeInner), &M.sh_dn4,
                                   {{lname(l, "mlp.shared_expert.down_proj"), kH}}));
                if (M.sh_gu4.chains != 8 || M.sh_dn4.chains != 2)
                    return fail("dense_w4: shared expert K-plans {} {}", M.sh_gu4.chains, M.sh_dn4.chains);
                fam_bytes[3] -= mk * (2 - 9.0 / 16);
                continue;
            }
            w4_kept += 2 * w4;   // gate+up and down
            FP4_TRY(convert(bf16_matrix(M.sh_gu, 1024, kH), &M.sh_gu8));
            FP4_TRY(convert(bf16_matrix(M.sh_down, kH, kern::kMoeInner), &M.sh_dn8));
            M.sh_gu8.chains = pl.sh_gu, M.sh_dn8.chains = pl.sh_down;
            fam_bytes[3] -= mk - 4.0 * (1024 + kH);
        }
    }
    if (stage2g & kStageMoeY)   // y as f16 in every layer, decode and prompt paths alike (MoeLayer::yfmt)
        for (int l = 0; l < kLayers; ++l) moe[l].yfmt = kern::kMoeYf16;
    if (stage2g & kStageMoeA8)   // W4A8 routed experts in every layer, decode and prompt alike (MoeLayer::a8; 2 = the
        for (int l = 0; l < kLayers; ++l) moe[l].a8 = 2;   // prompt tile shape measured fastest: 4 warps x 32 rows)
    if (stage2g & kStageMoeA8)   // form H4 by default (h and down int8); NIBBLER_MOE_A8=full: E1, =gu: E2
        if (const char* e = std::getenv("NIBBLER_MOE_A8"); e && *e) {
            const std::string_view fv(e);
            if (fv != "full" && fv != "gu" && fv != "h4") return fail("NIBBLER_MOE_A8: {} (h4, gu, full)", fv);
            for (int l = 0; l < kLayers; ++l) moe[l].a8form = fv == "full" ? kern::kMoeA8E1 : fv == "gu" ? kern::kMoeA8E2 : kern::kMoeA8H4;
        }
    if (stage2g & kStageHc) {   // E4M3 + a power-of-two scale per 32 (src/kern/hc e4m3.cu), in place
        auto conv = [&](hc::Module& m) -> Result<void> {
            FP4_CUDA(hc::convert_e4m3(m, kv_pool, cs));
            hc_e4_bytes += static_cast<double>(hc::read_bytes(m));
            return {};
        };
        if (static_cast<double>(kv_pages) * page_b < static_cast<double>(hc::e4m3_scratch_bytes()))
            return fail("KV pool too small for the conversion");
        for (int l = 0; l < kLayers; ++l) {
            FP4_TRY(conv(hc_attn[l]));
            FP4_TRY(conv(hc_mlp[l]));
        }
        FP4_TRY(conv(hc_mixer));
        fam_bytes[0] = hc_e4_bytes;
    }
    if (stage2g & kStageHead) {   // two int16 planes in the BF16 head's bytes (src/kern/head head2.h), after the
                                  // drafter's screen was built from the BF16 head (load)
        kern::ProdMatrix screen{};
        if (head_approx > 0 && (stage2g & kStageHead) && head_screen) {   // the approximate head's NVFP4 copy, from BF16
            kern::DraftModel tmp{};
            tmp.w.lm_head = static_cast<const uint16_t*>(lm_head);
            FP4_CUDA(kern::draft_screen_build(tmp, head_screen, cs, 0));
            screen = tmp.screen;
        }
        FP4_CUDA(kern::head2_convert(const_cast<void*>(lm_head), head2_table, cs));
        head2m = kern::Head2{lm_head, head2_table};
        if (drafter) dmodel.head2 = head2m;   // the drafter's rescoring stays exact
        fam_bytes[5] = static_cast<double>(kVocab) * kH + kern::head2_table_bytes();   // pass 1: the high plane
        if (screen.M) {
            head2m.screen = screen, head2m.approx = head_approx, head2m.exact_full = true;
            fam_bytes[5] = static_cast<double>(kern::draft_screen_bytes(0)) + kern::head2_table_bytes();
            std::fprintf(stderr, "head approx: C = %d (NVFP4 screen %.1f MB, the C best ids rescored exactly)\n", head_approx,
                         kern::draft_screen_bytes(0) / 1e6);
        }
    }
    FP4_TRY(stream.sync());
    if (w4_fp) std::fclose(w4_fp), w4_fp = nullptr;
    w4_index.reset();
    if (w4_count || w4_kept)   // also without verbose (gate_run): the variant and its bytes belong in every log
        std::fprintf(stderr, "dense_w4: %d matrices as NVFP4 (%d from the side file), %.1f MB per pass (before %.1f MB: "
                     "K8, BF16 %.1f MB)%s\n", w4_count, w4_file_count, w4_bytes / 1e6, w4_k8 / 1e6, w4_bf16 / 1e6,
                     w4_skip_note().c_str());
    prompt_k8 = prompt_k8 && pk8_count > 0;
    score_k8 = score_k8 && prompt_k8;
    if (!prompt_k8) k8_min = 0;
    if (w4_count || w4_kept)
        std::fprintf(stderr, "prompt_k8: %s\n",
                     prompt_k8 ? std::format("{} matrices also K8 for prompt chunks ({:.1f} MB in place), score mode {}", pk8_count,
                                             pk8_bytes / 1e6, score_k8 ? "K8" : "NVFP4").c_str()
                               : "off");
    if (prompt_k8)
        std::fprintf(stderr, "prompt_k8: reads of fewer than %d tokens run NVFP4 chunks (NIBBLER_PROMPT_K8_MIN)\n", k8_min);
    convert_s = seconds_since(t);
    return {};
}

// ------------------------------------------------------------------------------------------------ the round

// Enqueues one round for `rows` = the bucket's row capacity (design A10 steps 1-8; the live rows come from the mapped
// control block). full: final mixer, head, accept and the GDN commit; without it the prompt form (every row kept, GDN
// in place, no head). debug: the 1-row ref_match pass with taps and forced routing (no accept, no drafter).
// families: profile. With the drafter: the taps of layers 20, 24, .., 36 and the ring commit of the window's rows
// (kept rows only, by ring_end from the accept); draft_slots: then the DFlash 2 block for the window's first slots (1, 4, 8).
Result<void> Core::Impl::record(int rows, bool full, bool debug, unsigned fam, int draft_slots) {
    cudaStream_t s = stream.get();
    const int* nlive = &ctl_gpu->nrows;
    const bool with_drafter = drafter && !debug && (fam & kDraft);
    auto count = [&](int f, int n) { fam_kernels[f] += n; };
    std::fill(std::begin(fam_kernels), std::end(fam_kernels), 0);
    static_assert(sizeof(Control) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(ctl_dev), reinterpret_cast<int32_t*>(ctl_gpu),
                        static_cast<int>(sizeof(Control) / 4), s));
    // the draft tree: a leaf needs 3 rows (anchor, row 1, the leaf); its PLE ring gets the slot's tap rows
    const bool tree = full && !debug && rows >= 4 && leaf_cap > 0 && (fam & kPle);
    if (tree)
        FP4_CUDA(leaf_ring(ctl_gpu->leaf, &ctl_gpu->nl, leaf_cap, ring, kRingRows, kW, false, &ctl_gpu->qslot[0].take,
                           sizeof(qsa::Slot) / 4, s));
    // Windows of kX16Rows rows and more feed the BF16 and K8 products 16-bit rows: the attention reads write X16
    // beside X, the GDN output r and the attention output u are rounded into Z16 (one small kernel each).
    const bool x16 = rows >= kX16Rows && !debug;
    using kern::XFmt;
    // a product of the attention read's rows (X / X16) or of Z (r or u, rounded into Z16 first by round_z)
    // (ldy 0: the matrix's own M)
    // dense_a8: the K8 products quantize their input rows once into Q8 / QS (the attention read's rows once for
    // q, k, v; hc_read and every Z input start a new quantization), then the int8 loop (prod8a8).
    bool q8x = false;   // Q8 holds the current attention read's rows
    auto prodx = [&](const kern::ProdMatrix& m, const kern::K8Matrix* m8, bool from_z, const float* xf, float* y,
                     int ldy = 0) -> Result<void> {
        if (m.fmt == kern::WFmt::nvfp4) {
            // dense_w4 (K3, f16 rows): the attention read's f32 rows, rounded to f16 in the product (RN: the values
            // hc's mixed_f16 writes in prompt chunks); r / u as f16(bf16(z)) in Z16 (round_z), what prompt chunks make
            // of gdn::chunk's / qsa::prompt's bf16 rows (prod_round_rows_bh)
            return gpu::check(from_z ? kern::prod(m, XFmt::x16, Z16, m.K, y, ldy ? ldy : m.M, rows, nlive, s)
                                     : x16 && X16h ? kern::prod(m, XFmt::x16, X16h, m.K, y, ldy ? ldy : m.M, rows, nlive, s)
                                                   : kern::prod(m, XFmt::f32, xf, m.K, y, ldy ? ldy : m.M, rows, nlive, s),
                              "prod (w4)");
        }
        const void* xp = x16 ? static_cast<const void*>(from_z ? Z16 : X16) : static_cast<const void*>(xf);
        const XFmt xfmt = x16 ? XFmt::x16 : XFmt::f32;
        if (m8 && m8->w && a8 && (a8_out || !from_z)) {
            if (from_z || !q8x) {
                // r / u straight from their f32 rows (round_z skips them): the quantization rounds them to bf16 itself,
                // RN, the values prod_round_rows would have written (k8.h)
                const bool zf = from_z && x16;
                FP4_TRY(gpu::check((a8g ? kern::prod8g_quantize : kern::prod8a8_quantize)(zf ? XFmt::f32 : xfmt,
                                                                                          zf ? static_cast<const void*>(xf) : xp,
                                                                                          m8->K, m8->K, Q8, m8->K, QS,
                                                                                          rows, nlive, s, true),
                                   "prod8a8_quantize"));
                q8x = !from_z;
            }
            return gpu::check((a8g ? kern::prod8g : kern::prod8a8)(*m8, Q8, m8->K, QS, y, ldy ? ldy : m8->M, rows, nlive,
                                                                   s, true, 0, kern::Prod8Launch{}),
                              "prod8a8");
        }
        if (m8 && m8->w) return gpu::check(kern::prod8(*m8, xfmt, xp, m8->K, y, ldy ? ldy : m8->M, rows, nlive, s), "prod8");
        return gpu::check(kern::prod(m, xfmt, xp, m.K, y, ldy ? ldy : m.M, rows, nlive, s), "prod");
    };
    // (not for an 8-bit product with int8 rows: prodx quantizes the f32 rows directly)
    // MiniCPM products (mc_prod): the same canonical product on f32 rows, never the 16-bit rows (X16/Z16 are the
    // Qwen4 chunk path's; MiniCPM keeps f32 everywhere, as the M1 proof ran).
    auto mc_prod = [&](const kern::ProdMatrix& m, const float* xf, float* y, int ldy = 0) -> Result<void> {
        if (mc_w4 && m.fmt == kern::WFmt::nvfp4) {   // W4 (docs/minicpm/04): f16(bf16(x)) rows and the 1-row
                                                     // kernel, as the chunk path below (its 32-row slices of
                                                     // this kernel; the tile kernel sums in a different order,
                                                     // which the chunk-vs-window bound measures)
            FP4_TRY(gpu::check(kern::prod_round_rows_bh(kern::XFmt::f32, xf, m.K, mc_w16, m.K, m.K, rows, nlive,
                                                        s),
                               "prod_round_rows_bh (mc)"));
            return gpu::check(kern::prod(m, kern::XFmt::x16, mc_w16, m.K, y, ldy ? ldy : m.M, rows, nlive, s),
                              "prod (mc w4)");
        }
        return gpu::check(kern::prod(m, kern::XFmt::f32, xf, m.K, y, ldy ? ldy : m.M, rows, nlive, s), "prod (mc)");
    };
    // MiniCPM K8 products (docs/minicpm/04): a dense matrix's K8 form when it was converted, else mc_prod.
    // prod8 on f32 rows gives the bits of the BF16 product of the expanded weights (k8.h), as in chunks.
    auto mc_prodk = [&](const kern::ProdMatrix& m, const kern::K8Matrix& m8, const float* xf, float* y,
                        int ldy = 0) -> Result<void> {
        if (m8.w)
            return gpu::check(kern::prod8(m8, kern::XFmt::f32, xf, m.K, y, ldy ? ldy : m.M, rows, nlive, s),
                              "prod8 (mc)");
        return mc_prod(m, xf, y, ldy);   // BF16 or W4 (its f16(bf16(x)) tile form), as the chunk path
    };
    auto round_z = [&](const float* z, int K, const kern::K8Matrix& next, const kern::ProdMatrix& m) -> Result<void> {
        if (m.fmt == kern::WFmt::nvfp4)   // dense_w4: f16(bf16(z)) at every row count (prodx)
            return gpu::check(kern::prod_round_rows_bh(XFmt::f32, z, K, Z16, K, K, rows, nlive, s), "prod_round_rows_bh");
        if (!x16 || (next.w && a8 && a8_out)) return {};
        return gpu::check(kern::prod_round_rows(kern::WFmt::bf16, z, K, Z16, K, K, rows, nlive, s), "prod_round_rows");
    };
    auto hc_read = [&](const hc::Module& m, hc::Source src, bool attn = false) -> Result<void> {
        if (!(fam & kHc)) return {};
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = R, rd.y = Y, rd.w_in = Wv, rd.emb = embed;
        rd.ids = ctl_gpu->ids, rd.ids_stride = 1;
        rd.mixed = X, rd.w_out = Wv, rd.nrows = nlive, rd.work = hc_work;
        if (attn && x16) rd.mixed_bf16 = X16;
        if (attn && x16 && X16h) rd.mixed_f16 = X16h;
        count(0, 1);
        q8x = false;
        return gpu::check(hc::read_window(rd, rows, s), "hc::read_window");
    };
    auto tap = [&](TapPiece a, TapPiece b = {}, TapPiece c = {}) -> Result<void> {
        return gpu::check(engine::tap(a, b, c, s), "tap");
    };
    int tap_k = 0;
    for (int l = 0; l < kLayers; ++l) {
        if (minicpm) {
            // Plain residual stream: embed once, then RMSNorm of the stream before every block.
            if (l == 0) FP4_CUDA(engine::mc_embed(embed, ctl_gpu->ids, mc_h, kH, rows, s));
            FP4_CUDA(engine::mc_rmsnorm(mc_h, mc_inln[l], X, rows, kH, s));
        } else
            FP4_TRY(hc_read(hc_attn[l], l == 0 ? hc::Source::kEmbed : l == 1 ? hc::Source::kStreams : hc::Source::kFold, true));
        if (debug) {
            FP4_TRY(tap({Wv, taps.w_attn + 4 * l, 4}, l == 0 ? TapPiece{R, taps.stream0, kW} : TapPiece{}));
        }
        if (with_drafter && tap_k < 5 && l == kern::kDraftTapLayers[tap_k]) {   // DFlash 2 tap k: `mixed` of this read
            if (dmodel.nvfp4) FP4_CUDA(tap_rows(X, reinterpret_cast<uint16_t*>(dtaps) + tap_k * kH, kTapLd, nlive, rows, nullptr, rows, s));
            else FP4_CUDA(tap_rows(X, dtaps + tap_k * kH, kTapLd, nlive, rows, nullptr, rows, s));
            count(6, 1);
            ++tap_k;
        }
        if (kind[l] == model::LayerKind::gdn) {
            if (fam & kGdn) {
                const GdnLayer& g = gdn[gdn_index[l]];
                if (minicpm) {
                    FP4_TRY(mc_prodk(g.a, g.a8, X, proj + kOffA, kGdnProj));
                    FP4_TRY(mc_prodk(g.b, g.b8, X, proj + kOffB, kGdnProj));
                    FP4_TRY(mc_prodk(g.qkv, g.qkv8, X, proj + kOffM, kGdnProj));
                    FP4_TRY(mc_prodk(g.z, g.z8, X, proj + kOffZ, kGdnProj));
                    count(1, 4);
                } else if (g.k8 || g.fused) {
                    FP4_TRY(prodx(g.in, &g.in8, false, X, proj, kGdnProj));
                    count(1, 1);
                } else {
                    FP4_TRY(prodx(g.a, nullptr, false, X, proj + kOffA, kGdnProj));
                    FP4_TRY(prodx(g.b, nullptr, false, X, proj + kOffB, kGdnProj));
                    FP4_TRY(prodx(g.qkv, nullptr, false, X, proj + kOffM, kGdnProj));
                    FP4_TRY(prodx(g.z, nullptr, false, X, proj + kOffZ, kGdnProj));
                    count(1, 4);
                }
                FP4_CUDA(gdn::prep(g.L, rows, s));
                FP4_CUDA(gdn::window(g.L, s));
                if (!minicpm) FP4_TRY(round_z(r, gdn::kValue, g.out8, g.out));
                if (minicpm) FP4_TRY(mc_prodk(g.out, g.out8, r, Y));
                else FP4_TRY(prodx(g.out, &g.out8, true, r, Y, kH));
                count(1, x16 && !(g.out8.w && a8 && a8_out) ? 4 : 3);
                if (minicpm) FP4_CUDA(engine::mc_resadd(mc_h, Y, (size_t)rows * kH, s));
            }
        } else if ((fam & kQsa) && !minicpm) {
            const QsaLayer& a = qsa[qsa_index[l]];
            // a part converted to K8 (stage 2) runs prod8, the others their BF16 product
            FP4_TRY(prodx(a.q, &a.q8, false, X, q));
            FP4_TRY(prodx(a.k, &a.k8m, false, X, k));
            FP4_TRY(prodx(a.v, &a.v8, false, X, v));
            FP4_TRY(prodx(a.ik, nullptr, false, X, ik));
            FP4_CUDA(qsa::forward(a.L, rows, s));
            if (!a.L.out16) FP4_TRY(round_z(u, qsa::kOut, a.o8, a.o));   // out16: the merge wrote Z16
            FP4_TRY(prodx(a.o, &a.o8, true, u, Y));
            count(2, x16 && !(a.o8.w && a8 && a8_out) ? 11 : 10);
        } else if (minicpm && (fam & kQsa)) {
            // MiniCPM full attention: projections as Qwen4's, then dense causal attention over all
            // cells (no indexer, no budget), gate multiply, o_proj. Same math as tests/minicpm.
            const QsaLayer& a = qsa[qsa_index[l]];
            FP4_TRY(mc_prodk(a.q, a.q8, X, q, qsa::kQg));
            FP4_TRY(mc_prodk(a.k, a.k8m, X, k, qsa::kKv));
            FP4_TRY(mc_prodk(a.v, a.v8, X, v, qsa::kKv));
            count(2, 3);
            const dense::Layer D = mc_attn[l].w;
            FP4_CUDA(dense::expand(D, rows, s));
            FP4_CUDA(dense::prep(D, rows, s));
            FP4_CUDA(dense::attend(D, rows, s));
            count(2, D.part ? 4 : 3);   // flash decoding: attend is two kernels (splits + merge)
            FP4_CUDA(engine::mc_gate_mul(mc_r, mc_gate, mc_r, (size_t)rows * qsa::kOut, s));
            FP4_TRY(mc_prodk(a.o, a.o8, mc_r, Y));
            count(2, 1);
            FP4_CUDA(engine::mc_resadd(mc_h, Y, (size_t)rows * kH, s));
        }
        if (minicpm) FP4_CUDA(engine::mc_rmsnorm(mc_h, mc_postln[l], X, rows, kH, s));
        else FP4_TRY(hc_read(hc_mlp[l], hc::Source::kFold));
        if (debug) FP4_TRY(tap({Wv, taps.w_mlp + 4 * l, 4}));
        if (fam & kMoe) {
            kern::MoeLayer M = moe[l];
            if (debug) M.force = force_dev + 8 * l;
            FP4_CUDA(kern::moe(M, X, kH, Y, kH, rows, nlive, moe_s, s));
            count(3, moe_s.a8x ? 8 : M.no_shared ? 6 : 4);   // (no_shared: router, top-k, xh write, routed
                                                             // gate+up, down, combine) else start, routed, shared down
            if (minicpm) {
                // The shared expert is NVFP4 with its own global scales (no fused form): three products and
                // the scalar sigmoid gate, added on top (moe's own shared path added exactly 0 from zeros).
                FP4_TRY(mc_prod(mc_sh_gu[l], X, mc_g, kern::kMoeInner));
                FP4_TRY(mc_prod(mc_sh_up[l], X, mc_u, kern::kMoeInner));
                FP4_CUDA(engine::mc_silu_mul(mc_g, mc_u, mc_hs, (size_t)rows * kern::kMoeInner, s));
                FP4_TRY(mc_prod(mc_sh_dn[l], mc_hs, mc_sd, kH));
                FP4_TRY(mc_prod(bf16_matrix(M.gate_vec, 1, kH), X, mc_zv, 1));
                FP4_CUDA(engine::mc_scale_add(Y, mc_sd, mc_zv, rows, kH, s));
                count(3, 8);
                FP4_CUDA(engine::mc_resadd(mc_h, Y, (size_t)rows * kH, s));
                // MiniCPM debug (opt.debug): row 0's residual after every layer, for the M1-style RMS dump.
                if (mc_tap) FP4_TRY(tap({mc_h, mc_tap + (size_t)l * kH, kH}));
                // DSpark tap (docs/minicpm/05): the residual after layers 3, 11, 19, 27, 35, per row.
                if (dspark) {
                    static constexpr int kDsTap[5] = {3, 11, 19, 27, 35};
                    for (int t = 0; t < 5; ++t)
                        if (l == kDsTap[t])
                            FP4_CUDA(tap_rows(mc_h, dtaps + t * kH, kTapLd, nlive, rows, nullptr, rows, s));
                }
            }
            if (xstat_dev && full && !debug)
                FP4_TRY(tap({reinterpret_cast<const float*>(moe_s.idx), reinterpret_cast<float*>(xstat_dev) + l * kRows * 8,
                             rows * 8}));
        }
        if (debug) {
            FP4_TRY(tap({R, taps.R + static_cast<size_t>(l) * kW, kW}, {Y, taps.Y + static_cast<size_t>(l) * kH, kH},
                        {moe_s.w, taps.wts + 8 * l, 8}));
            FP4_TRY(tap({reinterpret_cast<const float*>(moe_s.idx), taps.idx + 8 * l, 8}));
        }
        if (l == 0 && (fam & kPle) && !minicpm) {
            ple::Gather g = ple_gather;
            g.rows = ctl_gpu->prow, g.nrows = nlive, g.e = ple_e;
            FP4_CUDA(ple::gather_rows(g, rows, s));
            FP4_CUDA(kern::prod(ple_key, kern::XFmt::x16, ple_e, kH, ple_K, kW, rows, nlive, s));
            FP4_CUDA(kern::prod(ple_value, kern::XFmt::x16, ple_e, kH, ple_V, kH, rows, nlive, s));
            ple::Mix m = ple_mix;
            m.rows = ctl_gpu->prow, m.nrows = nlive;
            FP4_CUDA(ple::mix_rows(m, rows, s));
            count(4, 4);
        }
    }
    if (full) {
        if (minicpm) FP4_CUDA(engine::mc_rmsnorm(mc_h, mc_finln, X, rows, kH, s));   // final norm, not the mixer
        else FP4_TRY(hc_read(hc_mixer, hc::Source::kFold));
        if (debug) FP4_TRY(tap({X, taps.h, kH}));
        if (fam & kHead) {
            kern::HeadOut ho;
            ho.logits = logits, ho.ldl = kVocab;
            ho.argmax = head_dev->argmax, ho.max_logit = head_dev->max_logit, ho.lse = head_dev->lse;
            ho.top_id = head_dev->top_id, ho.top_logit = head_dev->top_logit, ho.top_logprob = head_dev->top_logprob;
            if (minicpm) {
                // The head at the MiniCPM width, padded with -inf to the kVocab rows head_select reads.
                FP4_TRY(mc_prodk(mc_head, mc_head8, X, logits, kVocab));
                FP4_CUDA(engine::mc_head_pad(logits, rows, vocab_, kVocab, s));
                FP4_CUDA(kern::head_select(rows, nlive, kTopK, ho, head_scratch, s));
                count(5, 4);
            } else if (stage2g & kStageHead) {
                if (debug)
                    FP4_CUDA(kern::head2_full(head2m, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ho, head_scratch, s, true,
                                              ctl_gpu->hfull));
                else
                    FP4_CUDA(kern::head2(head2m, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ctl_gpu->hk, ctl_gpu->hfull, ho,
                                         nullptr, head_scratch, s));
                count(5, head2m.approx ? 10 : 9);
            } else {
                FP4_CUDA(kern::head(lm_head, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ho, head_scratch, s));
                count(5, 3);
            }
            if (!debug) {
                AcceptArgs a;
                a.slots = ctl_gpu->acc, a.max_slots = ws, a.ids = ctl_gpu->ids;
                a.argmax = head_dev->argmax, a.top_id = head_dev->top_id, a.top_logit = head_dev->top_logit;
                a.history = history_dev, a.ld_history = opt.max_context;
                a.gdn_keep = &ctl_gpu->gslot[0].keep, a.gdn_stride = sizeof(gdn::Slot) / 4;
                a.qsa_keep = &ctl_gpu->qslot[0].keep, a.qsa_stride = sizeof(qsa::Slot) / 4;
                a.out = acc_dev;
                if (drafter) a.ring_end = ring_end, a.draft_slot = dslot, a.qtab = qtab;
                a.gdn_take = &ctl_gpu->gslot[0].take, a.qsa_take = &ctl_gpu->qslot[0].take;
                a.drow = reinterpret_cast<int32_t*>(ctl_gpu->drow);
                FP4_CUDA(accept(a, s));
                count(5, 1);
                if (tree)   // a kept leaf's PLE ring row into its slot's ring
                    FP4_CUDA(leaf_ring(ctl_gpu->leaf, &ctl_gpu->nl, leaf_cap, ring, kRingRows, kW, true,
                                       &ctl_gpu->qslot[0].take, sizeof(qsa::Slot) / 4, s));
            }
        }
        // No GDN commit here: the kept rows are replayed by the slot's next window (lazy commit, README) or a flush.
    }
    if ((fam & kQsa) && !minicpm) {
        // TAIL commit; it reads keep (written by the accept) after griddepcontrol.wait (src/kern/qsa README).
        // MiniCPM writes its KV cells in dense::prep: nothing to commit.
        qsa::Commit cm{ctl_gpu->qslot, ws, tail, rwin, qsa::scratch_rwin(kRows), leaf_kv, qsa::kLeafKvBytes, kv_pool,
                       pages_dev, ld_pages, kv8};
        FP4_CUDA(qsa::commit(cm, s));
        count(2, 1);
    }
    if (with_drafter && dspark) {
        // DSpark ring commit of the window's rows, then its block for the first drafted slot (docs/minicpm/05).
        FP4_CUDA(kern::dspark_commit(dsmodel, rings, dtaps, kTapLd, ctl_gpu->drow, rows, &ctl_gpu->dc_n,
                                     full ? ring_end : nullptr, ds_scratch, s));
        count(6, 20);
        if (full && draft_slots > 0) {
            kern::DsOut o{dout_ids_dev, dout_q_dev, ds_count_dev};
            FP4_CUDA(kern::dspark_round(dsmodel, rings, reinterpret_cast<const kern::DraftSlot*>(dslot), 1,
                                        &ctl_gpu->ds_n, o, ds_scratch, s));
            count(6, 92);
        }
    } else if (with_drafter) {
        // DFlash 2 ring commit of the window's rows (A11): in a round only rows below ring_end (the kept ones) land;
        // the prompt form keeps every row.
        if (dmodel.nvfp4)   // f16 taps: the fc product reads them once per CTA (src/kern/draft "Many-row products")
            FP4_CUDA(kern::draft_commit(dmodel, rings, reinterpret_cast<const uint16_t*>(dtaps), kTapLd, ctl_gpu->drow, rows,
                                        &ctl_gpu->dc_n, full ? ring_end : nullptr, draft_scratch, s));
        else
            FP4_CUDA(kern::draft_commit(dmodel, rings, dtaps, kTapLd, ctl_gpu->drow, rows, &ctl_gpu->dc_n,
                                        full ? ring_end : nullptr, draft_scratch, s));
        count(6, 13);
        // The block for the first draft_slots slots' new anchors -> drafts and shares (mapped): one draft_round call
        // for all of them (src/kern/draft: above 4 slots its products run as tiles, each weight read once), the live
        // count from ds_n.
        if (full && draft_slots > 0) {
            kern::DraftOut o{dout_ids_dev, dout_q_dev, dout_alt_dev, dout_altq_dev, ctl_gpu->dsamp, qtab};
            FP4_CUDA(kern::draft_round(dmodel, rings, reinterpret_cast<const kern::DraftSlot*>(dslot), draft_slots,
                                       &ctl_gpu->ds_n, o, draft_scratch, s));
            count(6, 92);
        }
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// One prompt chunk of `rows` = the bucket's capacity (design A16): layer by layer over the whole chunk with the chunk
// kernels (hc::read_chunk, prod_rows tiles, gdn::chunk, qsa::prompt, moe_prompt, PLE gather_rows / mix_rows), every
// row kept, no head; then the TAIL commit. With the drafter, the taps of the rows that belong to the prompt's last
// kDraftReach positions go to taps_ring (ChunkControl::tap_off); record_ring() commits them.
// Layers l0 .. l1 - 1 only: one part of a chunk read in sub-graphs (D8); the streams and the other chunk buffers carry
// the rows from one part to the next, and the TAIL commit runs with the last part.
Result<void> Core::Impl::record_chunk(int rows, int l0, int l1, bool score, bool nv4) {
    cudaStream_t s = stream.get();
    const int* nlive = &cctl_gpu->nrows;
    static_assert(sizeof(ChunkControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(cctl_dev), reinterpret_cast<int32_t*>(cctl_gpu),
                        static_cast<int>(sizeof(ChunkControl) / 4), s));
    using kern::XFmt;
    // The read writes `mixed` already rounded for the products that read it (hc::Read::mixed_bf16 / mixed_f16, the
    // same values as prod_round_rows): bf16 rows into cx16 (GDN / QSA input products, the score head) or bf16 + f16
    // rows into the MoE scratch; the f32 rows (cX) only where a tap reads them.
    bool cq8x = false;   // cq8 holds the current hc read's rows
    const uint16_t* cxh = nullptr;   // dense_w4: f16 rows of the current product input (NVFP4 matrices read these)
    auto hc_read = [&](const hc::Module& m, hc::Source src, bool f32, uint16_t* xb, uint16_t* xh) -> Result<void> {
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = cR, rd.y = cY, rd.w_in = cWv, rd.emb = embed;
        rd.emb_x = emb_x;   // image rows: ids >= kVocab (job_fill_chunk)
        rd.ids = cctl_gpu->ids, rd.ids_stride = 1;
        rd.mixed = f32 ? cX : nullptr, rd.w_out = cWv, rd.nrows = nlive, rd.work = hc_cwork;
        rd.mixed_bf16 = xb, rd.mixed_f16 = xh;
        cq8x = false;
        cxh = xh;
        return gpu::check(hc::read_chunk(rd, rows, s), "hc::read_chunk");
    };
    auto prod16 = [&](const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
        if (m.fmt == kern::WFmt::nvfp4)
            return gpu::check(kern::prod_rows(m, XFmt::x16, cxh, m.K, y, ldy, rows, nlive, s), "prod_rows (w4)");
        return gpu::check(kern::prod_rows(m, XFmt::x16, cx16, m.K, y, ldy, rows, nlive, s), "prod_rows");
    };
    // dense_w4's out_proj / o_proj: gdn::chunk / qsa::prompt wrote their input rows into cx16 as f16(bf16(r / u))
    // (Layer::out16_h), the rows decode makes from the f32 r / u (prod_round_rows_bh); then the K3 tiles
    auto prod4o = [&](const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
        cxh = cx16;
        return prod16(m, y, ldy);
    };
    // K8 reads the same bf16 rows (K0's rounding, k8.h); above k8_loop_rows rows its int8 tiles (no scratch)
    // dense_a8: cx16 quantized once into cq8 / cqs (per hc read, and per GDN r / QSA u), then the int8 tiles
    auto quant8 = [&](int K) -> Result<void> {
        return gpu::check((a8g ? kern::prod8g_quantize : kern::prod8a8_quantize)(XFmt::x16, cx16, K, K, cq8, K, cqs, rows,
                                                                                  nlive, s, true),
                          "prod8a8_quantize");
    };
    auto prod8x = [&](const kern::K8Matrix& m, float* y, int ldy) -> Result<void> {
        if (a8) {
            if (!cq8x) FP4_TRY(quant8(m.K));
            cq8x = true;
            return gpu::check((a8g ? kern::prod8g_rows : kern::prod8a8_rows)(m, cq8, m.K, cqs, y, ldy, rows, nlive, s, true,
                                                                             kern::Prod8RowsLaunch{opt.k8_loop_rows}, nullptr),
                              "prod8a8_rows");
        }
        return gpu::check(kern::prod8_rows(m, cx16, m.K, y, ldy, rows, nlive, s, true, nullptr,
                                           kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                          "prod8_rows");
    };
    // the out_proj / o_proj input (r / u in cx16): a new quantization
    auto prod8o = [&](const kern::K8Matrix& m, float* y, int ldy) -> Result<void> {
        FP4_TRY(quant8(m.K));
        cq8x = false;
        return gpu::check((a8g ? kern::prod8g_rows : kern::prod8a8_rows)(m, cq8, m.K, cqs, y, ldy, rows, nlive, s, true,
                                                                         kern::Prod8RowsLaunch{opt.k8_loop_rows}, nullptr),
                          "prod8a8_rows (out)");
    };
    // NIBBLER_W4_HESS (hess_init): H += X^T X of the bf16 rows in cx16 (the layer's input, which = 0, or the input of
    // its out_proj / o_proj, which = 1) or in the MoE scratch (the shared expert's xb, which = 2, and hs, which = 3)
    auto hacc = [&](int l, int which, int K, const uint16_t* x = nullptr) -> Result<void> {
        if (hess.empty()) return {};
        const int i = hess_at[l][which];
        if (i < 0) return {};
        return gpu::check(hess_accum(x ? x : cx16, K, K, nlive, rows, hess[i].H, hess_n + i, s), "hess_accum");
    };
    int tap_k = 0;
    while (tap_k < 5 && kern::kDraftTapLayers[tap_k] < l0) ++tap_k;
    // prompt_k8: a matrix with both forms runs its K8 form here (score mode: NVFP4, the windows' form, unless
    // NIBBLER_SCORE_FORM=prompt; nv4: the NVFP4 chunks of short reads, prompt_k8_min); nvfp4(m, m8): this chunk runs m
    // as NVFP4
    const bool pk8 = prompt_k8 && !nv4 && (!score || score_k8);
    auto nvfp4 = [&](const kern::ProdMatrix& m, const kern::K8Matrix& m8) {
        return m.fmt == kern::WFmt::nvfp4 && !(pk8 && m8.w);
    };
    const kern::K8Matrix no8{};
    // MiniCPM products (chunks): prod_rows on the f32 rows, as the M1 proof ran and as Qwen4's chunk path
    // runs (prod16 above). Past 32 rows it takes the 16-bit tile path (each weight read once for the whole
    // chunk, not once per 32-row block), rounding the f32 rows into mc_x16 first; A1: every row keeps
    // exactly the bits of prod() for that row alone, so chunk and window rows stay identical.
    auto mc_rows = [&](const kern::ProdMatrix& m, const kern::K8Matrix* m8, const float* xf, float* y,
                       int ldy = 0) -> Result<void> {
        const int Y = ldy ? ldy : m.M;
        if (m8 && m8->w) {   // K8 (docs/minicpm/04): bf16 rows in mc_x16, then the int8 product (k8.h: the
                             // same bits as prod8 on the window path)
            FP4_TRY(gpu::check(kern::prod_round_rows(kern::WFmt::bf16, xf, m.K, mc_x16, m.K, m.K, rows, nlive, s),
                               "prod_round_rows (mc)"));
            return gpu::check(kern::prod8_rows(*m8, mc_x16, m.K, y, Y, rows, nlive, s, true, nullptr),
                              "prod8_rows (mc)");
        }
        if (mc_w4 && m.fmt == kern::WFmt::nvfp4) {   // W4: f16(bf16(x)) rows in 32-row slices of the window
                                                     // path's 1-row kernel (A1: a row's bits do not depend on
                                                     // the slice it sits in; the tile kernel sums differently
                                                     // and the chunk-vs-window bound measures it). The slices
                                                     // re-read the weights per slice: prompt chunks get
                                                     // slower, decode keeps the fast kernel.
            FP4_TRY(gpu::check(kern::prod_round_rows_bh(kern::XFmt::f32, xf, m.K, mc_x16, m.K, m.K, rows, nlive,
                                                        s),
                               "prod_round_rows_bh (mc)"));
            for (int r0 = 0; r0 < rows; r0 += 32) {
                const int rn = std::min(32, rows - r0);
                FP4_TRY(gpu::check(kern::prod(m, kern::XFmt::x16, mc_x16 + static_cast<size_t>(r0) * m.K, m.K,
                                              y + static_cast<size_t>(r0) * Y, Y, rn, nullptr, s),
                                   "prod (mc w4 slice)"));
            }
            return {};
        }
        return gpu::check(kern::prod_rows(m, kern::XFmt::f32, xf, m.K, y, Y, rows, nlive, s, true, mc_x16),
                          "prod_rows (mc)");
    };
    // MiniCPM calibration (NIBBLER_W4_HESS): H += X^T X of a dense matrix's f32 input rows (rounded to bf16
    // in mc_x16, as hess_accum reads), which = 0 the layer input, 1 the out/o_proj input, -1 the lm_head
    // input. Nothing is enqueued when no Hessian is open.
    auto mc_hacc = [&](int l, int which, const float* xf, int K) -> Result<void> {
        if (hess.empty()) return {};
        const int i = which < 0 ? mc_hess_head : hess_at[l][which];
        if (i < 0) return {};
        FP4_TRY(gpu::check(kern::prod_round_rows(kern::WFmt::bf16, xf, K, mc_x16, K, K, rows, nlive, s),
                           "prod_round_rows (mc hess)"));
        return gpu::check(hess_accum(mc_x16, K, K, nlive, rows, hess[i].H, hess_n + i, s), "hess_accum (mc)");
    };
    if (score && minicpm) return fail("score mode is not served for this model");
    for (int l = l0; l < l1; ++l) {
        if (minicpm) {
            // Plain residual dataflow over the whole chunk (docs/minicpm/02): embed once, then per layer
            // input_layernorm, the block, post_attention_layernorm, the MoE, all with residual adds.
            if (l == l0) FP4_CUDA(engine::mc_embed(embed, cctl_gpu->ids, mc_h, kH, rows, s));
            FP4_CUDA(engine::mc_rmsnorm(mc_h, mc_inln[l], mc_x, rows, kH, s));
            FP4_TRY(mc_hacc(l, 0, mc_x, kH));
            if (kind[l] == model::LayerKind::gdn) {
                const GdnLayer& g = gdn[gdn_index[l]];
                FP4_TRY(mc_rows(g.a, &g.a8, mc_x, cproj + kOffA, kGdnProj));
                FP4_TRY(mc_rows(g.b, &g.b8, mc_x, cproj + kOffB, kGdnProj));
                FP4_TRY(mc_rows(g.qkv, &g.qkv8, mc_x, cproj + kOffM, kGdnProj));
                FP4_TRY(mc_rows(g.z, &g.z8, mc_x, cproj + kOffZ, kGdnProj));
                FP4_CUDA(gdn::chunk(g.Lc, s));   // r as f32 rows into mc_r (out16 null, silu gate)
                FP4_TRY(mc_hacc(l, 1, mc_r, gdn::kValue));
                FP4_TRY(mc_rows(g.out, &g.out8, mc_r, mc_y, kH));
            } else {
                const QsaLayer& a = qsa[qsa_index[l]];
                FP4_TRY(mc_rows(a.q, &a.q8, mc_x, cproj + kCq, kGdnProj));
                FP4_TRY(mc_rows(a.k, &a.k8m, mc_x, cproj + kCk, kGdnProj));
                FP4_TRY(mc_rows(a.v, &a.v8, mc_x, cproj + kCv, kGdnProj));
                const dense::Layer D = mc_attn[l].c;
                FP4_CUDA(dense::expand(D, rows, s));
                FP4_CUDA(dense::prep(D, rows, s));
                FP4_CUDA(dense::attend(D, rows, s));
                FP4_CUDA(engine::mc_gate_mul(mc_r, mc_gate, mc_r, (size_t)rows * qsa::kOut, s));
                FP4_TRY(mc_hacc(l, 1, mc_r, qsa::kOut));
                FP4_TRY(mc_rows(a.o, &a.o8, mc_r, mc_y, kH));
            }
            FP4_CUDA(engine::mc_resadd(mc_h, mc_y, (size_t)rows * kH, s));
            FP4_CUDA(engine::mc_rmsnorm(mc_h, mc_postln[l], mc_x, rows, kH, s));
            FP4_CUDA(kern::moe_prompt(moe[l], mc_x, kH, mc_y, kH, rows, nlive, moe_ps, s));
            FP4_TRY(mc_rows(mc_sh_gu[l], nullptr, mc_x, mc_g, kern::kMoeInner));
            FP4_TRY(mc_rows(mc_sh_up[l], nullptr, mc_x, mc_u, kern::kMoeInner));
            FP4_CUDA(engine::mc_silu_mul(mc_g, mc_u, mc_hs, (size_t)rows * kern::kMoeInner, s));
            FP4_TRY(mc_rows(mc_sh_dn[l], nullptr, mc_hs, mc_sd, kH));
            FP4_TRY(mc_rows(bf16_matrix(moe[l].gate_vec, 1, kH), nullptr, mc_x, mc_zv, 1));
            FP4_CUDA(engine::mc_scale_add(mc_y, mc_sd, mc_zv, rows, kH, s));
            FP4_CUDA(engine::mc_resadd(mc_h, mc_y, (size_t)rows * kH, s));
            // DSpark tap (docs/minicpm/05): the residual after layers 3, 11, 19, 27, 35 into the ring taps.
            if (dspark) {
                static constexpr int kDsTap[5] = {3, 11, 19, 27, 35};
                for (int t = 0; t < 5; ++t)
                    if (l == kDsTap[t])
                        FP4_CUDA(tap_rows(mc_h, taps_ring + t * kH, kTapLd, nlive, rows, &cctl_gpu->tap_off,
                                          kRingTapRows, s));
            }
            continue;
        }
        const bool tap = drafter && tap_k < 5 && l == kern::kDraftTapLayers[tap_k];
        // dense_w4: the NVFP4 in-projections read f16 rows: a GDN layer's only product is in_proj (f16 into cx16, no
        // bf16 rows); an attention layer's q / k (NVFP4) read f16 rows in the MoE scratch's xh (free until the MLP
        // read), its v / index key (BF16 or K8) the bf16 rows in cx16
        uint16_t *xb = cx16, *xh = nullptr;
        if (kind[l] == model::LayerKind::gdn ? nvfp4(gdn[gdn_index[l]].in, gdn[gdn_index[l]].in8) : false) xb = nullptr, xh = cx16;
        else if (kind[l] != model::LayerKind::gdn) {
            const QsaLayer& a = qsa[qsa_index[l]];
            if (nvfp4(a.q, a.q8) || nvfp4(a.k, a.k8m) || nvfp4(a.v, a.v8) || nvfp4(a.ik, no8)) xh = moe_ps.xh;
        }
        FP4_TRY(hc_read(hc_attn[l], l == 0 ? hc::Source::kEmbed : l == 1 ? hc::Source::kStreams : hc::Source::kFold, tap,
                        xb, xh));
        FP4_TRY(hacc(l, 0, kH));
        if (tap) {
            if (dmodel.nvfp4)
                FP4_CUDA(tap_rows(cX, reinterpret_cast<uint16_t*>(taps_ring) + tap_k * kH, kTapLd, nlive, rows,
                                  &cctl_gpu->tap_off, kRingTapRows, s));
            else
                FP4_CUDA(tap_rows(cX, taps_ring + tap_k * kH, kTapLd, nlive, rows, &cctl_gpu->tap_off, kRingTapRows, s));
            ++tap_k;
        }
        if (kind[l] == model::LayerKind::gdn) {
            const GdnLayer& g = gdn[gdn_index[l]];
            if (g.in8.w && !nvfp4(g.in, g.in8)) {
                FP4_TRY(prod8x(g.in8, cproj, kGdnProj));
            } else if (g.fused) {
                FP4_TRY(prod16(g.in, cproj, kGdnProj));
            } else {
                FP4_TRY(prod16(g.a, cproj + kOffA, kGdnProj));
                FP4_TRY(prod16(g.b, cproj + kOffB, kGdnProj));
                FP4_TRY(prod16(g.qkv, cproj + kOffM, kGdnProj));
                FP4_TRY(prod16(g.z, cproj + kOffZ, kGdnProj));
            }
            // out_proj behind the scan (row gate, README "GDN out_proj behind the scan"): the scan publishes its
            // finished rows, the product's first tiles run on the 16 SMs the scan leaves free. The tile paths only
            // (the K8 32-row slices of small chunks wait for the whole scan).
            unsigned* gw = cgate + static_cast<size_t>(gdn_index[l]) * 64;
            // W8A8 out_proj: behind the scan too, through a gated quantization (prod8a8_quantize_gated publishes its
            // progress in words 40..55 of the layer's gate block, its product's exits in word 56); NIBBLER_A8_GATE=0
            // quantizes after the whole scan instead
            const bool o4 = nvfp4(g.out, g.out8);   // prompt_k8: out8 (K8) instead of the NVFP4 out
            const kern::K8Matrix& go8 = o4 ? no8 : g.out8;
            const bool out8 = go8.w && a8 && a8_out;
            // (dense_w4: the NVFP4 tiles behind the gate, prod_rows_gated, on the f16 rows the scan writes)
            const bool gated = gdn_gate && (!out8 || a8_gate) && rows > (go8.w ? std::max(opt.k8_loop_rows, 32) : 32);
            gdn::Layer Lc = g.Lc;
            if (gated) Lc.done = gw;
            Lc.out16_h = Lc.out16_h && o4;   // the K8 out reads bf16 rows
            FP4_CUDA(gdn::chunk(Lc, s));   // r as bf16 rows into cx16 (out16)
            const kern::RowGate rg{gw, gdn::kHeads, gw + gdn::kHeads};
            if (o4 && !gated) {
                FP4_TRY(prod4o(g.out, cY, kH));
            } else if (out8 && gated) {
                const kern::RowGate qg{gw + 40, 16, gw + 56};
                FP4_TRY(gpu::check((a8g ? kern::prod8g_quantize_gated : kern::prod8a8_quantize_gated)(
                                       cx16, g.out8.K, g.out8.K, cq8, g.out8.K, cqs, rows, nlive, rg, qg, s, true),
                                   "prod8a8_quantize_gated"));
                cq8x = false;
                FP4_TRY(gpu::check((a8g ? kern::prod8g_rows : kern::prod8a8_rows)(g.out8, cq8, g.out8.K, cqs, cY, kH, rows,
                                                                                  nlive, s, true,
                                                                                  kern::Prod8RowsLaunch{opt.k8_loop_rows}, &qg),
                                   "prod8a8_rows (out_proj)"));
            } else if (out8) {
                FP4_TRY(prod8o(g.out8, cY, kH));
            } else if (go8.w) {
                FP4_TRY(gpu::check(kern::prod8_rows(g.out8, cx16, g.out8.K, cY, kH, rows, nlive, s, true, nullptr,
                                                    kern::Prod8RowsLaunch{opt.k8_loop_rows}, gated ? &rg : nullptr),
                                   "prod8_rows (out_proj)"));
            } else if (gated) {
                FP4_TRY(gpu::check(kern::prod_rows_gated(g.out, cx16, g.out.K, cY, kH, rows, nlive, s, true, rg),
                                   "prod_rows_gated (out_proj)"));
            } else {
                FP4_TRY(prod16(g.out, cY, kH));
            }
            FP4_TRY(hacc(l, 1, gdn::kValue));
        } else {
            const QsaLayer& a = qsa[qsa_index[l]];
            auto pq = [&](const kern::K8Matrix& m8, const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
                return m8.w && !nvfp4(m, m8) ? prod8x(m8, y, ldy) : prod16(m, y, ldy);
            };
            FP4_TRY(pq(a.q8, a.q, cproj + kCq, kGdnProj));
            FP4_TRY(pq(a.k8m, a.k, cproj + kCk, kGdnProj));
            FP4_TRY(pq(a.v8, a.v, cproj + kCv, kGdnProj));
            FP4_TRY(prod16(a.ik, cproj + kCik, kGdnProj));
            const bool o4 = nvfp4(a.o, a.o8);   // prompt_k8: o8 (K8) instead of the NVFP4 o_proj
            qsa::Layer Lc = a.Lc;
            Lc.out16_h = Lc.out16_h && o4;     // the K8 o_proj reads bf16 rows
            FP4_CUDA(qsa::prompt(Lc, rows, std::min(ctile, rows), s));   // u as bf16 rows into cx16 (out16)
            if (o4) FP4_TRY(prod4o(a.o, cY, kH));
            else if (a.o8.w && a8 && a8_out) FP4_TRY(prod8o(a.o8, cY, kH));
            else if (a.o8.w) {
                FP4_TRY(gpu::check(kern::prod8_rows(a.o8, cx16, a.o8.K, cY, kH, rows, nlive, s, true, nullptr,
                                                    kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                                   "prod8_rows (o_proj)"));
            } else FP4_TRY(prod16(a.o, cY, kH));
            FP4_TRY(hacc(l, 1, qsa::kOut));
        }
        FP4_TRY(hc_read(hc_mlp[l], hc::Source::kFold, false, moe_ps.xb, moe_ps.xh));
        FP4_TRY(hacc(l, 2, kH, moe_ps.xb));
        if (score) {   // score mode (A7): routing given per row (or its own), the experts used recorded
            kern::MoeLayer M = moe[l];
            M.force = sio_dev.force + static_cast<size_t>(l) * chunk_cap * 8;
            FP4_CUDA(kern::moe_prompt(M, moe_ps.xb, moe_ps.xh, kH, cY, kH, rows, nlive, moe_ps, s));
            FP4_CUDA(copy_words(moe_ps.idx, sio_dev.experts + static_cast<size_t>(l) * chunk_cap * 8, rows * 8, s));
        } else {
            FP4_CUDA(kern::moe_prompt(moe[l], moe_ps.xb, moe_ps.xh, kH, cY, kH, rows, nlive, moe_ps, s));
        }
        FP4_TRY(hacc(l, 3, kern::kMoeInner, moe_ps.hs));   // the shared expert's hs (bf16 for the K8 one)
        if (l == 0) {
            ple::Gather g = ple_gather;
            g.rows = cctl_gpu->prow, g.nrows = nlive, g.e = cple_e;
            FP4_CUDA(ple::gather_rows(g, rows, s));
            FP4_CUDA(kern::prod_rows(ple_key, XFmt::x16, cple_e, kH, cple_K, kW, rows, nlive, s));
            FP4_CUDA(kern::prod_rows(ple_value, XFmt::x16, cple_e, kH, cple_V, kH, rows, nlive, s));
            ple::Mix m = ple_mix;
            m.rows = cctl_gpu->prow, m.nrows = nlive;
            m.R = cR, m.y = cY, m.w_in = cWv, m.K = cple_K, m.V = cple_V;
            FP4_CUDA(ple::mix_rows(m, rows, s));
        }
    }
    if (minicpm && l1 == kLayers && !hess.empty()) {   // lm_head input Hessian: the final norm of the chunk's
                                                       // residual (calibration only; nothing else reads mc_x here)
        FP4_CUDA(engine::mc_rmsnorm(mc_h, mc_finln, mc_x, rows, kH, s));
        FP4_TRY(mc_hacc(0, -1, mc_x, kH));
    }
    if (l1 == kLayers && !minicpm) {
        qsa::Commit cm{cctl_gpu->qslot, 1, tail, crwin, qsa::scratch_rwin(chunk_cap)};
        cm.kv8 = kv8;
        FP4_CUDA(qsa::commit(cm, s));
    }
    if (score) {
        // Score mode (A7): the final mixer and the canonical head product on every row (the decode path's bits,
        // A1), in blocks of kScoreBlock rows, then the selection. The place to wire a stage-2 head (kStageHead).
        // f32 rows too when the stage-2 head reads them (cX below; merge of prompt-x16 and gate-audit)
        FP4_TRY(hc_read(hc_mixer, hc::Source::kFold, (stage2g & kStageHead) != 0, cx16, nullptr));
        const kern::ProdMatrix head = kern::head_matrix(lm_head);
        for (int b = 0; b * kScoreBlock < rows; ++b) {
            const int hb = std::min(kScoreBlock, rows - b * kScoreBlock);
            const int32_t* bl = sio_dev.ctl + 1 + b;
            const uint16_t* xb = cx16 + static_cast<size_t>(b) * kScoreBlock * kH;
            if (stage2g & kStageHead) {   // the stage-2 head's full two-plane pass (the decode path's full rows)
                // from the f32 rows, as decode: the head rounds them once to f16. The bf16 rows of cx16 would be
                // rounded twice (f32 -> bf16 -> f16) and give other logits than decode (A1; gate_probe identity)
                const float* xf = cX + static_cast<size_t>(b) * kScoreBlock * kH;
                kern::HeadOut ho;
                ho.ldl = kVocab;
                ho.argmax = head_dev->argmax, ho.max_logit = head_dev->max_logit, ho.lse = head_dev->lse;
                ho.top_id = head_dev->top_id, ho.top_logit = head_dev->top_logit, ho.top_logprob = head_dev->top_logprob;
                kern::Head2 hx = head2m;   // score mode wants exact log-probabilities: never the approximate head
                hx.approx = 0, hx.screen = {};
                for (int g = 0; g * 32 < hb; ++g) {
                    ho.logits = slogits + static_cast<size_t>(g) * 32 * kVocab;
                    FP4_CUDA(kern::head2_full(hx, XFmt::f32, xf + static_cast<size_t>(g) * 32 * kH, kH,
                                              std::min(32, hb - 32 * g), sio_dev.ctl + kScoreSub + b * (kScoreBlock / 32) + g,
                                              1, ho, head_scratch, s));
                }
            } else {
                FP4_TRY(gpu::check(kern::prod_rows(head, XFmt::x16, xb, kH, slogits, kVocab, hb, bl, s), "prod_rows (head)"));
            }
            const size_t r0 = static_cast<size_t>(b) * kScoreBlock, k0 = r0 * kScoreTop;
            ScoreArgs sa;
            sa.logits = slogits, sa.ldl = kVocab, sa.vocab = kVocab, sa.ncap = hb, sa.n_live = bl;
            sa.next = sio_dev.next + r0, sa.has_gather = sio_dev.ctl, sa.gather = sio_dev.gather + k0;
            sa.top_id = sio_dev.top_id + k0, sa.top_lp = sio_dev.top_lp + k0, sa.rest = sio_dev.rest + r0;
            sa.next_lp = sio_dev.next_lp + r0, sa.g_lp = sio_dev.g_lp + k0, sa.g_rest = sio_dev.g_rest + r0;
            FP4_CUDA(score_select(sa, s));
        }
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// The DFlash 2 ring commit after a chunked prompt: `calls` commits of 32 rows of taps_ring (rows and live counts
// from the mapped RingControl).
Result<void> Core::Impl::record_ring(int calls) {
    cudaStream_t s = stream.get();
    static_assert(sizeof(RingControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(rctl_dev), reinterpret_cast<int32_t*>(rctl_gpu),
                        static_cast<int>(sizeof(RingControl) / 4), s));
    constexpr int kc = kern::kDraftMaxCommit;
    for (int c = 0; c < calls; ++c) {
        if (dspark)
            FP4_CUDA(kern::dspark_commit(dsmodel, rings, taps_ring + static_cast<size_t>(c) * kc * kTapLd, kTapLd,
                                         rctl_gpu->drow + c * kc, kc, &rctl_gpu->cnt[c], nullptr, ds_scratch, s));
        else if (dmodel.nvfp4)
            FP4_CUDA(kern::draft_commit(dmodel, rings, reinterpret_cast<const uint16_t*>(taps_ring) + static_cast<size_t>(c) * kc * kTapLd,
                                        kTapLd, rctl_gpu->drow + c * kc, kc, &rctl_gpu->cnt[c], nullptr, draft_scratch, s));
        else
            FP4_CUDA(kern::draft_commit(dmodel, rings, taps_ring + static_cast<size_t>(c) * kc * kTapLd, kTapLd,
                                        rctl_gpu->drow + c * kc, kc, &rctl_gpu->cnt[c], nullptr, draft_scratch, s));
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// The lazy GDN commit's flush: the window kernel of every GDN layer on the FlushControl entries (nrows 0: they only
// replay their pending rows into S and hist).
Result<void> Core::Impl::record_flush() {
    cudaStream_t s = stream.get();
    static_assert(sizeof(FlushControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(fctl_dev), reinterpret_cast<int32_t*>(fctl_gpu),
                        static_cast<int>(sizeof(FlushControl) / 4), s));
    for (const GdnLayer& g : gdn) FP4_CUDA(gdn::window(g.Lf, s));
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

Result<void> Core::Impl::flush(int s) {
    int n = 0;
    for (int i = 0; i < opt.slots; ++i) {
        SlotState& st = slot[static_cast<size_t>(i)];
        if ((s >= 0 && i != s) || st.pkeep <= 0) continue;
        fctl->gslot[n++] = gdn::Slot{0, 0, i, 0, 0, 0, 0, stage_buf ^ 1, st.pkeep, st.prow0, st.palt, {}};
    }
    if (n == 0) return {};
    for (int i = n; i < opt.slots; ++i) fctl->gslot[i] = gdn::Slot{};
    FP4_TRY(launch(g_flush));
    for (int i = 0; i < opt.slots; ++i)
        if (s < 0 || i == s) slot[static_cast<size_t>(i)].pkeep = 0;
    return {};
}

Result<void> Core::Impl::launch(const gpu::Graph& g) {
    done.reset(0);
    std::atomic_thread_fence(std::memory_order_seq_cst);   // the control block is written before the launch
    const auto t0 = Clock::now();
    FP4_TRY(g.launch(stream.get()));
    const auto t1 = Clock::now();
    auto waited = done.wait(1, stream.get(), 5000.0);
    launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    wait_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
    return waited;
}

// Writes the row table of a window into the mapped control block; returns the number of rows.
Result<int> Core::Impl::fill(std::span<const WindowIn> in, Mode mode) {
    if (in.empty() || in.size() > static_cast<size_t>(kWS)) return fail("a window holds 1..{} slots, not {}", kWS, in.size());
    Control& c = *ctl;
    int n = 0, nl = 0;
    for (int i = 0; i < kWS; ++i) c.gslot[i] = gdn::Slot{}, c.acc[i] = AcceptSlot{}, c.dsamp[i] = kern::DraftSample{};
    for (int i = 0; i < kQsaSlots; ++i) c.qslot[i] = qsa::Slot{};
    for (size_t i = 0; i < in.size(); ++i) {
        const WindowIn& wi = in[i];
        const int s = wi.slot;
        if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
        for (size_t j = 0; j < i; ++j)
            if (in[j].slot == s) return fail("slot {} twice in one window", s);
        const int W = static_cast<int>(wi.tokens.size());
        const int NL = static_cast<int>(wi.leaves.size());
        if (W < 1 || n + W + NL > kRows) return fail("a window holds 1..{} rows", kRows);
        if (NL > 0) {   // the draft tree: leaves beside row 1 (README "Draft tree")
            if (mode != Mode::decode || W < 2 || wi.force_keep >= 0 || NL > gdn::kMaxLeaves)
                return fail("leaves need a decode window of >= 2 rows without force_keep, at most {}", gdn::kMaxLeaves);
            if (nl + NL > leaf_cap) return fail("a window holds at most {} leaves", leaf_cap);
            for (int32_t t : wi.leaves)
                if (t < 0 || t >= vocab_ || t == wi.tokens[1]) return fail("leaf id {} out of range or equal to row 1", t);
            if (NL == 2 && wi.leaves[0] == wi.leaves[1]) return fail("two equal leaves");
        }
        SlotState& st = slot[s];
        if (st.pos + W > opt.max_context) return fail("slot {} is full ({} + {} tokens)", s, st.pos, W);
        // images (docs/design/vision.md 3.4): a window row sits at cell + delta on all axes and rotates its group key
        // at (cell & ~3) + delta - right only when no image row lies at or after its group start
        if ((st.pos & ~3) < st.media_end)
            return fail("slot {}: window rows from {} are within 4 cells of an image ending at {} (a prompt chunk with "
                        "the media plan reads them)", s, st.pos, st.media_end);
        for (int32_t t : wi.tokens)
            if (t < 0 || t >= vocab_) return fail("token id {} out of range", t);
        if (wi.force_keep > W) return fail("force_keep {} > {} rows", wi.force_keep, W);
        FP4_TRY(map_pages(s, st.pos + W));
        int32_t* hist_row = history_host + static_cast<size_t>(s) * opt.max_context;
        for (int j = 0; j < W; ++j) {
            const int32_t t = wi.tokens[static_cast<size_t>(j)];
            hist_row[st.pos + j] = t;
            c.ids[n + j] = t;
            const int32_t p1 = j >= 1 ? wi.tokens[static_cast<size_t>(j) - 1] : st.prev1;
            const int32_t p2 = j >= 2 ? wi.tokens[static_cast<size_t>(j) - 2] : j == 1 ? st.prev1 : st.prev2;
            c.prow[n + j] = ple::Row{t, p1, p2, st.pos + j, s};
        }
        for (int j = 0; j < W; ++j) c.drow[n + j] = kern::DraftCommitRow{s, st.pos + j};
        const bool decode = mode == Mode::decode;
        {   // stage-2 head: logprob rows run the full pass; greedy rows without penalties screen for their top 1.
            // CoreOptions::head_exact: every row runs the full pass (a screened row's top-k equals the full pass's by
            // construction, kern_head2_tests, but its logits row holds pass-1 scores).
            const DecodeParams hp = wi.decode ? *wi.decode : DecodeParams{};
            const bool full = mode == Mode::score || wi.full_head || opt.head_exact;
            const bool greedy1 = decode && hp.temperature <= 0.f && hp.presence == 0.f && hp.frequency == 0.f &&
                                 hp.repetition == 1.f;
            for (int j = 0; j < W + NL; ++j) c.hfull[n + j] = full ? 1 : 0, c.hk[n + j] = greedy1 ? 1 : kTopK;
        }
        for (int j = 0; j < NL; ++j) {   // leaf rows after the slot's chain: position p + 1, children of row 0
            const int lr = n + W + j, lk = nl + j;
            const int32_t t = wi.leaves[static_cast<size_t>(j)];
            c.ids[lr] = t;
            c.prow[lr] = ple::Row{t, wi.tokens[0], st.prev1, st.pos + 1, opt.slots + lk};
            c.drow[lr] = kern::DraftCommitRow{s, st.pos + 1};
            c.qslot[in.size() + static_cast<size_t>(lk)] = qsa::Slot{lr, 1, st.pos + 1, 0, s, n + 1, 0, {}};
            c.qslot[in.size() + static_cast<size_t>(lk)].delta = st.delta;
            c.leaf[lk] = LeafRow{s, st.pos + 1, lr, static_cast<int32_t>(i), opt.slots + lk, {}};
        }
        // A decode slot with one row commits in place unless it keeps nothing (cancel, A12); more rows: replay (A2).
        const bool inplace = !decode || (W == 1 && wi.force_keep != 0);
        // lazy commit: the window stages its rows in buffer stage_buf ^ 1 and first replays the slot's pending rows
        c.gslot[i] = gdn::Slot{n, W + NL, s, inplace ? gdn::kInPlace : 0, decode ? 0 : W, NL, 0, stage_buf ^ 1,
                               st.pkeep, st.prow0, st.palt, {}};
        c.qslot[i] = qsa::Slot{n, W, st.pos, decode ? 0 : W, s, 0, 0, {}};
        c.qslot[i].delta = st.delta;
        AcceptSlot& a = c.acc[i];
        a.row0 = n, a.nrows = W + NL, a.pos0 = st.pos, a.state = s, a.nleaf = NL;
        a.mode = !decode ? kAcceptAll : wi.force_keep >= 0 ? kAcceptForced : kAcceptMatch;
        a.force_keep = wi.force_keep;
        const DecodeParams dp = wi.decode ? *wi.decode : DecodeParams{};
        a.budget = std::max(1, dp.budget);
        a.n_stop = static_cast<int32_t>(std::min<size_t>(dp.stop_ids.size(), kMaxStopIds));
        for (int j = 0; j < a.n_stop; ++j) a.stop[j] = dp.stop_ids[static_cast<size_t>(j)];
        a.temperature = dp.temperature, a.top_p = dp.top_p, a.min_p = dp.min_p, a.top_k = dp.top_k;
        a.presence = dp.presence, a.frequency = dp.frequency, a.repetition = dp.repetition, a.last_n = dp.last_n;
        a.seed_lo = static_cast<uint32_t>(dp.seed), a.seed_hi = static_cast<uint32_t>(dp.seed >> 32);
        // speculative sampling (A14 "rs"): sampled decode slots only; the accept by the rule needs >= 2 rows
        const bool sampled = decode && dp.temperature > 0.f;
        if ((wi.spec & kSpecAccept) && !(sampled && wi.force_keep < 0 && W >= 2 && drafter))
            return fail("speculative acceptance needs a sampled decode window of >= 2 rows");
        a.spec = wi.spec & kSpecAccept ? kSpecRs : 0;
        if (wi.draft && (wi.spec & kSpecDraw) && sampled)
            c.dsamp[i] = kern::DraftSample{1, a.seed_lo, a.seed_hi, dp.temperature, dp.top_p, dp.min_p, dp.top_k,
                                           spec_src, spec_qtemp, {}};
        n += W + NL;
        nl += NL;
    }
    // Lazy commit: slots outside this window with pending rows get an entry with no rows that only replays them (the
    // window overwrites the other buffer next time); without a free entry they are flushed first.
    {
        int e = static_cast<int>(in.size());
        for (int s = 0; s < opt.slots; ++s) {
            const SlotState& st = slot[static_cast<size_t>(s)];
            if (st.pkeep <= 0) continue;
            bool inside = false;
            for (const WindowIn& wi : in) inside |= wi.slot == s;
            if (inside) continue;
            if (e < ws) c.gslot[e++] = gdn::Slot{0, 0, s, 0, 0, 0, 0, stage_buf ^ 1, st.pkeep, st.prow0, st.palt, {}};
            else FP4_TRY(flush(s));
        }
    }
    c.nrows = n;
    c.dc_n = n;
    c.nl = nl;
    int nd = 0;
    while (mode == Mode::decode && nd < static_cast<int>(in.size()) && in[static_cast<size_t>(nd)].draft) ++nd;
    for (size_t i = static_cast<size_t>(nd); i < in.size(); ++i)
        if (mode == Mode::decode && in[i].draft) return fail("the drafted slots must come first in a window");
    c.ds_n = dspark ? std::min(nd, 1) : nd;   // DSpark: the block serves the first drafted slot (docs/minicpm/05)
    if (nd && !drafter) return fail("a drafted window needs the drafter (CoreOptions::drafter)");
    if (nd > 1 && !have_multi) return fail("{} drafted slots in one window need CoreOptions::multi_draft", nd);
    if (nd > kDraftSlotsPerCall) return fail("{} drafted slots in one window: at most {}", nd, kDraftSlotsPerCall);
    return n;
}

// After the done word: what each slot kept and emitted; the slots advance.
void Core::Impl::collect(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out) {
    // lazy commit: the window replayed every pending row (its slots' and the flush entries'); its own kept rows of
    // non-in-place slots now wait in the buffer it staged them in
    stage_buf ^= 1;
    for (SlotState& st : slot) st.pkeep = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        const WindowIn& wi = in[i];
        const int W = static_cast<int>(wi.tokens.size());
        WindowOut o{};
        if (mode == Mode::decode) {
            const AcceptOut& a = acc_host[i];
            const int NL = static_cast<int>(wi.leaves.size());
            o.keep = std::clamp(a.keep, 0, W);
            o.emitted = std::clamp(a.emitted, 0, W);
            o.finish = a.finish;
            o.taken = NL > 0 && a.take >= 1 && a.take <= NL && o.keep == 2 ? a.take : 0;
            std::copy(a.token, a.token + o.emitted, o.token);
            std::copy(a.choice, a.choice + W + NL, o.choice);
        } else {
            o.keep = W;
        }
        if (mode == Mode::decode && wi.draft && dspark) {   // DSpark drafts the first drafted slot only
            o.drafted = i == 0;
            if (o.drafted) {
                o.draft_n = std::clamp(ds_count_host[0], 0, kern::kDsDrafts);
                std::copy(dout_ids_host, dout_ids_host + kern::kDsDrafts, o.draft);
                std::copy(dout_q_host, dout_q_host + kern::kDsDrafts, o.draft_q);
            }
        } else if (mode == Mode::decode && wi.draft) {   // drafted slots come first: entry i has pass slot i
            o.drafted = true;
            o.draft_n = kDraftCount;
            o.has_alt = true;
            std::copy(dout_ids_host + i * kDraftCount, dout_ids_host + (i + 1) * kDraftCount, o.draft);
            std::copy(dout_q_host + i * kDraftCount, dout_q_host + (i + 1) * kDraftCount, o.draft_q);
            std::copy(dout_alt_host + i * kDraftAlt, dout_alt_host + (i + 1) * kDraftAlt, o.alt);
            std::copy(dout_altq_host + i * kDraftAlt, dout_altq_host + (i + 1) * kDraftAlt, o.alt_q);
        }
        SlotState& st = slot[wi.slot];
        for (int j = 0; j < o.keep; ++j) {
            const int32_t t = j == 1 && o.taken ? wi.leaves[static_cast<size_t>(o.taken) - 1] : wi.tokens[static_cast<size_t>(j)];
            st.prev2 = st.prev1, st.prev1 = t;
        }
        if (o.taken)   // the kept leaf holds position p + 1 (fill wrote row 1's token there)
            history_host[static_cast<size_t>(wi.slot) * opt.max_context + st.pos + 1] = wi.leaves[static_cast<size_t>(o.taken) - 1];
        st.pos += o.keep;
        const gdn::Slot& g = ctl->gslot[i];
        if (!(g.flags & gdn::kInPlace) && o.keep > 0) st.pkeep = o.keep, st.prow0 = g.row0, st.palt = o.taken ? W + o.taken - 1 : 1;
        if (i < out.size()) out[i] = o;
    }
}

Result<void> Core::Impl::run_window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, const gpu::Graph* g) {
    if (out.size() < in.size()) return fail("window: {} results for {} slots", out.size(), in.size());
    auto n = fill(in, mode);
    if (!n) return std::unexpected(n.error());
    if (mode == Mode::prompt)
        for (const WindowIn& wi : in) extra_add(wi.slot, wi.tokens);
    const int b = bucket_index(*n);
    if (!g) {
        const int nd = ctl->ds_n;
        int t = 0;
        while (t + 1 < kDraftTiers && nd > kDraftTier[t]) ++t;
        g = mode == Mode::prompt ? &g_body[b]
            : nd == 0            ? &g_full[b]
            : nd == 1            ? &g_draft[b]
                                 : &g_dtier[t][b];
        if (nd > 1 && (t >= draft_tiers || g->nodes() == 0)) return fail("no drafter graph for {} slots in a {}-row window", nd, kBuckets[b]);
    }
    FP4_TRY(launch(*g));
    collect(in, mode, out);
    last_bucket = kBuckets[b];
    if (mode != Mode::prompt) have_logits = true, logit_rows = *n;
    return {};
}

// A free page of the pool with one reference, or -1.
int Core::Impl::alloc_page() {
    if (free_pages.empty()) return -1;
    const int p = free_pages.back();
    free_pages.pop_back();
    page_ref[static_cast<size_t>(p)] = 1;
    return p;
}

void Core::Impl::release_page(int p) {
    if (p < 0 || p >= kv_pages || page_ref[static_cast<size_t>(p)] <= 0) return;
    if (--page_ref[static_cast<size_t>(p)] == 0) free_pages.push_back(p);
}

// KV pages for every position < upto of slot s (design A17: a page per 256 positions from the shared pool).
Result<void> Core::Impl::map_pages(int s, int upto) {
    SlotState& st = slot[s];
    while (static_cast<int>(st.pages.size()) * 256 < upto) {
        const int p = alloc_page();
        if (p < 0) return fail("the KV pool is full ({} pages)", kv_pages);
        pages_host[static_cast<size_t>(s) * ld_pages + st.pages.size()] = p;
        st.pages.push_back(p);
    }
    return {};
}

// The prompt path (design A16): chunks of at most chunk_cap rows, each through the graph of the smallest bucket that
// holds it; then, with the drafter, the ring commit of the last kDraftReach positions read here.
Result<void> Core::Impl::do_prompt(int s, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, int nv4) {
    FP4_TRY(job_start(s, tokens, nv4));
    for (;;) {
        int read = 0;
        bool finished = false;
        const int before = job.i;
        if (auto res = job_run(0, &read, &finished); !res) {
            job.slot = -1;
            return res;
        }
        if (finished) break;
        if (read != before && progress && !progress(read)) {   // stopped by the caller (empty message)
            job.slot = -1;
            return fail("");
        }
    }
    return {};
}

Result<void> Core::Impl::job_start(int s, std::span<const int32_t> tokens, int nv4, const MediaPlan* media) {
    if (!chunk_cap) return fail("the core was opened without the prompt chunk path");
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (job.slot >= 0) return fail("a prompt read (slot {}) is still in progress", job.slot);
    const int n = static_cast<int>(tokens.size());
    SlotState& st = slot[s];
    if (st.pos + n > opt.max_context) return fail("slot {} is full ({} + {} tokens)", s, st.pos, n);
    for (int32_t t : tokens)
        if (t < 0 || t >= vocab_) return fail("token id {} out of range", t);
    if (minicpm && media && !media->spans.empty()) return fail("images are not served for this model");
    job.spans.clear(), job.rows.clear();
    if ((!media || media->spans.empty()) && (st.pos & ~3) < st.media_end)
        return fail("slot {}: a read from {} is within 4 cells of an image ending at {}: it needs the media plan", s, st.pos,
                    st.media_end);
    if (media && !media->spans.empty()) {   // images (docs/design/vision.md 2, 3)
        const std::span<const MediaSpan> sp = media->spans;
        std::string why;
        if (!spans_valid(sp, opt.max_context, &why)) return fail("{}", why);
        if (media->rows.size() != sp.size()) return fail("media: {} row pointers for {} spans", media->rows.size(), sp.size());
        // the slot's state must be this sequence's: its delta and media end at the read's start
        if (st.delta != mrope_delta(sp, st.pos) || st.media_end != engine::media_end(sp, st.pos))
            return fail("media: slot {} at {} has rope delta {} and media end {}, the plan {} and {}", s, st.pos, st.delta,
                        st.media_end, mrope_delta(sp, st.pos), engine::media_end(sp, st.pos));
        for (size_t sk = 0; sk < sp.size(); ++sk) {
            const int a = std::max(sp[sk].cell, st.pos), b = std::min(span_end(sp[sk]), st.pos + n);
            if (a >= b) continue;
            if (!media->rows[sk]) return fail("media: span {} (cells {} .. {}) has no rows", sk, sp[sk].cell, span_end(sp[sk]) - 1);
            if (sp[sk].gh == 0) continue;   // the test form (mrope.h): any ids
            for (int c = a; c < b; ++c) {
                const int32_t t = tokens[static_cast<size_t>(c - st.pos)];
                if (t != kImagePad && t != kVideoPad) return fail("media: cell {} of span {} holds id {}, not a pad", c, sk, t);
            }
        }
        job.spans.assign(sp.begin(), sp.end());
        job.rows.assign(media->rows.begin(), media->rows.end());
    }
    FP4_TRY(map_pages(s, st.pos + n));
    FP4_TRY(flush(s));   // the chunk kernel reads S and hist directly
    job.slot = s;
    job.tokens.assign(tokens.begin(), tokens.end());
    job.i = 0, job.part = 0, job.c = 0, job.b = 0;
    job.end = st.pos + n;
    job.w4 = chunk4_graphs > 0 && (nv4 < 0 ? n < k8_min : nv4 > 0);
    job.ring_base = std::max(st.pos, job.end - kDraftReach);   // positions whose taps the ring needs
    extra_add(s, tokens);
    return {};
}

// The slot's prompt ids outside the drafter's hot set, first come, at most kDraftExtra (mapped; the slot's draft
// rounds read them; none is in flight for a slot whose prompt is read or reset).
void Core::Impl::extra_add(int s, std::span<const int32_t> tokens) {
    if (!dmodel.extra) return;
    int32_t* ids = extra_host + static_cast<size_t>(s) * kern::kDraftExtra;
    int32_t& n = extra_host[static_cast<size_t>(rings.count) * kern::kDraftExtra + s];
    for (int32_t t : tokens) {
        if (n >= kern::kDraftExtra) break;
        if (t < 0 || t >= vocab_ || t == kImagePad || t == kVideoPad || hot_host[static_cast<size_t>(t)] ||
            std::find(ids, ids + n, t) != ids + n)
            continue;
        ids[n] = t;
        std::atomic_thread_fence(std::memory_order_release);   // the id before the count
        ++n;
    }
}

// The control block of the job's next chunk (rows i .. i + c - 1 of its tokens at the slot's position, c <= cap).
Result<void> Core::Impl::job_fill_chunk(int cap) {
    const int s = job.slot;
    SlotState& st = slot[s];
    const int n = static_cast<int>(job.tokens.size());
    const int c = std::min(cap, n - job.i);
    job.c = c;
    job.b = chunk_bucket_index(c, cap);
    int32_t* hist_row = history_host + static_cast<size_t>(s) * opt.max_context;
    ChunkControl& cc = *cctl;
    const int pos0 = st.pos;
    // images (docs/design/vision.md 3.3): when a span touches the chunk (a row's own or group-start cell is an image
    // row, or D changes inside it) every row's (t, h, w) comes from the table; else all rows sit at cell + D
    const bool media = !job.spans.empty();
    const bool table = media && media_touches(job.spans, pos0, pos0 + c);
    cc.nrows = c;
    cc.tap_off = pos0 - job.ring_base;
    cc.pos3_on = table ? 1 : 0;
    cc.gslot[0] = gdn::Slot{0, c, s, gdn::kInPlace, c, {}};
    cc.qslot[0] = qsa::Slot{0, c, pos0, c, s, {}};
    cc.qslot[0].delta = table ? 0 : media ? mrope_delta(job.spans, pos0) : st.delta;
    if (table) mrope_rows(job.spans, pos0, c, cc.pos3);
    const int32_t* tok = job.tokens.data() + job.i;
    for (int j = 0; j < c; ++j) {
        const int32_t t = tok[j];
        hist_row[pos0 + j] = t;
        cc.ids[j] = t;
        const int32_t p1 = j >= 1 ? tok[j - 1] : st.prev1;
        const int32_t p2 = j >= 2 ? tok[j - 2] : j == 1 ? st.prev1 : st.prev2;
        cc.prow[j] = ple::Row{t, p1, p2, pos0 + j, s};
    }
    // image rows: row j reads staging row j (id kVocab + j); the staging copy runs on the stream before the chunk's
    // graph (window graphs never read emb_x; the next chunk's copy is queued after this chunk's graphs)
    for (size_t sk = 0; sk < job.spans.size(); ++sk) {
        const MediaSpan& m = job.spans[sk];
        const int a = std::max(m.cell, pos0), b = std::min(span_end(m), pos0 + c);
        if (a >= b) continue;
        for (int x = a; x < b; ++x) cc.ids[x - pos0] = kVocab + (x - pos0);
        FP4_CUDA(cudaMemcpyAsync(emb_x + static_cast<size_t>(a - pos0) * kH, job.rows[sk] + static_cast<size_t>(a - m.cell) * kH,
                                 static_cast<size_t>(b - a) * kH * 2, cudaMemcpyDeviceToDevice, stream.get()));
    }
    return {};
}

void Core::Impl::job_end_chunk() {
    SlotState& st = slot[job.slot];
    for (int j = std::max(0, job.c - 2); j < job.c; ++j)
        st.prev2 = st.prev1, st.prev1 = job.tokens[static_cast<size_t>(job.i + j)];   // the real ids (pads), not cc.ids
    st.pos += job.c;
    job.i += job.c;
    job.part = 0;
    last_bucket = kChunkBuckets[job.b];
    if (!job.spans.empty()) st.delta = mrope_delta(job.spans, st.pos), st.media_end = engine::media_end(job.spans, st.pos);
}

// The DFlash 2 ring commit of the read's last kDraftReach positions.
Result<void> Core::Impl::job_ring() {
    if (!drafter) return {};
    const int s = job.slot;
    const int nk = job.end - job.ring_base;
    if (nk <= 0) return {};
    int j = 0;
    while ((kern::kDraftMaxCommit << j) < nk) ++j;
    RingControl& rc = *rctl;
    for (int c = 0; c < kRingCalls; ++c) rc.cnt[c] = std::clamp(nk - c * kern::kDraftMaxCommit, 0, kern::kDraftMaxCommit);
    for (int i = 0; i < nk; ++i) rc.drow[i] = kern::DraftCommitRow{s, job.ring_base + i};
    return launch(g_ring[j]);
}

// One step of the job: the whole next chunk (parts <= 0 or no part graphs) or up to `parts` sub-graphs of it; the
// ring commit when the last chunk is done.
Result<void> Core::Impl::job_run(int parts, int* read, bool* finished) {
    if (job.slot < 0) return fail("no prompt read in progress");
    const int n = static_cast<int>(job.tokens.size());
    *finished = false;
    if (job.i < n) {
        // a chunk read in parts holds at most kPartChunk rows (the other slots' rounds wait for one part)
        if (job.part == 0) FP4_TRY(job_fill_chunk(parts > 0 && have_parts ? std::min(chunk_cap, kPartChunk) : chunk_cap));
        if (parts <= 0 && job.part != 0) parts = kChunkParts;   // a chunk begun in parts ends in parts
        if (parts <= 0 || !have_parts) {
            if (job.part != 0) return fail("a prompt chunk is half read");
            if (job.w4 && job.b >= chunk4_graphs) return fail("an NVFP4 prompt chunk of {} rows (prompt_k8_min {})", job.c, k8_min);
            FP4_TRY(launch(job.w4 ? g_chunk4[job.b] : g_chunk[job.b]));
            job_end_chunk();
        } else {
            for (int done_parts = 0; done_parts < parts && job.part < kChunkParts; ++done_parts) {
                if (job.w4 && job.b >= chunk4_graphs) return fail("an NVFP4 prompt chunk of {} rows (prompt_k8_min {})", job.c, k8_min);
                FP4_TRY(launch(job.w4 ? g_part4[job.b][job.part] : g_part[job.b][job.part]));
                ++job.part;
            }
            if (job.part == kChunkParts) job_end_chunk();
        }
    }
    *read = job.i;
    if (job.i >= n && job.part == 0) {
        FP4_TRY(job_ring());
        job.slot = -1;
        *finished = true;
    }
    return {};
}

// Score mode (A7): the prompt path chunk by chunk through the score graphs; per chunk the next ids and the gather
// rows go to mapped memory, the results come back from it.
Result<void> Core::Impl::do_score(int s, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                                  std::span<const uint8_t> force, ScoreRows* out, const MediaPlan* media) {
    if (!opt.score) return fail("the core was opened without score mode");
    const size_t n = tokens.size(), K = kScoreTop, E = static_cast<size_t>(kLayers) * 8, C = static_cast<size_t>(chunk_cap);
    if (!gather.empty() && gather.size() != n * K) return fail("score: {} gather ids for {} positions", gather.size(), n);
    if (!force.empty() && force.size() != n * E) return fail("score: {} forced experts for {} positions", force.size(), n);
    FP4_TRY(job_start(s, tokens, -1, media));
    out->top_id.assign(n * K, 0), out->top_lp.assign(n * K, 0), out->rest.assign(n, 0), out->next_lp.assign(n, 0);
    out->gather_lp.assign(gather.empty() ? 0 : n * K, 0), out->gather_rest.assign(gather.empty() ? 0 : n, 0);
    out->experts.assign(n * E, 0);
    std::memset(sio.force, 0xFF, kLayers * C * 8 * 4);   // free routing unless given
    while (job.i < static_cast<int>(n)) {
        if (auto e = job_fill_chunk(chunk_cap); !e) {
            job.slot = -1;
            return e;
        }
        const int c = job.c, i0 = job.i;
        sio.ctl[0] = gather.empty() ? 0 : 1;
        for (int b = 0; b < kScoreBlocks; ++b) sio.ctl[1 + b] = std::clamp(c - b * kScoreBlock, 0, kScoreBlock);
        for (int g = 0; kScoreSub + g < kScoreCtlWords; ++g) sio.ctl[kScoreSub + g] = std::clamp(c - g * 32, 0, 32);
        for (int j = 0; j < c; ++j) sio.next[j] = static_cast<size_t>(i0 + j + 1) < n ? tokens[static_cast<size_t>(i0 + j + 1)] : -1;
        if (!gather.empty()) std::memcpy(sio.gather, gather.data() + static_cast<size_t>(i0) * K, static_cast<size_t>(c) * K * 4);
        if (!force.empty())
            for (int j = 0; j < c; ++j)
                for (size_t l = 0; l < static_cast<size_t>(kLayers); ++l)
                    for (int ek = 0; ek < 8; ++ek)
                        sio.force[(l * C + static_cast<size_t>(j)) * 8 + static_cast<size_t>(ek)] =
                            force[(static_cast<size_t>(i0 + j)) * E + l * 8 + static_cast<size_t>(ek)];
        if (auto e = launch(g_score[job.b]); !e) {
            job.slot = -1;
            return e;
        }
        if (const char* dh = std::getenv("NIBBLER_DUMP_H"); dh && *dh && (stage2g & kStageHead)) {
            // studies (head2_study approx): append the chunk's final f32 rows h (the head's input) to the file
            std::vector<float> hb(static_cast<size_t>(c) * kH);
            FP4_CUDA(cudaMemcpy(hb.data(), cX, hb.size() * 4, cudaMemcpyDeviceToHost));
            if (FILE* f = std::fopen(dh, "ab")) std::fwrite(hb.data(), 4, hb.size(), f), std::fclose(f);
        }
        const size_t o = static_cast<size_t>(i0);
        std::memcpy(out->top_id.data() + o * K, sio.top_id, static_cast<size_t>(c) * K * 4);
        std::memcpy(out->top_lp.data() + o * K, sio.top_lp, static_cast<size_t>(c) * K * 4);
        std::memcpy(out->rest.data() + o, sio.rest, static_cast<size_t>(c) * 4);
        std::memcpy(out->next_lp.data() + o, sio.next_lp, static_cast<size_t>(c) * 4);
        if (!gather.empty()) {
            std::memcpy(out->gather_lp.data() + o * K, sio.g_lp, static_cast<size_t>(c) * K * 4);
            std::memcpy(out->gather_rest.data() + o, sio.g_rest, static_cast<size_t>(c) * 4);
        }
        for (int j = 0; j < c; ++j)
            for (size_t l = 0; l < static_cast<size_t>(kLayers); ++l)
                for (int ek = 0; ek < 8; ++ek)
                    out->experts[(o + static_cast<size_t>(j)) * E + l * 8 + static_cast<size_t>(ek)] =
                        static_cast<uint8_t>(sio.experts[(l * C + static_cast<size_t>(j)) * 8 + static_cast<size_t>(ek)]);
        job_end_chunk();
    }
    auto e = job_ring();
    job.slot = -1;
    return e;
}

// ------------------------------------------------------------------------------------------------ snapshots (A17)

Result<void> Core::Impl::do_snapshot_save(int s, int e) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    if (job.slot == s && job.part != 0) return fail("slot {} is in the middle of a prompt chunk", s);
    FP4_TRY(flush(s));
    const SlotState& st = slot[s];
    cudaStream_t cs = stream.get();
    uint8_t* dst = snap_pool + static_cast<size_t>(e) * snap_bytes;
    FP4_CUDA(cudaMemcpyAsync(dst, gdn_state + static_cast<size_t>(s) * 30 * gdn::kStateFloats, 30 * gdn::kStateBytes,
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_tail, tail + static_cast<size_t>(s) * qsa::kTailFloats, qsa::kTailFloats * 4,
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_ple, ring + static_cast<size_t>(s) * kRingRows * kW,
                             static_cast<size_t>(kRingRows) * kW * 4, cudaMemcpyDefault, cs));
    if (drafter) {
        FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dkv, reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes,
                                 kern::kDraftRingKvBytes, cudaMemcpyDefault, cs));
        FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dtag, reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes,
                                 kern::kDraftRingTagBytes, cudaMemcpyDefault, cs));
    }
    FP4_TRY(stream.sync());
    snap_info[static_cast<size_t>(e)] = SnapshotInfo{true, st.pos, st.prev1, st.prev2, st.delta, st.media_end};
    return {};
}

Result<void> Core::Impl::do_resume(int s, int e, std::span<const int32_t> history, std::span<const int> pages, bool adopt) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots || !snap_info[static_cast<size_t>(e)].valid) return fail("snapshot entry {} is empty", e);
    if (job.slot == s) return fail("slot {} is reading a prompt", s);
    const SnapshotInfo si = snap_info[static_cast<size_t>(e)];
    const int need = (si.pos + 255) / 256;
    if (static_cast<int>(history.size()) < si.pos) return fail("resume: {} history tokens for position {}", history.size(), si.pos);
    if (static_cast<int>(pages.size()) < need) return fail("resume: {} pages for position {}", pages.size(), si.pos);
    if (si.pos >= opt.max_context) return fail("resume: position {} beyond the context", si.pos);
    for (int i = 0; i < need; ++i)
        if (pages[static_cast<size_t>(i)] < 0 || pages[static_cast<size_t>(i)] >= kv_pages ||
            page_ref[static_cast<size_t>(pages[static_cast<size_t>(i)])] <= 0)
            return fail("resume: page {} is not in use", pages[static_cast<size_t>(i)]);
    FP4_TRY(do_reset(s));
    extra_add(s, history.subspan(0, static_cast<size_t>(si.pos)));
    SlotState& st = slot[s];
    cudaStream_t cs = stream.get();
    const uint8_t* src = snap_pool + static_cast<size_t>(e) * snap_bytes;
    FP4_CUDA(cudaMemcpyAsync(gdn_state + static_cast<size_t>(s) * 30 * gdn::kStateFloats, src, 30 * gdn::kStateBytes,
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(tail + static_cast<size_t>(s) * qsa::kTailFloats, src + snap_off_tail, qsa::kTailFloats * 4,
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(ring + static_cast<size_t>(s) * kRingRows * kW, src + snap_off_ple,
                             static_cast<size_t>(kRingRows) * kW * 4, cudaMemcpyDefault, cs));
    if (drafter) {
        FP4_CUDA(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes,
                                 src + snap_off_dkv, kern::kDraftRingKvBytes, cudaMemcpyDefault, cs));
        FP4_CUDA(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes,
                                 src + snap_off_dtag, kern::kDraftRingTagBytes, cudaMemcpyDefault, cs));
    }
    // pages: the slot's references (taken or adopted); the page of position pos, if partly filled and shared, is copied
    for (int i = 0; i < need; ++i) {
        const int p = pages[static_cast<size_t>(i)];
        if (!adopt) ++page_ref[static_cast<size_t>(p)];
        st.pages.push_back(p);
    }
    if (adopt)
        for (size_t i = static_cast<size_t>(need); i < pages.size(); ++i) release_page(pages[i]);
    if (si.pos % 256 && page_ref[static_cast<size_t>(st.pages.back())] > 1) {
        const int fresh = alloc_page();
        if (fresh < 0) {
            for (int p : st.pages) release_page(p);
            st.pages.clear();
            return fail("the KV pool is full ({} pages)", kv_pages);
        }
        FP4_CUDA(cudaMemcpyAsync(kv_pool + static_cast<size_t>(fresh) * page_b,
                                 kv_pool + static_cast<size_t>(st.pages.back()) * page_b, page_b,
                                 cudaMemcpyDeviceToDevice, cs));
        release_page(st.pages.back());
        st.pages.back() = fresh;
    }
    for (size_t i = 0; i < st.pages.size(); ++i) pages_host[static_cast<size_t>(s) * ld_pages + i] = st.pages[i];
    std::memcpy(history_host + static_cast<size_t>(s) * opt.max_context, history.data(), static_cast<size_t>(si.pos) * 4);
    st.pos = si.pos, st.prev1 = si.prev1, st.prev2 = si.prev2;
    st.delta = si.rope_delta, st.media_end = si.media_end;
    return stream.sync();
}

void Core::Impl::read_row(int row, StepResult* out) const {
    const HeadHost& h = *head_host;
    out->argmax = h.argmax[row], out->max_logit = h.max_logit[row], out->lse = h.lse[row];
    std::memcpy(out->top_id, h.top_id + static_cast<size_t>(row) * kTopK, sizeof out->top_id);
    std::memcpy(out->top_logit, h.top_logit + static_cast<size_t>(row) * kTopK, sizeof out->top_logit);
    std::memcpy(out->top_logprob, h.top_logprob + static_cast<size_t>(row) * kTopK, sizeof out->top_logprob);
}

Result<void> Core::Impl::do_reset(int s) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (job.slot == s) job.slot = -1;   // a read in progress is dropped with the slot's content
    SlotState& st = slot[s];
    for (int p : st.pages) release_page(p);
    st = SlotState{};
    FP4_CUDA(cudaMemsetAsync(gdn_state + static_cast<size_t>(s) * 30 * gdn::kStateFloats, 0, 30 * gdn::kStateBytes,
                             stream.get()));
    if (drafter) {
        if (dspark) FP4_CUDA(kern::dspark_rings_clear(rings, s, stream.get()));
        else FP4_CUDA(kern::draft_rings_clear(rings, s, stream.get()));
    }
    if (dmodel.extra) extra_host[static_cast<size_t>(rings.count) * kern::kDraftExtra + s] = 0;
    return {};
}

Result<void> Core::Impl::do_profile(int s, int reps, Profile* out) {
    FP4_TRY(flush(-1));   // the timed graphs are launched again and again with one control block: nothing pending
    if (minicpm) {
        // MiniCPM (docs/minicpm/04): time the pass at the slot's current position (the caller read a prompt
        // there first), so a breakdown at a long position shows the dense attention's growth with position.
        // The launches below are destructive (they recompute one position), so the caller resets after.
    } else {
        FP4_TRY(do_reset(s));
        // a few real tokens first, so every buffer the family graphs read holds the values of a real pass
        const int32_t warm[4] = {248045, 846, 198, 9419};
        WindowOut wo[1];
        for (int32_t t : warm) {
            const WindowIn wi{s, std::span<const int32_t>(&t, 1)};
            FP4_TRY(run_window(std::span(&wi, 1), Mode::score, wo, nullptr));
        }
    }
    const int32_t timed = 1814;   // the timed passes all compute this position again
    const WindowIn wi{s, std::span<const int32_t>(&timed, 1)};
    auto n = fill(std::span(&wi, 1), Mode::score);
    if (!n) return std::unexpected(n.error());
    ctl->hfull[0] = 0, ctl->hk[0] = 1;   // the stage-2 head as for a greedy decode row (screened)
    auto timer = gpu::EventTimer::create();
    if (!timer) return std::unexpected(timer.error());
    auto time_graph = [&](const gpu::Graph& g) -> Result<double> {
        std::vector<double> ms;
        for (int i = 0; i < reps; ++i) {
            FP4_TRY(timer->start(stream.get()));
            FP4_TRY(g.launch(stream.get()));
            FP4_TRY(timer->stop(stream.get()));
            auto m = timer->ms();
            if (!m) return std::unexpected(m.error());
            ms.push_back(*m);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    auto full = time_graph(g_full[0]);
    if (!full) return std::unexpected(full.error());
    auto body = time_graph(g_body[0]);
    if (!body) return std::unexpected(body.error());
    out->pass_ms = *full, out->body_ms = *body;
    out->kernels = static_cast<int>(g_full[0].nodes());
    out->families.clear();
    const char* names_q[kFamilies] = {"hyper-connections (81 reads)", "Gated DeltaNet (30 layers)",
                                      "attention QSA (10 layers + commit)", "MoE (40 layers, 8 experts)",
                                      "PLE / n-gram (layer 1)", "head (lm_head + top-k + accept)",
                                      "DFlash 2 taps + ring commit"};
    const char* names_m[kFamilies] = {"norms (MiniCPM residuals)", "Gated DeltaNet (30 layers)",
                                      "dense attention (10 layers)", "MoE + shared expert (40 layers)",
                                      "PLE / n-gram (none)", "head (lm_head + top-k + accept)",
                                      "DFlash 2 taps + ring commit"};
    const char* const* names = minicpm ? names_m : names_q;
    out->bytes = 0;
    for (int f = 0; f < kFamilies; ++f) {
        if (f == 6 && !drafter) continue;
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(1, true, false, 1u << f); });
        if (!g) return fail_with("capturing a family graph", g.error());
        const int nk = fam_kernels[f];
        auto ms = time_graph(*g);
        if (!ms) return std::unexpected(ms.error());
        out->families.push_back({names[f], nk, *ms, fam_bytes[f]});
        out->bytes += fam_bytes[f];
    }
    // The machine's measured read rate, same process, same memory: plain reads of 1 GiB at 8 places in the device
    // block (the weights and buffers), the best one (best of 3 each). This is the plain-read ceiling of lab/memory
    // (278-286 GB/s). One read of the whole block is slower (195-244 GB/s, load_placement --probe); chained chunked
    // reads with PDL reach 2-4 % more (lab/stream).
    {
        const auto* base = static_cast<const uint8_t*>(arena->device_base());
        const size_t used = arena->device_used() & ~size_t{4095};
        const size_t piece = std::min(size_t{1} << 30, used);
        out->read_gbps = 0;
        for (int i = 0; i < 8; ++i) {
            const size_t off = ((used - piece) / 7 * i) & ~size_t{4095};
            auto g = gpu::read_gbps(base + off, piece, stream.get(), 3);
            if (!g) return std::unexpected(g.error());
            out->read_gbps = std::max(out->read_gbps, *g);
        }
    }
    FP4_TRY(stream.sync());
    return do_reset(s);
}

Result<void> Core::Impl::do_fingerprint(int s, Fingerprint* out) {
    if (!opt.test_hooks) return fail("the core was opened without test hooks");
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    FP4_TRY(flush(s));
    const SlotState& st = slot[s];
    cudaStream_t cs = stream.get();
    FP4_CUDA(cudaMemsetAsync(hash_acc, 0, 64, cs));
    FP4_CUDA(hash_add(gdn_state + static_cast<size_t>(s) * 30 * gdn::kStateFloats, 30 * gdn::kStateFloats, 0, hash_acc + 0, cs));
    // TAIL: only the entries of the open group's committed positions 4 floor(pos/4) .. pos-1 mean anything
    for (int l = 0; l < qsa::kLayers; ++l)
        for (int p = st.pos & ~3; p < st.pos; ++p)
            FP4_CUDA(hash_add(tail + static_cast<size_t>(s) * qsa::kTailFloats + (static_cast<size_t>(l) * 4 + (p & 3)) * qsa::kIdxDim,
                              qsa::kIdxDim, (uint64_t(l) * 4 + (p & 3)) << 32, hash_acc + 1, cs));
    // KV: K and V cells of positions < pos, group keys of the complete groups, every layer
    for (size_t pi = 0; pi * 256 < static_cast<size_t>(st.pos); ++pi) {
        const int cells = std::min(256, st.pos - static_cast<int>(pi) * 256);
        const int groups = std::clamp(st.pos / 4 - static_cast<int>(pi) * 64, 0, 64);
        const uint8_t* page = kv_pool + static_cast<size_t>(st.pages[pi]) * page_b;
        for (int l = 0; l < qsa::kLayers; ++l) {
            const uint8_t* blk = page + static_cast<size_t>(l) * qsa::layer_bytes(kv8);
            const uint64_t salt = (static_cast<uint64_t>(pi) * 16 + l) << 36;
            for (int h = 0; h < qsa::kKvHeads; ++h) {
                if (kv8) {   // codes and exponents (4 per cell: one word)
                    const size_t off = static_cast<size_t>(h) * qsa::kPageTokens;
                    FP4_CUDA(hash_add(blk + off * qsa::kCell8, cells * qsa::kCell8 / 4, salt | (uint64_t(h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerV8 + off * qsa::kCell8, cells * qsa::kCell8 / 4,
                                      salt | (uint64_t(2 + h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerKe8 + off * qsa::kKv8Exps, cells, salt | (uint64_t(5 + h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerVe8 + off * qsa::kKv8Exps, cells, salt | (uint64_t(7 + h) << 32), hash_acc + 2, cs));
                    continue;
                }
                const size_t off = static_cast<size_t>(h) * qsa::kPageTokens * qsa::kCellBytes;
                FP4_CUDA(hash_add(blk + qsa::kLayerK + off, cells * qsa::kCellBytes / 4, salt | (uint64_t(h) << 32), hash_acc + 2, cs));
                FP4_CUDA(hash_add(blk + qsa::kLayerV + off, cells * qsa::kCellBytes / 4, salt | (uint64_t(2 + h) << 32), hash_acc + 2, cs));
            }
            FP4_CUDA(hash_add(blk + qsa::layer_kg(kv8), static_cast<size_t>(groups) * qsa::kIdxDim, salt | (uint64_t(4) << 32), hash_acc + 2, cs));
        }
    }
    for (int p = std::max(0, st.pos - 9); p < st.pos; ++p)
        FP4_CUDA(hash_add(ring + (static_cast<size_t>(s) * kRingRows + p % kRingRows) * kW, kW, uint64_t(p) << 32, hash_acc + 3, cs));
    if (drafter)
        FP4_CUDA(hash_ring(rings.kv, rings.tag, s, std::max(0, st.pos - kDraftReach), st.pos, hash_acc + 5, cs));
    unsigned long long h[6];
    FP4_CUDA(cudaMemcpyAsync(h, hash_acc, sizeof h, cudaMemcpyDeviceToHost, cs));
    FP4_TRY(stream.sync());
    out->gdn = h[0], out->tail = h[1], out->kv = h[2], out->ring = h[3], out->draft = h[5];
    out->pos = st.pos, out->prev1 = st.prev1, out->prev2 = st.prev2;
    return {};
}

// ------------------------------------------------------------------------------------------------ Core

Core::Core(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Core::~Core() {
    if (impl_ && impl_->stream.get()) cudaStreamSynchronize(impl_->stream.get());
}

std::unique_ptr<Core> Core::open(const CoreOptions& options, std::string* error) {
    auto impl = std::make_unique<Impl>();
    impl->opt = options;
    if (auto r = impl->init(); !r) {
        if (error) *error = r.error().message;
        return nullptr;
    }
    if (options.verbose) std::printf("%s", impl->report.c_str());
    return std::unique_ptr<Core>(new Core(std::move(impl)));
}

int Core::pin_launch_thread() {
    auto r = gpu::pin_launch_thread();
    return r ? *r : -1;
}

int Core::slots() const { return impl_->opt.slots; }
bool Core::has_drafter() const { return impl_->drafter; }
bool Core::dspark_drafter() const { return impl_->dspark; }
int Core::prompt_chunk() const { return impl_->chunk_cap; }

bool Core::hess_dump(std::string* error) {
    Impl& m = *impl_;
    auto bad = [&](std::string w) {
        if (error) *error = std::move(w);
        return false;
    };
    if (m.hess.empty()) return bad("NIBBLER_W4_HESS was not set at open");
    if (cudaStreamSynchronize(m.stream.get()) != cudaSuccess) return bad("stream");
    std::vector<unsigned long long> n(m.hess.size());
    if (cudaMemcpy(n.data(), m.hess_n, n.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of the counts");
    std::error_code ec;
    std::filesystem::create_directories(m.hess_dir, ec);
    std::string js = "[\n";
    std::vector<float> h;
    for (size_t i = 0; i < m.hess.size(); ++i) {
        const Impl::Hess& e = m.hess[i];
        h.resize(static_cast<size_t>(e.K) * e.K);
        if (cudaMemcpy(h.data(), e.H, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of H");
        const std::string name = std::format("L{:02}_{}.f32", e.layer, e.what);
        std::FILE* f = std::fopen((std::filesystem::path(m.hess_dir) / name).string().c_str(), "wb");
        if (!f || std::fwrite(h.data(), 4, h.size(), f) != h.size()) {
            if (f) std::fclose(f);
            return bad("cannot write " + name);
        }
        std::fclose(f);
        js += std::format("  {{\"file\": \"{}\", \"layer\": {}, \"what\": \"{}\", \"K\": {}, \"rows\": {}}}{}\n", name, e.layer,
                          e.what, e.K, n[i], i + 1 < m.hess.size() ? "," : "");
    }
    js += "]\n";
    std::FILE* f = std::fopen((std::filesystem::path(m.hess_dir) / "hess.json").string().c_str(), "wb");
    if (!f) return bad("cannot write hess.json");
    std::fwrite(js.data(), 1, js.size(), f);
    std::fclose(f);
    return true;
}

int Core::max_context() const { return impl_->opt.max_context; }
int Core::kv_tokens() const { return impl_->kv_pages * 256; }
int Core::rope_delta(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].delta : 0;
}
int Core::media_end(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].media_end : 0;
}
int Core::position(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].pos : 0;
}

int Core::leaf_capacity() const {
    return impl_->leaf_cap;
}
double Core::last_launch_us() const { return impl_->launch_us; }
double Core::last_wait_us() const { return impl_->wait_us; }
double Core::load_seconds() const { return impl_->load_s; }
std::string Core::startup_report() const { return impl_->report; }
int Core::last_bucket() const { return impl_->last_bucket; }

static bool fail_out(const Error& e, std::string* error) {
    if (error) *error = e.message;
    return false;
}

unsigned Core::stage2() const { return impl_->stage2g; }
bool Core::prompt_k8() const { return impl_->prompt_k8; }
int Core::prompt_k8_min() const { return impl_->prompt_k8 ? impl_->k8_min : 0; }

bool Core::score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather, ScoreRows* out,
                 std::string* error) {
    return score(slot, tokens, gather, {}, out, error);
}

bool Core::score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                 std::span<const uint8_t> force, ScoreRows* out, std::string* error, const MediaPlan* media) {
    if (!out) return fail_out(Error{"score: no output"}, error);
    if (auto r = impl_->do_score(slot, tokens, gather, force, out, media); !r) return fail_out(r.error(), error);
    return true;
}

unsigned stage2_from_env() {
    if (const char* e = std::getenv("NIBBLER_STAGE2")) {
        unsigned m = 0;
        std::string_view v(e);
        for (size_t a = 0; a < v.size();) {
            size_t b = v.find(',', a);
            if (b == std::string_view::npos) b = v.size();
            const std::string_view w = v.substr(a, b - a);
            if (w == "gdn") m |= kStageGdn;
            else if (w == "attn") m |= kStageAttn;
            else if (w == "attn_q") m |= kStageAttnQ;
            else if (w == "attn_k") m |= kStageAttnK;
            else if (w == "attn_v") m |= kStageAttnV;
            else if (w == "attn_o") m |= kStageAttnO;
            else if (w == "shared") m |= kStageShared;
            else if (w == "hc") m |= kStageHc;
            else if (w == "head") m |= kStageHead;
            else if (w == "moe_y") m |= kStageMoeY;
            else if (w == "kv8") m |= kStageKv8;
            else if (w == "moe_a8") m |= kStageMoeA8;
            else if (w == "dense_a8") m |= kStageDenseA8;
            else if (w == "dense_w4") m |= kStageDenseW4;
            a = b + 1;
        }
        return m;
    }
    if (const char* e = std::getenv("NIBBLER_STAGE")) return std::atoi(e) == 2 ? kStageAvailable : 0u;
    return kStageDefault;
}

std::string stage_name(unsigned g) {
    if (!g) return "stage 1";
    std::string s = "stage 2 (";
    // all four attention parts print as "attn" (the M7 name), fewer as their own names
    const bool attn = (g & kStageAttn) == kStageAttn;
    const std::pair<unsigned, const char*> names[] = {
        {kStageGdn, "gdn"},         {attn ? kStageAttn : kStageAttnQ, attn ? "attn" : "attn_q"},
        {attn ? 0u : kStageAttnK, "attn_k"}, {attn ? 0u : kStageAttnV, "attn_v"}, {attn ? 0u : kStageAttnO, "attn_o"},
        {kStageShared, "shared"},   {kStageHc, "hc"}, {kStageHead, "head"}, {kStageMoeY, "moe_y"},
        {kStageKv8, "kv8"}, {kStageMoeA8, "moe_a8"}, {kStageDenseA8, "dense_a8"}, {kStageDenseW4, "dense_w4"}};
    bool first = true;
    for (const auto& [bit, name] : names)
        if (g & bit) s += std::string(first ? "" : ", ") + name, first = false;
    return s + ")";
}

bool Core::reset(int slot, std::string* error) {
    if (auto r = impl_->do_reset(slot); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::step(int slot, int token, bool logits, StepResult* out, std::string* error) {
    Impl& m = *impl_;
    const int32_t t = token;
    const WindowIn wi{slot, std::span<const int32_t>(&t, 1)};
    WindowOut wo[1];
    if (auto r = m.run_window(std::span(&wi, 1), logits ? Mode::score : Mode::prompt, wo, nullptr); !r)
        return fail_out(r.error(), error);
    if (logits && out) m.read_row(0, out);
    return true;
}

bool Core::prompt(int slot, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, std::string* error,
                  int nv4) {
    if (auto r = impl_->do_prompt(slot, tokens, progress, nv4); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::prompt_start(int slot, std::span<const int32_t> tokens, std::string* error, int w4, const MediaPlan* media) {
    if (auto r = impl_->job_start(slot, tokens, w4, media); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::prompt_run(int parts, int* read, bool* finished, std::string* error) {
    int rd = 0;
    bool fin = false;
    if (auto r = impl_->job_run(parts, &rd, &fin); !r) {
        impl_->job.slot = -1;
        return fail_out(r.error(), error);
    }
    if (read) *read = rd;
    if (finished) *finished = fin;
    return true;
}

void Core::prompt_abort() { impl_->job.slot = -1; }
int Core::prompt_slot() const { return impl_->job.slot; }
bool Core::prompt_mid_chunk() const { return impl_->job.slot >= 0 && impl_->job.part != 0; }

int Core::kv_free_pages() const { return static_cast<int>(impl_->free_pages.size()); }
std::span<const int> Core::slot_pages(int slot) const {
    if (slot < 0 || slot >= impl_->opt.slots) return {};
    return impl_->slot[static_cast<size_t>(slot)].pages;
}
void Core::retain_pages(std::span<const int> pages) {
    for (int p : pages)
        if (p >= 0 && p < impl_->kv_pages && impl_->page_ref[static_cast<size_t>(p)] > 0) ++impl_->page_ref[static_cast<size_t>(p)];
}
void Core::release_pages(std::span<const int> pages) {
    for (int p : pages) impl_->release_page(p);
}
std::vector<int> Core::take_pages(int n) {
    std::vector<int> v;
    for (int p; static_cast<int>(v.size()) < n && (p = impl_->alloc_page()) >= 0;) v.push_back(p);
    return v;
}
int Core::page_refs(int page) const {
    return page >= 0 && page < impl_->kv_pages ? impl_->page_ref[static_cast<size_t>(page)] : 0;
}

int Core::snapshot_count() const { return impl_->opt.snapshots; }
size_t Core::snapshot_bytes() const { return impl_->snap_bytes; }
SnapshotInfo Core::snapshot_info(int entry) const {
    return entry >= 0 && entry < impl_->opt.snapshots ? impl_->snap_info[static_cast<size_t>(entry)] : SnapshotInfo{};
}
bool Core::snapshot_save(int slot, int entry, std::string* error) {
    if (auto r = impl_->do_snapshot_save(slot, entry); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::resume(int slot, int entry, std::span<const int32_t> history, std::span<const int> pages, bool adopt,
                  std::string* error) {
    if (auto r = impl_->do_resume(slot, entry, history, pages, adopt); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, std::string* error) {
    if (auto r = impl_->run_window(in, mode, out, nullptr); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::row_result(int row, StepResult* out, std::string* error) const {
    if (!impl_->have_logits || row < 0 || row >= impl_->logit_rows)
        return fail_out(Error{std::format("no logits for row {}", row)}, error);
    impl_->read_row(row, out);
    return true;
}

int Core::last_experts(std::string* error) const {
    int n = -1;
    if (auto r = gpu::check(cudaMemcpy(&n, impl_->moe_s.nexp, 4, cudaMemcpyDeviceToHost), "reading nexp"); !r) {
        fail_out(r.error(), error);
        return -1;
    }
    return n;
}

const int32_t* Core::expert_stats() const { return impl_->xstat_host; }

bool Core::read_logits(float* dst, std::string* error) const { return read_logits_row(0, dst, error); }

bool Core::read_logits_row(int row, float* dst, std::string* error) const {
    if (!impl_->have_logits || row < 0 || row >= impl_->logit_rows)
        return fail_out(Error{std::format("no logits for row {}", row)}, error);
    if (auto r = gpu::check(cudaMemcpy(dst, impl_->logits + static_cast<size_t>(row) * kVocab, kVocab * 4,
                                       cudaMemcpyDeviceToHost),
                            "reading logits");
        !r)
        return fail_out(r.error(), error);
    return true;
}

bool Core::minicpm_residuals(std::vector<float>& out, std::string* error) const {
    Impl& m = *impl_;
    if (!m.mc_tap) return fail_out(Error{"the core was opened without debug (MiniCPM residuals need it)"}, error);
    out.resize(static_cast<size_t>(kLayers) * kH);
    // The launch's done word already fired (run_window spin-waits on it), so the taps are complete.
    if (auto r = gpu::check(cudaMemcpy(out.data(), m.mc_tap, out.size() * 4, cudaMemcpyDeviceToHost),
                                       "reading MiniCPM residuals");
        !r)
        return fail_out(r.error(), error);
    return true;
}

bool Core::save_state(int slot, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (slot < 0 || slot >= m.opt.slots) return fail_out(Error{"slot out of range"}, error);
    if (auto f = m.flush(slot); !f) return fail_out(f.error(), error);
    const Impl::SlotState& st = m.slot[slot];
    cudaStream_t s = m.stream.get();
    const size_t gs = static_cast<size_t>(slot) * 30 * gdn::kStateFloats, ts = static_cast<size_t>(slot) * qsa::kTailFloats;
    auto r = gpu::check(cudaMemcpyAsync(m.snap_gdn + gs, m.gdn_state + gs, 30 * gdn::kStateBytes, cudaMemcpyDeviceToDevice, s),
                        "saving the state");
    if (r) r = gpu::check(cudaMemcpyAsync(m.snap_tail + ts, m.tail + ts, qsa::kTailFloats * 4, cudaMemcpyDeviceToDevice, s),
                          "saving the TAIL");
    if (r && m.drafter) r = m.copy_ring(slot, true);
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    m.saved[slot] = {true, st.pos, st.prev1, st.prev2, st.delta, st.media_end};
    return true;
}

bool Core::restore_state(int slot, std::string* error) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.opt.slots || !m.saved[slot].valid) return fail_out(Error{"no saved state for this slot"}, error);
    Impl::SlotState& st = m.slot[slot];
    cudaStream_t s = m.stream.get();
    const size_t gs = static_cast<size_t>(slot) * 30 * gdn::kStateFloats, ts = static_cast<size_t>(slot) * qsa::kTailFloats;
    auto r = gpu::check(cudaMemcpyAsync(m.gdn_state + gs, m.snap_gdn + gs, 30 * gdn::kStateBytes, cudaMemcpyDeviceToDevice, s),
                        "restoring the state");
    if (r) r = gpu::check(cudaMemcpyAsync(m.tail + ts, m.snap_tail + ts, qsa::kTailFloats * 4, cudaMemcpyDeviceToDevice, s),
                          "restoring the TAIL");
    if (r && m.drafter) r = m.copy_ring(slot, false);
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    const Impl::Saved& sv = m.saved[slot];
    st.pos = sv.pos, st.prev1 = sv.prev1, st.prev2 = sv.prev2;   // pages stay: KV is position-addressed
    st.delta = sv.delta, st.media_end = sv.media_end;
    st.pkeep = 0;   // the saved state holds every committed row
    return true;
}

bool Core::fingerprint(int slot, Fingerprint* out, std::string* error) {
    if (auto r = impl_->do_fingerprint(slot, out); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::logits_hash(int row, uint64_t* out, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.have_logits || row < 0 || row >= m.logit_rows) return fail_out(Error{std::format("no logits for row {}", row)}, error);
    cudaStream_t s = m.stream.get();
    unsigned long long h = 0;
    auto r = gpu::check(cudaMemsetAsync(m.hash_acc + 4, 0, 8, s), "hash");
    if (r) r = gpu::check(hash_add(m.logits + static_cast<size_t>(row) * kVocab, kVocab, 0, m.hash_acc + 4, s), "hash");
    if (r) r = gpu::check(cudaMemcpyAsync(&h, m.hash_acc + 4, 8, cudaMemcpyDeviceToHost, s), "hash");
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    *out = h;
    return true;
}

bool Core::draft_q(int slot, DraftQView* out, std::string* error) {
    static_assert(sizeof(DraftQView) == sizeof(kern::DraftQ) && kern::kDraftCand == 16 && kern::kDraftDrafts == kDraftCount);
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.qtab || slot < 0 || slot >= m.opt.slots) return fail_out(Error{"no sampled drafts for this slot"}, error);
    auto r = gpu::check(cudaMemcpy(out, m.qtab + slot, sizeof(DraftQView), cudaMemcpyDeviceToHost), "draft_q");
    if (!r) return fail_out(r.error(), error);
    return true;
}

bool Core::step_debug(int slot, int token, const int* force, StepResult* out, DebugResult* dbg, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.debug) return fail_out(Error{"the core was opened without debug"}, error);
    for (int i = 0; i < kLayers * 8; ++i) m.force_host[i] = force ? force[i] : -1;
    const int32_t t = token;
    const WindowIn wi{slot, std::span<const int32_t>(&t, 1)};
    WindowOut wo[1];
    if (auto r = m.run_window(std::span(&wi, 1), Mode::score, wo, &m.g_debug); !r) return fail_out(r.error(), error);
    if (out) m.read_row(0, out);
    if (!dbg) return true;
    std::vector<float> R(static_cast<size_t>(kLayers) * kW), Y(static_cast<size_t>(kLayers) * kH), wa(kLayers * 4),
        wm(kLayers * 4), idx(kLayers * 8);
    dbg->streams.assign(41ull * kW, 0.f);
    dbg->weights.assign(kLayers * 8, 0.f);
    dbg->h.assign(kH, 0.f);
    auto get = [&](void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, m.stream.get());
    };
    cudaError_t e = cudaSuccess;
    if (e == cudaSuccess) e = get(dbg->streams.data(), m.taps.stream0, kW * 4);
    if (e == cudaSuccess) e = get(R.data(), m.taps.R, R.size() * 4);
    if (e == cudaSuccess) e = get(Y.data(), m.taps.Y, Y.size() * 4);
    if (e == cudaSuccess) e = get(wa.data(), m.taps.w_attn, wa.size() * 4);
    if (e == cudaSuccess) e = get(wm.data(), m.taps.w_mlp, wm.size() * 4);
    if (e == cudaSuccess) e = get(idx.data(), m.taps.idx, idx.size() * 4);
    if (e == cudaSuccess) e = get(dbg->weights.data(), m.taps.wts, dbg->weights.size() * 4);
    if (e == cudaSuccess) e = get(dbg->h.data(), m.taps.h, kH * 4);
    if (e == cudaSuccess) e = cudaStreamSynchronize(m.stream.get());
    if (e != cudaSuccess) return fail_out(Error{std::string("reading the debug taps: ") + cudaGetErrorString(e)}, error);
    // stream after layer l = R + w_mlp * Y (the fold the next read does, bit for bit: fmaf in f32)
    for (int l = 0; l < kLayers; ++l)
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < kH; ++d) {
                const size_t i = static_cast<size_t>(c) * kH + d;
                dbg->streams[(l + 1ull) * kW + i] = std::fmaf(wm[4 * l + c], Y[static_cast<size_t>(l) * kH + d], R[static_cast<size_t>(l) * kW + i]);
            }
    dbg->experts.resize(kLayers * 8);
    std::memcpy(dbg->experts.data(), idx.data(), idx.size() * 4);
    dbg->inject.resize(kLayers * 8);
    for (int l = 0; l < kLayers; ++l)
        for (int c = 0; c < 4; ++c) dbg->inject[8 * l + c] = wa[4 * l + c], dbg->inject[8 * l + 4 + c] = wm[4 * l + c];
    return true;
}

bool Core::profile(int slot, int reps, Profile* out, std::string* error) {
    if (auto r = impl_->do_profile(slot, reps, out); !r) return fail_out(r.error(), error);
    return true;
}

}  // namespace fp4::engine
