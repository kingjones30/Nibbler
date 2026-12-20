// core.h - the engine's forward pass: the model loaded and placed, slot state (GDN states, KV pages, PLE rings, TAIL,
// token history), and the decode round of design A10/A11 for windows of 1..32 rows: one CUDA graph per window bucket
// (1, 2, 4, 8, 16, 32 rows) with PDL in every kernel (F3), the accept on the device (A14: token match, greedy or
// sampled), the commit of the k kept rows of every slot (GDN replay by the slot's next window, the lazy commit; QSA
// TAIL; KV and PLE ring are position-addressed, A11), the result read after a spin wait on a mapped done word. Standard library only in this header, so runners
// and tests need no CUDA headers; the Engine of src/server/engine_api.h (engine.cpp) is built on it.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/engine/mrope.h"
#include "src/model/paths.h"

namespace fp4::engine {

inline constexpr int kLayers = 40;
inline constexpr int kVocab = 248320;
inline constexpr int kVocabMc = 248144;   // MiniCPM-V 4.7 text backbone (docs/minicpm)
inline constexpr int kTopK = 20;            // candidates per pass from the head (sampler, logprobs)
inline constexpr int kEndOfTurn = 248046;   // <|im_end|>
inline constexpr int kEndOfText = 248044;   // <|endoftext|>

// Windows (design A10): rows of all slots of one round; the graph of the smallest bucket >= rows runs.
inline constexpr int kMaxWindow = 32;
inline constexpr int kMaxWindowSlots = 32;  // slots in one window (design A18; M8: 16, measured to pay over 8; 32 since
                                            // batch-tp: a window of 32 one-row slots, 1 row each, no drafts)
// The drafter block serves up to 16 drafted slots of a window in one draft_round call; its graphs come in tiers of
// 1, 2..4, 5..8 and 9..16 slots (a pass of more than 4 slots runs its products as prod_rows tiles). A window of more
// slots drafts for at most 16 of them (the rows left for drafts are fewer than the slots then).
inline constexpr int kDraftSlotsPerCall = 16;
inline constexpr int kDraftTiers = 4;
inline constexpr int kDraftTier[kDraftTiers] = {1, 4, 8, 16};
inline constexpr int kBucketCount = 6;
inline constexpr int kBuckets[kBucketCount] = {1, 2, 4, 8, 16, 32};
inline constexpr int kMaxStopIds = 16;      // request stop ids the device accept checks (besides the end tokens)

// DFlash 2 (design section 7): drafts per block, positions a block reads back (the ring keeps the last 2,047).
inline constexpr int kDraftCount = 7;
// DSpark for MiniCPM (docs/minicpm/05): drafts per block; WindowOut holds either drafter's drafts.
inline constexpr int kDsparkCount = 15;
inline constexpr int kDraftMax = 15;
inline constexpr int kDraftReach = 2047;
inline constexpr int kDraftAlt = 8;          // the first position's alternatives per drafted slot (WindowOut::alt)

// Prompt chunks (design A16): one graph per bucket; a prompt is read in chunks of at most the largest bucket.
inline constexpr int kChunkBucketCount = 5;
inline constexpr int kChunkBuckets[kChunkBucketCount] = {64, 256, 1024, 4096, 8192};
// A chunk can also run as kChunkParts sub-graphs of kLayers / kChunkParts layers each (design A16 "Interleaving",
// D8): between two parts the host may run a decode round of the other slots. A chunk read in parts holds at most
// kPartChunk rows, so a part (~100 ms at 4,096 rows) delays the other slots' rounds no longer than before the
// 8,192-row bucket; only whole chunks (no other slot decoding) use the larger buckets.
inline constexpr int kChunkParts = 10;
// prompt_k8: reads (a request's uncached rest) shorter than this run NVFP4 chunks (CoreOptions::prompt_k8_min). 4,096:
// the 4K reading test (4,2xx tokens) and longer stay on K8, where it saves 5-8 %; a shorter read loses at most ~10 ms.
inline constexpr int kPromptK8MinDefault = 4096;
inline constexpr int kPartChunk = 4096;

// Stage-2 precision groups (design A6), each switched on or off at start (CoreOptions::stage2). Stage 1 = none.
enum : unsigned {
    kStageGdn = 1,      // GDN in_proj (a, b, qkv, z fused) and out_proj: int8 rows + f32 row scale (K8)
    kStageAttnQ = 2,    // attention q_proj (query + gate rows): K8 (the indexer stays BF16 in every form)
    kStageShared = 4,   // shared expert gate+up and down: K8 in layers 0..19 (src/kern/moe; the gate vector stays BF16)
    kStageHc = 8,       // hyper-connection down/up/inject of the 81 modules: E4M3 + 2^x per 32 (src/kern/hc e4m3.cu)
    kStageHead = 16,    // output head: two int16 planes, screened pass (src/kern/head head2.h)
    kStageAttnK = 32,   // attention k_proj: K8
    kStageAttnV = 64,   // attention v_proj: K8
    kStageAttnO = 128,  // attention o_proj: K8 in layers 3, 7, 23, 27, 31, 35, 39 (11, 15, 19 stay BF16: the gate)
    kStageMoeY = 256,   // the routed experts' outputs y stored as f16 between down product and combine (src/kern/moe)
    kStageKv8 = 512,    // KV pages of the 10 attention layers as int8 codes x a power-of-two scale per 64 values (A19
                        // stage 2, src/kern/qsa qsa.h): 11,680 instead of 21,760 B per token, so ~1.86x the tokens
    kStageMoeA8 = 1024, // routed experts as W4A8 (2026-12-09): x and h as MXFP8, the NVFP4 weights transcoded to E4M3
                        // per 32 values, mma on the 8-bit rate (src/kern/moe README "W4A8"), decode and prompt alike
    kStageDenseA8 = 2048,   // W8A8 (2026-12-09, a modifier of the K8 groups gdn and attn_*): the K8 products of the
                            // GDN in/out_proj and attention q/k/v/o take int8 activation rows with a power-of-two
                            // scale per 32 values (one int8 mma per group, f32 sums in k order: src/kern/prod k8.h
                            // prod8g), in prompt chunks and windows alike. NIBBLER_A8_GROUP=row: one f32 scale per
                            // row and exact int32 sums instead (prod8a8; narrowly fails the gate, KLD 0.0054).
                            // NIBBLER_A8_OUT=0 keeps out_proj / o_proj on K8 (A16 inputs); NIBBLER_A8_SHARED=1 (row
                            // form only) also runs the K8 shared expert (group shared) on int8 activations.
                            // Lossy beyond K8; not in kStageAvailable (NIBBLER_STAGE=2); in kStageServe since
                            // 2026-12-09 (int27: S + D2 + E2 + H4 together pass the gate, tests/gate README).
    kStageDenseW4 = 4096,   // W4 (2026-12-09, a modifier of the K8 groups gdn, attn_q, attn_k, attn_o, shared, and of
                            // the BF16 attn_v, index q/k, o_proj 11/15/19): those matrices stored as NVFP4 instead
                            // (E2M1 codes, an E4M3 scale per 16 values, one f32 scale per matrix: the routed experts'
                            // format), from our own calibrated side file (GPTQ; engine w4_open / convert_w4), run by
                            // K3 (src/kern/prod) on f16 rows in prompt chunks and windows alike: A16, so dense_a8 does
                            // not apply to them. In kStageServe since pr-w4def with the gate's skip list (core.cpp
                            // kW4DefaultSkip); without a valid side file it is switched off (K8 as int29), never RTN.
                            // Since pr-promptk8 (CoreOptions::prompt_k8, default on) prompt chunks run the K8 form
                            // of the matrices that were K8 (kept in place behind the NVFP4 bytes): an A1 exception.
};
// attention q, k, v, o together (the M7 group "attn"); the parts are gated one by one (tests/gate/README.md)
inline constexpr unsigned kStageAttn = kStageAttnQ | kStageAttnK | kStageAttnV | kStageAttnO;
inline constexpr unsigned kStageAvailable = kStageGdn | kStageAttn | kStageShared | kStageHc | kStageHead | kStageMoeY |
                                            kStageKv8 | kStageMoeA8;   // groups converted here
// The groups a Core uses when nothing is chosen: the head only, so the tests that compare against stage-1 golden
// values (ref, golden, drafted copy) keep their exact meaning; the stage-2 runs are measured by the gate (A7).
inline constexpr unsigned kStageDefault = kStageHead;
// The groups the server (RealEngine) uses when nothing is chosen: those that pass the audited gate (forced routing,
// tests/gate/README.md, 2026-12-08), alone and together: gdn, hc, head (M7) and M9's attn_q, attn_k, attn_o (its
// seven layers) and shared (layers 0..19), and moe_y (2026-12-09). attn_v fails (its delta NLL grows with context)
// and stays BF16. Since 2026-12-09 also the 8-bit package dense_a8 (D2) and moe_a8 (H4): +12-14 % prompt speed,
// inside the agreed quality budget (the user's decision). kv8 stays opt-in. Since branch pr-w4def also dense_w4 (the
// calibrated NVFP4 dense matrices, with the default skip list; off when its side file is missing or wrong).
// Desktop app idea (not implemented): toggle these groups and the NIBBLER_* forms from a small UI.
inline constexpr unsigned kStageServe = kStageGdn | kStageHc | kStageHead | kStageAttnQ | kStageAttnK | kStageAttnO |
                                        kStageShared | kStageMoeY | kStageDenseA8 | kStageMoeA8 | kStageDenseW4;
// The groups from the environment: NIBBLER_STAGE2=gdn,attn,shared,hc,head,moe_y,kv8,moe_a8,dense_a8,dense_w4 (a list; attn_q, attn_k, attn_v, attn_o
// for the parts of attn) -> those; NIBBLER_STAGE=2 -> kStageAvailable; NIBBLER_STAGE=1 -> none (stage 1); nothing
// set -> kStageDefault.
unsigned stage2_from_env();
// "stage 1" or "stage 2 (gdn, attn)": what tests print as the form they ran.
std::string stage_name(unsigned groups);

// Score mode (design A7): per position the kScoreTop most likely ids with their log-probabilities.
inline constexpr int kScoreTop = 256;
inline constexpr int kScoreBlock = 256;   // head rows per pass of the score graph (logits scratch 254 MB)

struct ScoreRows {
    std::vector<int32_t> top_id;     // [n][kScoreTop] the largest logits, value desc then id asc
    std::vector<float> top_lp;       // [n][kScoreTop] their log-probabilities (logit - lse, f32)
    std::vector<float> rest;         // [n] probability mass of all other ids (summed directly, not 1 - sum)
    std::vector<float> next_lp;      // [n] log p(tokens[i + 1]); NaN at the last position
    std::vector<float> gather_lp;    // [n][kScoreTop] log p of the given gather ids (empty without them)
    std::vector<float> gather_rest;  // [n] mass of all ids not in the gather row
    std::vector<uint8_t> experts;    // [n][kLayers][8] the routed experts every position used, in rank order
};

struct CoreOptions {
    // The programs take these from a models root (src/model/paths.h); the defaults are this machine's folders.
    std::string model_dir = model::dev_model_dir();
    std::string drafter_dir = model::dev_drafter_dir();
    std::string w4_file = model::dev_w4_file();   // the dense_w4 side file; NIBBLER_W4_FILE overrides it (w4_open)
    int slots = 2;                  // sequences with their own state (GDN 66 MB, PLE ring 1 MB, TAIL 20 KB each)
    int max_context = 131072;       // per slot, multiple of 256
    double kv_gib = 4.0;            // KV page pool shared by the slots (21,760 B per token, kv8 11,680; >= 0.45 GiB);
                                    // 0: auto, 4 GiB plus the free share above the block and a reserve, at most 16
                                    // (kKvAuto* in core.cpp; the server's default)
    bool debug = false;             // also build the debug graph (per-layer taps, forced routing) for ref_match
    bool test_hooks = false;        // save/restore of one slot's state and fingerprints (window identity tests)
    bool head_exact = false;        // stage-2 head: every row runs the full two-plane pass, so whole logits rows are
                                    // exact (identity tests compare them; a screened row holds pass-1 scores there)
    bool drafter = true;            // DFlash 2: load it, taps, ring per slot, ring commits, the drafter block (M5)
    int prompt_chunk = 8192;        // largest prompt chunk (a bucket of kChunkBuckets; 0: no chunk path, M3)
    bool verbose = true;            // start-up lines on stdout
    // M6 (design A17, A18, D8):
    int snapshots = 0;              // entries of the snapshot pool in pinned mapped host memory (~77 MB each);
                                    // -1: auto, 32, or 64 when an auto KV pool grew and the free RAM has room
    bool chunk_parts = false;       // also build the chunk-part graphs (prompt reads interleaved with decode rounds)
    bool multi_draft = false;       // also build the round graphs whose drafter block serves 2..16 slots (the tiers
                                    // up to min(slots, 16); the drafter scratch is sized for that tier)
    // M7 (design A6, A7):
    int stage2 = -1;                // stage-2 groups (kStage*), converted in place at start; -1: stage2_from_env()
    bool score = false;             // build the score graphs (prompt chunks with the head on every row) + 254 MB
    int k8_loop_rows = 64;          // prompt chunks up to this many rows run K8 as 32-row slices, above: tiles
    int gdn_gate = -1;              // GDN out_proj behind the scan (row gate, src/engine README): 1 on, 0 off,
                                    // -1: on unless NIBBLER_GDN_GATE=0. Speed only, the same bits.
    int prompt_k8 = -1;             // with dense_w4: the dense_w4 matrices that were K8 keep their K8 form too, and
                                    // prompt chunks run it (dense_a8, the int8 rate) while windows run NVFP4. 1 on,
                                    // 0 off (A1 exact), -1: on unless NIBBLER_PROMPT_K8=0. NOT bit-identical between
                                    // prompt chunks and windows (a deliberate exception to A1; src/engine README)
    int prompt_k8_min = -1;         // with prompt_k8: a read of fewer tokens than this runs its chunks NVFP4 (the
                                    // windows' bits, as without prompt_k8); K8 pays only on long reads. -1:
                                    // NIBBLER_PROMPT_K8_MIN, else kPromptK8MinDefault; 0: K8 for every read
};

// A conversation's non-positional state saved from a slot (design A17): GDN states + conv history, QSA TAIL, the
// PLE ring, the DFlash 2 ring (cells and tags), position and last two ids. KV cells stay in their pages.
// rope_delta, media_end: the slot's three-axis position state after images (docs/design/vision.md 4): text cells
// sit at cell + rope_delta; a window row's group start must not lie below media_end. Both 0 without media.
struct SnapshotInfo {
    bool valid = false;
    int pos = 0, prev1 = 0, prev2 = 0;
    int rope_delta = 0, media_end = 0;
};

// The image rows of a prompt read (docs/design/vision.md 2, 3): every media span of the slot's sequence, cells from
// 0 in ascending order (also the spans before the read: they decide its positions), and per span its rows in device
// memory, [rows][2048] BF16 in the span's row order (null for a span that no row of the read falls in). The read's
// tokens hold the pad ids (248056 / 248057) at span cells: the rows replace their embeddings; PLE, the n-gram hash,
// the token history and the drafter keep the pad ids. The rows must be complete (no work pending on them) and stay
// until the read is done.
struct MediaPlan {
    std::span<const MediaSpan> spans;
    std::span<const uint16_t* const> rows;
};

// What one pass returns (from the head of that row).
struct StepResult {
    int argmax = -1;                // largest logit, lowest id among equal ones
    float max_logit = 0, lse = 0;
    int top_id[kTopK]{};            // the kTopK largest logits (value desc, id asc)
    float top_logit[kTopK]{};
    float top_logprob[kTopK]{};
};

// What a window does with its rows (design A10, A11).
enum class Mode {
    prompt,     // known tokens: every row kept, no head (the prompt read)
    score,      // known tokens: every row kept, logits and head results for every row (teacher forcing)
    decode,     // row 0 = the anchor, rows 1.. = drafts: head, accept (A14), commit of the k kept rows
};

// Sampling and limits of one slot in a decode window (device accept, kernels.h; same order as sampler.h).
struct DecodeParams {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;   // temperature <= 0: greedy (argmax)
    int32_t top_k = 20;
    uint64_t seed = 0;
    float presence = 0.0f, frequency = 0.0f, repetition = 1.0f;
    int32_t last_n = 64;
    int32_t budget = 1 << 30;                // tokens this round may emit at most (max_tokens, context end), >= 1
    std::span<const int32_t> stop_ids;       // besides kEndOfTurn / kEndOfText; the first kMaxStopIds are used
};

// One slot's part of a window. Rows of a slot sit at its next positions: tokens[0] at position(slot), ...
struct WindowIn {
    int slot = 0;
    std::span<const int32_t> tokens;         // 1 .. kMaxWindow rows; decode: [anchor, d_1, .., d_{W-1}]
    const DecodeParams* decode = nullptr;    // decode mode; null = greedy without limits
    int force_keep = -1;                     // decode mode, tests: keep exactly this many rows (0..W), emit nothing
    bool full_head = false;                  // stage-2 head: the rows need exact lse / logprobs (want_info)
    bool draft = false;                      // decode mode: also run the DFlash 2 block for the slot's new anchor
                                             // -> WindowOut::draft (needs CoreOptions::drafter). The drafted slots
                                             // come first in the window; more than one needs CoreOptions::multi_draft
    std::span<const int32_t> leaves;         // the draft tree (decode, >= 2 rows, no force_keep): up to kMaxLeaves
                                             // other candidates for row 1's position, children of row 0 (README
                                             // "Draft tree"); a window holds at most 2 x min(slots, 16) of them
    int spec = 0;                            // speculative sampling (design A14 "rs", sampled decode slots only):
                                             // kSpecDraw: the drafter block draws this slot's next drafts from its
                                             // distribution q; kSpecAccept: tokens[1..] are the drafts of the slot's
                                             // last kSpecDraw block (a prefix of them), accepted by the rule
};
inline constexpr int kSpecDraw = 1, kSpecAccept = 2;
inline constexpr int kMaxLeaves = 2;

inline constexpr int kFinishNone = 0, kFinishStop = 1, kFinishLength = 2;

struct WindowOut {
    int keep = 0;                            // rows committed: the slot advanced by keep positions
    int emitted = 0;                         // decode: t_0 .. t_{emitted-1} (emitted == keep unless forced)
    int finish = kFinishNone;                // decode: a stop token was emitted (last) or the budget is used up
    int taken = 0;                           // decode with leaves: 1 + the leaf kept after row 0 (keep = 2; token[1]
                                             // is that leaf row's choice), 0: the chain as without leaves
    int32_t token[kMaxWindow]{};
    int32_t choice[kMaxWindow]{};            // decode: the token every row chose (also beyond the cut; leaves after
                                             // the slot's own rows)
    bool drafted = false;                    // WindowIn::draft: drafts for the anchor token[emitted - 1] at the
    int draft_n = 0;                         // drafts written: 7 (DFlash 2) or the DSpark confidence cut (<= 15)
    int32_t draft[kDraftMax]{};              // slot's new position, d_1.., and the walk's share q_j of each
    float draft_q[kDraftMax]{};              // (design A13's calibration input; DSpark: the confidence c_j)
    int32_t alt[kDraftAlt]{};                // drafted: the selector's 2nd and 3rd candidate for d_1, then the walk
    float alt_q[kDraftAlt]{};                // from the 2nd (d_2'..d_7'), with their shares (src/kern/draft README)
    bool has_alt = false;                    // drafted with the DFlash 2 alternatives above (never for DSpark)
};

// The sampled drafts of a slot's last WindowIn::spec kSpecDraw block (tests; src/kern/draft DraftQ): the anchor
// position they were drawn for, the drafts, and per row e the 16 candidate ids with their probability under q_e.
struct DraftQView {
    int pos = 0, on = 0;
    int32_t draft[kDraftCount]{};
    int32_t pad[7]{};
    int32_t id[kDraftCount][16]{};
    float q[kDraftCount][16]{};
    float v[kDraftCount][16]{};              // the row's scores before the sampler
};

// Fingerprint of one slot's committed state (tests): u64 sums of mixed words, order-sensitive by index.
struct Fingerprint {
    uint64_t gdn = 0;      // 30 layers: S and conv history
    uint64_t tail = 0;     // QSA TAIL entries of positions 4 floor(pos/4) .. pos-1 (the others are stale)
    uint64_t kv = 0;       // K, V cells of positions < pos and the group keys of complete groups, 10 layers
    uint64_t ring = 0;     // PLE ring rows of positions pos-9 .. pos-1
    uint64_t draft = 0;    // DFlash 2 ring cells of positions pos-2047 .. pos-1 (0 without the drafter)
    int pos = 0, prev1 = 0, prev2 = 0;
    bool operator==(const Fingerprint&) const = default;
};

// Debug pass output (ref_match): the streams after every layer as forward_ref dumps them, routing and injection.
struct DebugResult {
    std::vector<float> streams;     // [41][8192]: 0 = the four embedding copies, l + 1 = after layer l
    std::vector<int> experts;       // [40][8]
    std::vector<float> weights;     // [40][8]
    std::vector<float> inject;      // [40][2][4]: attention read, MLP read
    std::vector<float> h;           // [2048] final mixer output
};

// GPU time of one pass and of each kernel family alone (graphs of only that family's launches, same buffers).
struct Profile {
    double pass_ms = 0, body_ms = 0;              // with and without the final mixer + head
    struct Family {
        std::string name;
        int kernels = 0;
        double ms = 0;
        double bytes = 0;                         // weight + state bytes the family reads per pass (byte model)
    };
    std::vector<Family> families;
    int kernels = 0;                              // in the full pass graph
    double bytes = 0;                             // byte model of the whole pass
    double read_gbps = 0;                         // best plain read of 1 GiB in the device block: the measured rate
};

class Core {
public:
    // Loads the checkpoint (no drafter), verifies placement, re-lays out the experts, builds the graphs. On failure
    // returns nullptr and sets *error. Call on the thread that will launch (the launch thread).
    static std::unique_ptr<Core> open(const CoreOptions& options, std::string* error);
    ~Core();
    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;

    int slots() const;
    int max_context() const;
    int kv_tokens() const;          // capacity of the KV pool (all slots together)
    // Tokens the slot's sequence holds (its next position).
    int position(int slot) const;
    // The slot's three-axis position state (SnapshotInfo): text cells sit at cell + rope_delta; 0 without media.
    int rope_delta(int slot) const;
    int media_end(int slot) const;
    // Starts an empty sequence in the slot: zero GDN state, KV pages returned to the pool, position 0.
    bool reset(int slot, std::string* error);

    // Prompt chunks (design A16, M3): reads `tokens` at the slot's next positions through the chunk graphs (chunks of
    // at most CoreOptions::prompt_chunk, each in the smallest bucket that holds it), every row kept, no head. Leaves
    // the same state as reading them one by one (GDN, KV, group keys, TAIL, PLE ring, last ids); with the drafter, the
    // ring cells of the last kDraftReach of these positions. progress(tokens read so far) after every chunk; false
    // stops the read (the slot then holds the chunks read so far) and prompt() returns false with an empty error.
    // nv4 (prompt_k8 only): as prompt_start's w4 (-1: by the read's length, prompt_k8_min).
    bool prompt(int slot, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, std::string* error,
                int nv4 = -1);
    bool has_drafter() const;
    bool dspark_drafter() const;   // the drafter is DSpark for MiniCPM (docs/minicpm/05), not DFlash 2
    int leaf_capacity() const;   // leaves (draft tree) one window may hold in all slots together; 0 = no tree
    int prompt_chunk() const;   // 0: no chunk path
    unsigned stage2() const;    // the stage-2 groups in effect (kStage*; unsupported requests are dropped)
    bool prompt_k8() const;     // CoreOptions::prompt_k8 in effect: prompt chunks run K8 where windows run NVFP4
    int prompt_k8_min() const;  // with prompt_k8: reads shorter than this run NVFP4 chunks (0: none)
    // dense_w4 calibration (debug; only with NIBBLER_W4_HESS=<dir> at open, else false): writes the input Hessians
    // the prompt chunks accumulated, <dir>/L<ll>_<what>.f32 ([K][K] f32, the 128 x 128 tiles on and above the
    // diagonal; the lower ones 0) and <dir>/hess.json (layer, what, K, rows per matrix).
    bool hess_dump(std::string* error);

    // Score mode (design A7; needs CoreOptions::score and the chunk path): reads `tokens` like prompt() and returns
    // for every position i the head's distribution over the next token (ScoreRows). gather: empty, or [n][kScoreTop]
    // ids per position (a reference's top ids) whose log-probabilities and outside mass are returned too. The
    // logits are the decode path's bit for bit (same canonical head product, A1).
    bool score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather, ScoreRows* out,
               std::string* error);
    // The same with the routed experts given (forced routing, the gate's precise form, tests/gate/README.md): force =
    // [n][kLayers][8] experts in rank order per position (e.g. a reference's ScoreRows::experts); the weights are the
    // row's own router probabilities of these experts. Empty: free routing (forcing a run's own experts gives its
    // bits again).
    bool score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather, std::span<const uint8_t> force,
               ScoreRows* out, std::string* error, const MediaPlan* media = nullptr);

    // The same prompt read in steps (design A16 "Interleaving", D8; M6), so decode rounds of other slots can run in
    // between. One read at a time. prompt_start copies the tokens and runs nothing; each prompt_run runs either the
    // whole next chunk (parts <= 0, or the chunk-part graphs were not built) or up to `parts` sub-graphs of it, and
    // after the last chunk the DFlash ring commit. *read = tokens of the read whose chunks are complete; *finished
    // when the read is done (the slot then holds the same state as after prompt()). prompt_abort drops a read; a
    // slot left in the middle of a chunk holds a mixed state and must be reset or resumed before it is used again.
    // w4 (prompt_k8 only): 1 the chunks run NVFP4 (as windows), 0 K8, -1 by the read's length (prompt_k8_min). A read
    // cut into pieces (Batch) decides once for the whole rest and passes it to every piece.
    // media: the read's image rows and the sequence's spans (MediaPlan; null: text only). Every piece of a read with
    // images gets the same plan. Without one, a read must not start within 4 cells after an image (its first group
    // start would be an image row: its position comes only from the plan).
    bool prompt_start(int slot, std::span<const int32_t> tokens, std::string* error, int w4 = -1,
                      const MediaPlan* media = nullptr);
    bool prompt_run(int parts, int* read, bool* finished, std::string* error);
    void prompt_abort();
    int prompt_slot() const;    // -1: no read in progress
    bool prompt_mid_chunk() const;

    // KV pages (design A17): pages of the shared pool are reference counted; a slot holds one reference on each page
    // of its page table, and the conversation cache holds references on the pages of idle conversations.
    int kv_free_pages() const;
    std::span<const int> slot_pages(int slot) const;   // page ids for positions 0, 256, ..
    void retain_pages(std::span<const int> pages);
    void release_pages(std::span<const int> pages);
    int page_refs(int page) const;
    std::vector<int> take_pages(int n);   // tests: up to n free pages out of the pool (back with release_pages)

    // Snapshots (design A17) in the pinned host pool of CoreOptions::snapshots entries.
    int snapshot_count() const;
    size_t snapshot_bytes() const;     // one entry
    // Saves the slot's state at its position into `entry` (after the copy finishes).
    bool snapshot_save(int slot, int entry, std::string* error);
    SnapshotInfo snapshot_info(int entry) const;
    // Resumes a conversation in `slot` (any earlier content is dropped): the state of snapshot `entry` at position
    // p = its pos; `history` = the conversation's token ids (at least p; positions < p go into the token history the
    // penalties read); `pages` = the pages holding positions < p (ceil(p / 256)). adopt = true: the caller's
    // references move to the slot; false: the slot takes its own. If the page holding p is not full and someone
    // else holds it too, the slot gets a copy (writes go only to pages the slot alone holds; design A17 "fork").
    bool resume(int slot, int entry, std::span<const int32_t> history, std::span<const int> pages, bool adopt,
                std::string* error);

    // One decode pass of `token` at the slot's next position; the slot advances by one. logits = false skips the
    // final mixer and the head (prompt tokens whose prediction nobody reads). `out` may be null then.
    // (A window of one row: Mode::score or Mode::prompt.)
    bool step(int slot, int token, bool logits, StepResult* out, std::string* error);

    // One round (design A10): the rows of up to kMaxWindowSlots slots, at most kMaxWindow rows in all, in one graph
    // launch. Every slot advances by its out[i].keep. `out` has one entry per `in` entry.
    bool window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, std::string* error);
    // Head results of row `row` of the last window that computed logits (rows in window order).
    bool row_result(int row, StepResult* out, std::string* error) const;
    // GPU-side cost of the last window: the bucket it ran in.
    int last_bucket() const;
    // Distinct routed experts of the last window's last MoE layer (layer 39) - the expert union of one layer.
    int last_experts(std::string* error) const;
    // NIBBLER_TRIM_STATS (measurement): every row's routed experts of the last full round, [40][32][8]; else null.
    const int32_t* expert_stats() const;
    // Host clocks of the last step(): the cudaGraphLaunch call and the spin wait for the done word after it (us).
    double last_launch_us() const;
    double last_wait_us() const;

    // The f32 logits row of the last pass that computed logits (kVocab values); read_logits_row: row `row` of it.
    bool read_logits(float* dst, std::string* error) const;
    bool read_logits_row(int row, float* dst, std::string* error) const;

    // Tests (CoreOptions::test_hooks): one saved copy per slot of its GDN state, TAIL, position and last two ids, put
    // back by restore_state (KV cells and ring rows are position-addressed and need no copy, A11).
    bool save_state(int slot, std::string* error);    bool restore_state(int slot, std::string* error);
    bool fingerprint(int slot, Fingerprint* out, std::string* error);
    // Fingerprint of logits row `row` of the last window with logits.
    bool logits_hash(int row, uint64_t* out, std::string* error);
    // The slot's sampled drafts and their q rows (speculative sampling, WindowIn::spec).
    bool draft_q(int slot, DraftQView* out, std::string* error);

    // MiniCPM tests (CoreOptions::debug): row 0 of the last window's residual stream after every layer
    // ([40][2048] floats, what the M1 test prints as per-layer RMS). Null mc_tap (opened without debug): an error.
    bool minicpm_residuals(std::vector<float>& out, std::string* error) const;
    // ref_match: one pass through the debug graph; `force` = [40][8] experts in rank order or null (free routing).
    bool step_debug(int slot, int token, const int* force, StepResult* out, DebugResult* dbg, std::string* error);

    // Times the pass (best and median of `reps` launches) and each kernel family alone. Uses (and resets) `slot`.
    bool profile(int slot, int reps, Profile* out, std::string* error);

    // Puts the calling thread on an X925 core at THREAD_PRIORITY_HIGHEST (gpu::pin_launch_thread); -1 on failure.
    static int pin_launch_thread();

    std::string startup_report() const;   // device, load time, placement, budget, graph sizes
    double load_seconds() const;

    struct Impl;

private:
    explicit Core(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::engine
