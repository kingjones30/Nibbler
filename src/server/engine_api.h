// engine_api.h - the border between the HTTP server and the engine (design 00-architecture section 14): what a
// request hands the engine, how generated tokens come back (a Sink, called on the launch thread), and the status
// snapshot the status routes read. Lives in src/server until src/engine exists; the engine implements it then.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

#include "src/chat/chat.h"
#include "src/gpu/result.h"

namespace fp4 {

// No exception crosses a component border: errors are fp4::Error of src/gpu/result.h (one sentence for a log or an
// HTTP 500) and Result<T> = std::expected<T, Error>. One definition for the whole program: the engine links fp4_gpu,
// whose Error this is (two different structs of that name broke the linked program, an ODR violation).

// Names one submitted request for its whole life (queued, running, finished): unique per engine, never reused,
// never 0. The slot it runs in is SlotStatus's row index.
using SlotId = uint64_t;

struct Penalties {
    float presence = 0.0f;    // OpenAI presence_penalty
    float frequency = 0.0f;   // OpenAI frequency_penalty
    float repetition = 1.0f;  // llama.cpp repetition_penalty (1 = off)
    int32_t last_n = 64;      // window of earlier tokens the penalties look at
};

// The server always sends a seed: an unseeded request gets one from BCryptGenRandom, shown in /api/monitor (A14).
// temperature 0 = greedy. top_k <= 0: every token.
struct Sampling {
    float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
    int32_t top_k = 20;
    uint64_t seed = 0;
    Penalties pen;
};

inline constexpr int kMaxTopLogprobs = 20;

// Per generated token, only when the request asked for logprobs (RequestSpec::top_logprobs >= 0): the natural
// log-probability of the written token and of the n_top most likely ones (most likely first, ties to the lower id),
// all from the f32 logits row before temperature and penalties (S14, A14).
struct TokenInfo {
    float logprob = 0.0f;
    int32_t n_top = 0;
    std::array<int32_t, kMaxTopLogprobs> top_ids{};
    std::array<float, kMaxTopLogprobs> top_logprobs{};
};

// Added for M4 (2026-12-08), optional for an engine: the ends of the thinking the server would otherwise make with a
// second pass (S14 2.8). Only an engine whose Engine::think_control() is true reads it; the server stops and
// continues the request itself otherwise (src/server/README.md, "Thinking control").
// Ids the engine writes on its own are delivered through Sink::tokens like generated ones (TokenInfo logprob 0,
// n_top 0), count against max_tokens and in Finish::predicted_n, and are read by the model before it goes on.
// "Inside the thinking": from the start (when `thinking`) until a </think> (248069) is written.
struct ThinkControl {
    bool thinking = false;                // the prompt ends inside an open <think>
    int32_t budget = 0;                   // > 0: after this many tokens inside the thinking the engine writes `wrap`
    std::span<const int32_t> wrap;        // the wrap-up; ends with </think>
    std::span<const int32_t> close;       // a bare </think>: written in place of an end token (248046, 248044) the
                                          // model writes inside the thinking (that end token is not delivered), and
                                          // after `loop_tokens` equal tokens in a row inside the thinking
    int32_t loop_tokens = 0;              // > 0: the repeat limit
    std::span<const int32_t> after;       // written right after every </think> (the model's, `wrap`'s or `close`'s):
                                          // the opening of a forced tool call
};

// One image, or one frame group of a video, in the prompt (docs/design/vision.md 5): the tower's rows that replace
// the pad tokens ids[cell .. cell + gh * gw - 1] (all 248056 for an image, all 248057 for a video group), row j at
// merged grid cell (j / gw, j % gw) (row-major, docs/spec/16 4.1). gh, gw: the merged grid (patches / 2 each way).
struct MediaRows {
    int32_t cell = 0;                             // index of the first pad in RequestSpec::ids
    int32_t gh = 0, gw = 0;
    uint64_t key = 0;                             // a hash of the content and its preprocessing: equal keys = equal rows
                                                  // (the conversation cache's identity of these cells)
    const uint16_t* rows = nullptr;               // device memory, [gh * gw][2048] BF16, complete (no work pending)
    std::shared_ptr<const void> owner;            // keeps `rows` alive: the engine holds it until the request is done
};

// What the server hands the engine. The spans need to live only during submit(): the engine copies what it keeps.
struct RequestSpec {
    std::span<const int32_t> ids;                 // the whole prompt (fp4_chat), forced call opening included
    std::span<const chat::Segment> segments;      // its segments (fp4_chat; empty for a raw completion)
    Sampling sampling;
    int32_t max_tokens = 0;                       // > 0: the server has already fitted it into the context
    std::span<const int32_t> stop_ids;            // besides the two end tokens 248046 and 248044, which always stop
    int32_t top_logprobs = -1;                    // < 0: no TokenInfo; 0..20: logprob plus that many alternatives
    ThinkControl think;                           // M4 addition: read only when Engine::think_control() is true
    // Images and video frame groups, ascending cell, not overlapping; empty: text only. With media, every pad in ids
    // must lie in one of them, and the prompt must end at least 4 tokens after the last (the generation prompt always
    // does); submit() refuses a list that breaks these rules.
    std::span<const MediaRows> media;
};

enum class FinishReason : uint8_t {
    stop,       // an end token or a stop id: it was delivered as the last id
    length,     // max_tokens reached, or the context is full
    cancelled,  // cancel(): nothing was delivered after the round the flag was latched in (A12)
    error,      // the engine failed; Finish::error says why
};

// The end of a request with the engine's own clocks (S14 2.13): prompt_ms covers the read of the prompt tokens
// that were not cached; predicted_ms runs from the start of decoding to the end; decoded_n is the engine's own
// count for the rates (equal to predicted_n unless the request was cut).
struct Finish {
    FinishReason reason = FinishReason::stop;
    int32_t slot = -1;              // the row it ran in (for /metrics), -1 if it never got one
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;      // taken from the conversation cache
    int32_t predicted_n = 0;        // ids delivered through tokens()
    int32_t decoded_n = 0;
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    int32_t draft_n = 0, draft_accepted = 0;
    bool clocks = true;             // false: no timings are reported for this request
    const char* error = nullptr;    // FinishReason::error: a static sentence
};

// While the prompt is read: tokens processed so far (the cached part counted in), out of total.
struct Progress {
    int32_t total = 0;
    int32_t cached = 0;
    int32_t processed = 0;
    double ms = 0.0;                // since the read began
};

// One per request, owned by the server. Every call is made on the launch thread and must not block (the server
// copies and wakes its connection thread). Order: progress* (only while the prompt is read), tokens*, done once.
// After done() returns the engine never touches the Sink again.
class Sink {
public:
    virtual void progress(const Progress&) {}
    // ids of one round (1 to 17, A10); info has one entry per id when logprobs were asked, else it is empty.
    virtual void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) = 0;
    virtual void done(Finish why) = 0;

protected:
    ~Sink() = default;
};

enum class SlotState : uint8_t { idle, prefill, decoding };

// One row of the snapshot the launch thread publishes after each round (S14 2.11 /slots).
struct SlotStatus {
    SlotId request = 0;             // 0: idle
    SlotState state = SlotState::idle;
    int32_t prompt_tokens = 0;
    int32_t prefill_done = 0;       // position in the prompt (cached part counted in)
    int32_t reused = 0;             // prompt tokens from the cache
    int32_t generated = 0;
    int32_t max_tokens = 0;
    int32_t ctx_used = 0;
    float tok_s = 0.0f;             // current writing speed
    float draft_len = 0.0f;         // mean tokens per round so far
    int64_t drafts_offered = 0, drafts_accepted = 0;
    double ttft_s = -1.0;           // engine clock from submit to the first token, < 0 before it
    double prompt_ms = -1.0;        // < 0 while the prompt is read
};

inline constexpr int kMaxSlots = 64;

// A copy, cheap enough to take for every status request (about 5 KB, no allocation).
struct StatusSnapshot {
    uint64_t round = 0;             // rounds run since start
    int32_t n_ctx = 0;
    int32_t total_slots = 0;        // rows of `slots` that are in use
    int32_t queued = 0;             // submitted requests waiting for a slot
    std::array<SlotStatus, kMaxSlots> slots{};
    // --ngram-ssd (all 0 without it): 4 KiB table pages requested, served from the page cache, read from the SSD,
    // and the host microseconds spent staging rows, since start
    bool ngram_ssd = false;
    uint64_t ngram_pages = 0, ngram_hits = 0, ngram_reads = 0, ngram_us = 0;
};

struct Settings {
    std::string model_dir;          // the checkpoint folder
    std::string drafter_dir;        // the DFlash 2 drafter folder
    std::string w4_file;            // the dense_w4 side file (NIBBLER_W4_FILE overrides it); empty: the engine's default
    int32_t max_context = 524288;
    int32_t slots = 8;
    double kv_gib = 0;              // the KV pool (the conversation cache) in GiB; 0: auto, from the free GPU share
    bool ngram_ssd = false;         // the PLE n-gram table stays on the SSD (engine::CoreOptions::ngram_ssd)
    int32_t ngram_cache_mib = 1024; // its page cache
    std::string ngram_warm;         // its hot-page list (empty: starts cold)
};

class Engine {
public:
    virtual ~Engine() = default;

    // Loads, verifies placement, builds graphs (src/engine; not linked into the server yet).
    static Result<std::unique_ptr<Engine>> open(const Settings&);

    // Any thread. Queued for the launch thread; the sink must live until its done() has returned.
    virtual Result<SlotId> submit(const RequestSpec&, Sink*) = 0;
    // Any thread, any time, also after done(): sets the request's cancel flag (A12). Unknown ids are ignored.
    virtual void cancel(SlotId) = 0;
    // Any thread: a copy of the snapshot the launch thread published last.
    virtual StatusSnapshot status() const = 0;
    // M4 addition: true if submit() honours RequestSpec::think. The default keeps every engine working: the server
    // then ends the thinking itself with a second pass, which the conversation cache (A17) makes cheap.
    virtual bool think_control() const { return false; }
};

}  // namespace fp4
