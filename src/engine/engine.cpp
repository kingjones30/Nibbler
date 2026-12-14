// engine.cpp - fp4::Engine (src/server/engine_api.h) on the core: one launch thread owns the GPU and runs a Batch
// (batch.h, design A18/D8/A17): up to 8 requests at once, more wait in the queue; prompts are matched against the
// conversation cache and only the rest is read, in chunk parts interleaved with the decode rounds of the others; every
// round decodes all running requests in one window with DFlash 2 / prompt-lookup drafts and the device accept
// (generate.h, A10/A14). Each request talks to its Sink. Cancel is honoured between rounds (A12). The thinking's ends
// (ThinkControl: wrap-up at the budget, close at a loop or an end token, a forced call's opening after </think>) are
// written by the Generator as forced rows of the next round (M8), in the same pass.
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/server/engine_api.h"

namespace fp4 {
namespace {

using Clock = std::chrono::steady_clock;

// Snapshot pool entries (design A17; ~77 MB of pinned host memory each): -1 lets the core choose (32, or 64 with an auto
// KV pool that grew and RAM to spare; core.cpp kSnapAuto*). NIBBLER_SNAPSHOTS overrides it.
constexpr int kDefaultSnapshots = -1;

// NIBBLER_TRACE=<file> (measurement only, off by default): one line per launch-thread iteration, appended to the
// file whenever the batch falls idle, so no round waits for the file. It shows the host time of a round besides
// the GPU's (src/engine/README.md, engine.cpp).
class LoopTrace {
public:
    void open() {
        const char* p = std::getenv("NIBBLER_TRACE");
        if (!p || !*p) return;
        path_ = p;
        on_ = true;
        rows_.reserve(1 << 16);
        origin_ = last_end_ = Clock::now();
    }
    bool on() const { return on_; }
    // The start of an iteration; woke: after waiting for work (the idle time is not counted).
    void top(bool woke) {
        if (!on_) return;
        t0_ = Clock::now();
        if (woke) last_end_ = t0_;
    }
    void before_step(uint64_t rounds) {
        if (!on_) return;
        t1_ = Clock::now();
        rounds0_ = rounds;
        sink_us_ = 0;
        tokens_ = 0;
    }
    void after_step() {
        if (on_) t2_ = Clock::now();
    }
    // One line per finished request, written with the rows (the request's prompt read and rounds, for the M8
    // thinking measurement: a further pass shows as a second request with its re-read tokens).
    void request(const engine::BatchDone& d) {
        if (!on_) return;
        notes_.push_back({rows_.size(), std::format("# request prompt {} cached {} read {} generated {} rounds {} prompt_ms {:.1f} "
                                                    "decode_ms {:.1f} finish {}",
                                                    d.prompt_tokens, d.cached, d.prompt_tokens - d.cached, d.generated,
                                                    d.rounds, d.prompt_ms, d.decode_ms, d.finish)});
    }
    void sink(Clock::time_point since, int tokens) {
        if (!on_) return;
        sink_us_ += us(since, Clock::now());
        tokens_ += tokens;
    }
    void end(const engine::Core& core, const engine::Batch& batch) {
        if (!on_) return;
        const auto t3 = Clock::now();
        const bool decode = batch.rounds() != rounds0_;
        rows_.push_back({us(origin_, t1_) / 1000.0, us(last_end_, t0_), us(t0_, t1_), us(t1_, t2_),
                         decode ? core.last_launch_us() : 0.0, decode ? core.last_wait_us() : 0.0, sink_us_,
                         us(t2_, t3), decode ? batch.last_round_rows() : 0, tokens_});
        last_end_ = t3;
        if (!batch.busy()) dump();
    }

private:
    struct Row {
        double t_ms, between_us, take_us, step_us, launch_us, wait_us, sink_us, publish_us;
        int rows, tokens;
    };
    static double us(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    }
    void dump() {
        if (FILE* f = std::fopen(path_.c_str(), "ab")) {
            // between: from the end of the last iteration to the start of this one; take: new requests into the
            // batch; step: Batch::step, of which launch + wait are the round's graph launch and spin wait (rows 0:
            // no decode round); sink: the Sink::tokens calls inside the step; publish: the status snapshot.
            std::fprintf(f, "# t_ms rows tokens between_us take_us step_us launch_us wait_us sink_us publish_us\n");
            size_t k = 0;
            for (size_t i = 0; i <= rows_.size(); ++i) {
                for (; k < notes_.size() && notes_[k].first <= i; ++k) std::fprintf(f, "%s\n", notes_[k].second.c_str());
                if (i == rows_.size()) break;
                const Row& r = rows_[i];
                std::fprintf(f, "%.3f %d %d %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n", r.t_ms, r.rows, r.tokens,
                             r.between_us, r.take_us, r.step_us, r.launch_us, r.wait_us, r.sink_us, r.publish_us);
            }
            std::fclose(f);
        }
        rows_.clear();
        notes_.clear();
    }

    bool on_ = false;
    std::string path_;
    std::vector<Row> rows_;
    std::vector<std::pair<size_t, std::string>> notes_;   // (rows before it, text)
    Clock::time_point origin_, last_end_, t0_, t1_, t2_;
    uint64_t rounds0_ = 0;
    double sink_us_ = 0;
    int tokens_ = 0;
};

struct Request {
    SlotId id = 0;
    std::vector<int32_t> ids;
    std::vector<engine::MediaInput> media;   // images (RequestSpec::media), checked by submit()
    Sampling sampling;
    int32_t max_tokens = 0;
    std::vector<int32_t> stop_ids;
    int32_t top_logprobs = -1;
    engine::ThinkConfig think;
    Sink* sink = nullptr;
    std::atomic<bool> cancel{false};
    Clock::time_point submitted;
    uint64_t batch_id = 0;
    Finish fin;
};

class RealEngine final : public Engine {
public:
    explicit RealEngine(const Settings& s) : settings_(s) {}
    ~RealEngine() override {
        {
            std::lock_guard lock(mu_);
            quit_ = true;
            for (auto& r : live_) r->cancel = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    Result<void> start() {
        std::promise<std::string> ready;
        auto fut = ready.get_future();
        thread_ = std::thread([this, &ready] { run(ready); });
        std::string err = fut.get();
        if (!err.empty()) {
            if (thread_.joinable()) thread_.join();
            return std::unexpected(Error{err});
        }
        return {};
    }

    Result<SlotId> submit(const RequestSpec& spec, Sink* sink) override {
        if (!sink) return std::unexpected(Error{"no sink"});
        if (spec.ids.empty()) return std::unexpected(Error{"empty prompt"});
        auto r = std::make_shared<Request>();
        r->id = next_id_.fetch_add(1);
        r->ids.assign(spec.ids.begin(), spec.ids.end());
        r->media.reserve(spec.media.size());
        for (const MediaRows& m : spec.media)
            r->media.push_back(engine::MediaInput{engine::MediaSpan{m.cell, m.gh, m.gw}, m.key, m.rows, m.owner});
        if (std::string why; !engine::media_check(r->ids, r->media, &why)) return std::unexpected(Error{why});
        r->sampling = spec.sampling;
        r->max_tokens = spec.max_tokens;
        r->stop_ids.assign(spec.stop_ids.begin(), spec.stop_ids.end());
        r->top_logprobs = std::min(spec.top_logprobs, kMaxTopLogprobs);
        if (think_control_ && spec.think.thinking) {
            engine::ThinkConfig& t = r->think;
            t.thinking = true;
            t.budget = std::max(0, spec.think.budget);
            t.loop_tokens = std::max(0, spec.think.loop_tokens);
            t.wrap.assign(spec.think.wrap.begin(), spec.think.wrap.end());
            t.close.assign(spec.think.close.begin(), spec.think.close.end());
            t.after.assign(spec.think.after.begin(), spec.think.after.end());
        }
        r->sink = sink;
        r->submitted = Clock::now();
        {
            std::lock_guard lock(mu_);
            if (quit_) return std::unexpected(Error{"the engine is stopping"});
            incoming_.push_back(r);
            live_.push_back(r);
        }
        cv_.notify_one();
        return r->id;
    }

    void cancel(SlotId id) override {
        std::lock_guard lock(mu_);
        for (auto& r : live_)
            if (r->id == id) r->cancel = true;
    }

    StatusSnapshot status() const override {
        std::lock_guard lock(snap_mu_);
        return snap_;
    }

    bool think_control() const override { return think_control_; }

private:
    void run(std::promise<std::string>& ready) {
        engine::Core::pin_launch_thread();
        engine::CoreOptions o;
        if (!settings_.model_dir.empty()) o.model_dir = settings_.model_dir;
        if (!settings_.drafter_dir.empty()) o.drafter_dir = settings_.drafter_dir;
        if (!settings_.w4_file.empty()) o.w4_file = settings_.w4_file;
        o.slots = std::clamp(settings_.slots, 1, engine::kMaxWindowSlots);
        o.max_context = std::max(256, settings_.max_context / 256 * 256);
        o.kv_gib = settings_.kv_gib > 0 ? settings_.kv_gib : 0.0;   // 0: auto (core.cpp kKvAuto*)
        o.ngram_ssd = settings_.ngram_ssd;
        o.ngram_cache_mib = settings_.ngram_cache_mib;
        o.ngram_warm = settings_.ngram_warm;
        // stage-2 groups: the gated set (core.h kStageServe) unless NIBBLER_STAGE2 / NIBBLER_STAGE choose
        o.stage2 = (std::getenv("NIBBLER_STAGE2") || std::getenv("NIBBLER_STAGE")) ? -1 : static_cast<int>(engine::kStageServe);
        o.snapshots = kDefaultSnapshots;
        if (const char* e = std::getenv("NIBBLER_SNAPSHOTS")) o.snapshots = std::clamp(std::atoi(e), 0, 4096);
        o.chunk_parts = o.slots > 1;
        o.multi_draft = o.slots > 1;
        std::string err;
        core_ = engine::Core::open(o, &err);
        if (!core_) {
            ready.set_value(err.empty() ? std::string("the engine did not start") : err);
            return;
        }
        n_ctx_ = std::min(core_->max_context(), core_->kv_tokens());
        cache_ = std::make_unique<engine::ConvCache>(*core_);
        batch_ = std::make_unique<engine::Batch>(*core_, cache_.get(), engine::BatchConfig{});
        trace_.open();
        ready.set_value(std::string());
        for (;;) {
            std::vector<std::shared_ptr<Request>> fresh;
            bool woke = false;
            trace_.top(false);
            {
                std::unique_lock lock(mu_);
                if (incoming_.empty() && !batch_->busy()) {
                    lock.unlock();
                    publish();
                    lock.lock();
                    if (quit_ && incoming_.empty()) break;
                    cv_.wait(lock, [&] { return quit_ || !incoming_.empty(); });
                    woke = true;
                }
                fresh.assign(incoming_.begin(), incoming_.end());
                incoming_.clear();
            }
            if (woke) trace_.top(true);
            for (auto& r : fresh) add(r);
            trace_.before_step(batch_->rounds());
            if (batch_->busy()) {
                std::string e;
                if (!batch_->step(&e)) std::fprintf(stderr, "engine: %s\n", e.c_str());
                ++round_;
            }
            trace_.after_step();
            publish();
            trace_.end(*core_, *batch_);
        }
        batch_.reset();
        cache_.reset();
        core_.reset();
    }

    void add(const std::shared_ptr<Request>& r) {
        engine::BatchRequest b;
        b.prompt = r->ids;
        b.media = std::move(r->media);
        engine::GenConfig& cfg = b.cfg;
        cfg.sampling.temperature = r->sampling.temperature, cfg.sampling.top_p = r->sampling.top_p;
        cfg.sampling.min_p = r->sampling.min_p, cfg.sampling.top_k = r->sampling.top_k, cfg.sampling.seed = r->sampling.seed;
        cfg.sampling.presence = r->sampling.pen.presence, cfg.sampling.frequency = r->sampling.pen.frequency;
        cfg.sampling.repetition = r->sampling.pen.repetition, cfg.sampling.last_n = r->sampling.pen.last_n;
        cfg.stop_ids = r->stop_ids;
        cfg.max_tokens = r->max_tokens;
        cfg.n_ctx = n_ctx_;
        cfg.think = r->think;
        // the server samples with speculative sampling (design A14, the user's choice 2026-12-08: about +7 % in think
        // mode, a seed no longer repeats the text); NIBBLER_SPEC=match brings back seed-exact output
        cfg.spec = std::getenv("NIBBLER_SPEC") ? -1 : 1;
        b.want_info = r->top_logprobs >= 0;
        r->fin.prompt_tokens = static_cast<int32_t>(r->ids.size());
        const auto t0 = Clock::now();
        b.cancelled = [r] { return r->cancel.load(std::memory_order_relaxed); };
        b.progress = [r, t0, last = std::make_shared<int>(-1000)](int done, int total, int cached) {
            if (done - *last < 256 && done < total - 1) return;
            *last = done;
            Progress pg{total, cached, done, std::chrono::duration<double, std::milli>(Clock::now() - t0).count()};
            r->sink->progress(pg);
        };
        b.tokens = [this, r](const engine::Round& rd) {
            infos_.clear();
            if (r->top_logprobs >= 0)
                for (size_t j = 0; j < rd.tokens.size(); ++j) {
                    if (!rd.forced.empty() && rd.forced[j]) {   // written by the engine itself: no logprobs
                        infos_.push_back(TokenInfo{});
                        continue;
                    }
                    const engine::StepResult& res = rd.info[j];
                    TokenInfo info;
                    info.logprob = -INFINITY;
                    for (int i = 0; i < engine::kTopK; ++i)
                        if (res.top_id[i] == rd.tokens[j]) info.logprob = res.top_logprob[i];
                    info.n_top = r->top_logprobs;
                    for (int i = 0; i < info.n_top; ++i) info.top_ids[i] = res.top_id[i], info.top_logprobs[i] = res.top_logprob[i];
                    infos_.push_back(info);
                }
            const auto sent = trace_.on() ? Clock::now() : Clock::time_point();
            r->sink->tokens(rd.tokens, infos_);
            const int n = static_cast<int>(rd.tokens.size());
            trace_.sink(sent, n);
            r->fin.predicted_n += n, r->fin.decoded_n += n;
        };
        b.done = [this, r](const engine::BatchDone& d) {
            Finish f = r->fin;
            f.slot = d.slot;
            f.cached_tokens = d.cached;
            f.prompt_ms = std::max(0.0, d.prompt_ms);
            f.predicted_ms = d.decode_ms;
            f.draft_n = static_cast<int32_t>(d.drafts_offered), f.draft_accepted = static_cast<int32_t>(d.drafts_accepted);
            switch (d.finish) {
            case engine::kFinishStop: f.reason = FinishReason::stop; break;
            case engine::kFinishLength: f.reason = FinishReason::length; break;
            case engine::kDoneCancelled: f.reason = FinishReason::cancelled; break;
            default:
                f.reason = FinishReason::error;
                f.error = "the engine failed (see its log)";
                if (!d.error.empty())
                    std::fprintf(stderr, "engine: request %llu: %s\n", static_cast<unsigned long long>(r->id), d.error.c_str());
            }
            if (d.slot < 0) f.clocks = false;
            {
                std::lock_guard lock(mu_);
                std::erase(live_, r);
            }
            std::erase(running_, r);
            trace_.request(d);
            r->sink->done(f);
        };
        r->batch_id = batch_->add(std::move(b));
        running_.push_back(r);
    }

    void publish() {
        StatusSnapshot s;
        s.round = round_;
        s.n_ctx = n_ctx_;
        s.total_slots = batch_ ? batch_->slots() : 0;
        if (core_ && core_->ngram_on()) {
            s.ngram_ssd = true;
            core_->ngram_totals(&s.ngram_pages, &s.ngram_hits, &s.ngram_reads, &s.ngram_us);
        }
        {
            std::lock_guard lock(mu_);
            s.queued = static_cast<int32_t>(incoming_.size()) + (batch_ ? batch_->queued() : 0);
        }
        for (int i = 0; batch_ && i < batch_->slots() && i < kMaxSlots; ++i) {
            const engine::Batch::SlotView v = batch_->view(i);
            if (v.id == 0) continue;
            SlotStatus& st = s.slots[static_cast<size_t>(i)];
            for (const auto& r : running_)
                if (r->batch_id == v.id) st.request = r->id;
            st.state = v.state == engine::Batch::State::decoding ? SlotState::decoding : SlotState::prefill;
            st.prompt_tokens = v.prompt;
            st.prefill_done = v.read;
            st.reused = v.cached;
            st.generated = v.generated;
            st.max_tokens = v.max_tokens;
            st.ctx_used = v.pos;
            st.tok_s = static_cast<float>(v.tok_s);
            st.draft_len = v.tokens_per_round;
            st.drafts_offered = v.drafts_offered, st.drafts_accepted = v.drafts_accepted;
            st.ttft_s = v.ttft_ms >= 0 ? v.ttft_ms / 1000.0 : -1.0;
            st.prompt_ms = v.prompt_ms;
        }
        std::lock_guard lock(snap_mu_);
        snap_ = s;
    }

    Settings settings_;
    // NIBBLER_THINK_CONTROL=0 (measurement only): the server ends the thinking with further passes, as before M8
    const bool think_control_ = [] {
        const char* e = std::getenv("NIBBLER_THINK_CONTROL");
        return !(e && e[0] == '0');
    }();
    LoopTrace trace_;
    std::unique_ptr<engine::Core> core_;
    std::unique_ptr<engine::ConvCache> cache_;
    std::unique_ptr<engine::Batch> batch_;
    int n_ctx_ = 0;
    uint64_t round_ = 0;
    std::vector<TokenInfo> infos_;
    std::vector<std::shared_ptr<Request>> running_;   // in the batch (launch thread only)
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Request>> incoming_;
    std::vector<std::shared_ptr<Request>> live_;      // submitted and not done (cancel)
    bool quit_ = false;
    std::atomic<uint64_t> next_id_{1};
    mutable std::mutex snap_mu_;
    StatusSnapshot snap_;
};

}  // namespace

Result<std::unique_ptr<Engine>> Engine::open(const Settings& s) {
    auto e = std::make_unique<RealEngine>(s);
    if (auto r = e->start(); !r) return std::unexpected(r.error());
    return std::unique_ptr<Engine>(std::move(e));
}

}  // namespace fp4
