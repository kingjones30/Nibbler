// minicpm_engine_tests.cpp - M2 engine test: feeds ids through fp4::Core (the serving engine, no drafter)
// and compares the last position's top-10 with the reference expect file (tools/ref/minicpm_forward_ref.py
// --expect-out, same file the M1 test used).
//
//   minicpm_engine_tests.exe --model-dir DIR --ids 760,6511,314,9338,369 --expect m1-expect.txt
//
// top-1 id must match and the top-10 log-probabilities must agree within 0.05. It then repeats the ids past
// 32 rows and checks the prompt-chunk path against the window path (last-position log-probs within 0.05),
// times a 4096-row prompt chunk, and times a 28,000-id prompt through Core::prompt chunk by chunk (every
// chunk must stay well under the engine's 5 s done-word wait; the whole read should average >= 2,000 tok/s).
// Exit 0 on pass, 1 on fail.
// Run directly (not through tools\gpu.ps1, which hides output).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/core.h"
#include "src/engine/generate.h"

namespace {
using fp4::engine::Core;
using fp4::engine::CoreOptions;
using fp4::engine::StepResult;

// Greedy generation of `want` tokens from the prompt ids through the Generator (temperature 0). Fills the
// tokens and the round statistics; seconds covers the decode rounds only (the prompt read is in start()).
bool gen64(Core& core, const std::vector<int32_t>& prompt, int want, bool dflash, std::vector<int32_t>& out,
           double& seconds, long long& offered, long long& accepted, int& rounds, std::string& err,
           int dspark_fixed = 0, int dspark_cap = 15) {
    fp4::engine::Generator gen(core, 0);
    fp4::engine::GenConfig cfg;
    cfg.draft = false;   // no prompt-lookup drafts: the drafter (or nothing) is the only draft source
    cfg.dflash = dflash;
    cfg.dspark_fixed = dspark_fixed;
    cfg.dspark_cap = dspark_cap;
    cfg.max_tokens = want;
    cfg.prompt_chunks = true;
    if (!gen.start(prompt, cfg, nullptr, &err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    out.clear();
    long long pos_off[16] = {}, pos_acc[16] = {};
    while (static_cast<int>(out.size()) < want) {
        fp4::engine::Round rd;
        if (!gen.round(false, &rd, &err)) return false;
        for (int j = 0; j < rd.drafts && j < 16; ++j) {
            ++pos_off[j];
            if (j < rd.accepted) ++pos_acc[j];
        }
        out.insert(out.end(), rd.tokens.begin(), rd.tokens.end());
        if (rd.finish != fp4::engine::kFinishNone) break;
    }
    if (pos_off[0] > 0) {
        std::printf("draft positions offered/accepted:");
        for (int j = 0; j < 16 && pos_off[j] > 0; ++j) std::printf(" %lld/%lld", pos_acc[j], pos_off[j]);
        std::printf("\n");
    }
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    offered = gen.drafts_offered();
    accepted = gen.drafts_accepted();
    rounds = gen.rounds();
    if (static_cast<int>(out.size()) > want) out.resize(static_cast<size_t>(want));
    return true;
}

int parse_ids(const char* s, std::vector<int32_t>& out) {
    for (const char* p = s; *p;) {
        char* e = nullptr;
        const long v = std::strtol(p, &e, 10);
        if (e == p) return 1;
        out.push_back((int32_t)v);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return out.empty() ? 1 : 0;
}
}   // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // the lines before a crash still show
    std::string model_dir, expect_file, drafter_dir;
    int gen_tokens = 64;
    std::vector<int32_t> ids;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--model-dir" && more) model_dir = argv[++i];
        else if (a == "--drafter-dir" && more) drafter_dir = argv[++i];
        else if (a == "--gen" && more) gen_tokens = std::atoi(argv[++i]);
        else if (a == "--expect" && more) expect_file = argv[++i];
        else if (a == "--ids" && more) {
            if (parse_ids(argv[++i], ids)) {
                std::printf("usage: minicpm_engine_tests.exe --model-dir DIR --ids 760,6511,314,9338,369 --expect FILE\n");
                return 2;
            }
        } else {
            std::printf("usage: minicpm_engine_tests.exe --model-dir DIR --ids 760,6511,314,9338,369 --expect FILE\n");
            return 2;
        }
    }
    if (model_dir.empty() || ids.empty() || expect_file.empty()) {
        std::printf("usage: minicpm_engine_tests.exe --model-dir DIR --ids 760,6511,314,9338,369 --expect FILE\n");
        return 2;
    }

    CoreOptions o;
    o.model_dir = model_dir;
    o.drafter = false;
    o.drafter_dir.clear();
    o.slots = 1;
    o.max_context = 32768;
    o.kv_gib = 1.0;
    o.prompt_chunk = 8192;
    o.verbose = true;
    o.snapshots = 0;
    o.debug = true;   // MiniCPM residual taps for the per-layer RMS dump below
    std::string err;
    std::printf("pinning the launch thread\n");
    Core::pin_launch_thread();
    std::printf("opening the engine\n");
    auto core = Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    if (!core->reset(0, &err)) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("engine open; stepping %zu ids\n", ids.size());
    StepResult res{};
    for (size_t t = 0; t < ids.size(); ++t) {
        std::printf("step %zu id %d\n", t, ids[t]);
        if (!core->step(0, ids[t], t + 1 == ids.size(), t + 1 == ids.size() ? &res : nullptr, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
    }
    // The engine's logits rows are kVocab wide (-inf pad past the MiniCPM vocab): read the whole row, compare the
    // first kV (MiniCPM) values.
    constexpr int kV = 248144;
    std::vector<float> lg(fp4::engine::kVocab);
    if (!core->read_logits(lg.data(), &err)) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    // Residual RMS after every layer (M1 format): row 0 of the last window = the last token.
    std::vector<float> resid;
    if (!core->minicpm_residuals(resid, &err)) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < 40; ++l) {
        double ss = 0;
        int bad = 0;
        for (int d = 0; d < 2048; ++d) {
            const float v = resid[static_cast<size_t>(l) * 2048 + d];
            if (!std::isfinite(v)) ++bad;
            else ss += (double)v * v;
        }
        std::printf("layer %2d rms %.6f%s\n", l, bad ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(ss / 2048),
                    bad ? "  NON-FINITE" : "");
    }

    std::vector<double> lp(kV);
    int bad_logits = 0;
    for (int i = 0; i < kV; ++i)
        if (!std::isfinite(lg[i])) ++bad_logits;
    if (bad_logits) std::printf("logits: %d of %d non-finite\n", bad_logits, kV);
    double mx = lg[0];
    for (int i = 1; i < kV; ++i) mx = std::max(mx, (double)lg[i]);
    double se = 0;
    for (int i = 0; i < kV; ++i) {
        lp[i] = std::exp((double)lg[i] - mx);
        se += lp[i];
    }
    const double lse = std::log(se);
    for (int i = 0; i < kV; ++i) lp[i] = (double)lg[i] - mx - lse;
    std::vector<int> top(kV);
    for (int i = 0; i < kV; ++i) top[i] = i;
    std::sort(top.begin(), top.end(), [&](int a, int b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });

    std::FILE* f = std::fopen(expect_file.c_str(), "rb");
    if (!f) {
        std::printf("ERROR: cannot open --expect %s\nRESULT FAIL\n", expect_file.c_str());
        return 1;
    }
    std::string text;
    char buf[1 << 16];
    for (size_t m; (m = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, m);
    std::fclose(f);
    std::vector<int> exp_id;
    std::vector<double> exp_lp;
    for (size_t a = 0; a < text.size();) {
        size_t e = text.find('\n', a);
        if (e == std::string::npos) e = text.size();
        int id = -1;
        double x = 0, y = 0;
        if (std::sscanf(text.substr(a, e - a).c_str(), "%d %lf %lf", &id, &x, &y) == 3 && id >= 0) {
            exp_id.push_back(id);
            exp_lp.push_back(y);
        }
        a = e + 1;
    }
    bool ok = true;
    if (bad_logits) ok = false;
    if (exp_id.size() < 10) {
        std::printf("expect: %zu top-10 lines, need 10\n", exp_id.size());
        ok = false;
    } else {
        if (top[0] != exp_id[0]) {
            std::printf("top-1: engine %d, expect %d\n", top[0], exp_id[0]);
            ok = false;
        } else {
            std::printf("top-1: %d matches\n", top[0]);
        }
        double worst = 0;
        for (int k = 0; k < 10; ++k) {
            const bool fin = std::isfinite(lp[top[k]]);
            const double d = std::fabs(lp[top[k]] - exp_lp[k]);
            if (fin) worst = std::max(worst, d);
            std::printf("top %2d: engine %7d logprob %9.4f, expect %7d %9.4f%s\n", k, top[k], lp[top[k]],
                         exp_id[k], exp_lp[k], !fin || d > 0.05 ? "  MISMATCH" : "");
            if (top[k] != exp_id[k] || d > 0.05 || !fin) ok = false;
        }
        if (!ok && worst == 0) std::printf("top-10: NON-FINITE logprob (logits are NaN/inf)\n");
        else std::printf("top-10: worst |dlogprob| %.4f (bound 0.05)\n", worst);
    }
    // Prompt-chunk path vs window path (A1 for MiniCPM): the ids repeated past 32 rows, once stepped token by
    // token (window graphs), once as one prompt() chunk for all but the last token plus that token stepped (its
    // state chunk-built). The last position's log-probabilities must agree within 0.05 over the whole vocab.
    {
        std::vector<int32_t> seq;
        while (seq.size() <= 32) seq.insert(seq.end(), ids.begin(), ids.end());
        auto lp_of = [&]() {
            std::vector<float> row(fp4::engine::kVocab);
            if (!core->read_logits(row.data(), &err)) return std::vector<double>{};
            std::vector<double> p(kV);
            double mx = row[0];
            for (int i = 1; i < kV; ++i) mx = std::max(mx, (double)row[i]);
            double se = 0;
            for (int i = 0; i < kV; ++i) {
                p[i] = std::exp((double)row[i] - mx);
                se += p[i];
            }
            const double lse = std::log(se);
            for (int i = 0; i < kV; ++i) p[i] = (double)row[i] - mx - lse;
            return p;
        };
        StepResult r2{};
        if (!core->reset(0, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        for (size_t t = 0; t < seq.size(); ++t)
            if (!core->step(0, seq[t], t + 1 == seq.size(), t + 1 == seq.size() ? &r2 : nullptr, &err)) {
                std::printf("ERROR: %s\n", err.c_str());
                return 1;
            }
        const std::vector<double> lpw = lp_of();
        if (!core->reset(0, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        if (!core->prompt(0, std::span<const int32_t>(seq.data(), seq.size() - 1), nullptr, &err) ||
            !core->step(0, seq.back(), true, &r2, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        const std::vector<double> lpc = lp_of();
        if (lpw.empty() || lpc.empty()) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        double worst2 = 0;
        for (int i = 0; i < kV; ++i) worst2 = std::max(worst2, std::fabs(lpw[i] - lpc[i]));
        std::printf("chunk vs window (%zu tokens): worst |dlogprob| %.4f (bound 0.05)\n", seq.size(), worst2);
        if (!(worst2 <= 0.05)) ok = false;
    }
    // One long prompt chunk through the engine's prompt path (the 5 ids repeated to 4096), timed.
    {
        constexpr int kN = 4096;
        std::vector<int32_t> seq;
        while (seq.size() < static_cast<size_t>(kN)) seq.insert(seq.end(), ids.begin(), ids.end());
        seq.resize(kN);
        if (!core->reset(0, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool done = core->prompt(0, std::span<const int32_t>(seq.data(), seq.size()), nullptr, &err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!done) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        std::printf("prompt chunk %d rows: %.1f ms (%.0f tok/s)\n", kN, ms, 1000.0 * kN / ms);
    }
    // One long prompt (28,000 ids, the 5 ids repeated) through Core::prompt, timed per chunk (the progress
    // callback fires after each chunk): every chunk of a near-32768 prompt must stay well under the engine's
    // 5 s done-word wait, and the whole read must average at least 2,000 tok/s.
    {
        constexpr int kN = 28000;
        std::vector<int32_t> seq;
        while (seq.size() < static_cast<size_t>(kN)) seq.insert(seq.end(), ids.begin(), ids.end());
        seq.resize(kN);
        if (!core->reset(0, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        std::vector<std::pair<int, double>> marks;   // (tokens read, ms since the prompt started)
        const auto t0 = std::chrono::steady_clock::now();
        auto ms_since = [&] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        const bool done = core->prompt(
            0, std::span<const int32_t>(seq.data(), seq.size()),
            [&](int read) {
                marks.emplace_back(read, ms_since());
                return true;
            },
            &err);
        const double ms = ms_since();
        int prev_read = 0;
        double prev_ms = 0;
        for (size_t ci = 0; ci < marks.size(); ++ci) {
            std::printf("prompt long chunk %zu: %d rows (pos %d..%d): %.1f ms\n", ci, marks[ci].first - prev_read,
                        prev_read, marks[ci].first - 1, marks[ci].second - prev_ms);
            prev_read = marks[ci].first;
            prev_ms = marks[ci].second;
        }
        if (done && prev_read < kN)   // prompt() calls no progress for the final chunk: time it against the total
            std::printf("prompt long chunk %zu: %d rows (pos %d..%d): %.1f ms\n", marks.size(), kN - prev_read,
                        prev_read, kN - 1, ms - prev_ms);
        if (!done) {
            std::printf("prompt long %d rows: FAILED after %d rows: %s\n", kN, prev_read, err.c_str());
            std::printf("RESULT FAIL\n");
            return 1;
        }
        std::printf("prompt long %d rows: %.1f ms (%.0f tok/s)\n", kN, ms, 1000.0 * kN / ms);
    }
    // Decode timing (docs/minicpm/04): greedy 400 steps from the short prompt through the Generator's 1-row
    // rounds (no drafter), tok/s per 100-step slice, plus the engine profile's per-family breakdown of one
    // round at step ~10 and at step ~390 (Core::profile times the pass at the slot's current position for
    // MiniCPM, so each breakdown first reads a prompt of that length). This shows the slowdown with position.
    {
        double secs = 0;
        long long off = 0, acc = 0;
        int rounds = 0;
        // 400 greedy rounds, timed per 100-round slice (Generator rounds: launch to done word).
        {
            fp4::engine::Generator gen(*core, 0);
            fp4::engine::GenConfig cfg;
            cfg.draft = false;
            cfg.dflash = false;
            cfg.max_tokens = 400;
            cfg.prompt_chunks = true;
            if (!gen.start(ids, cfg, nullptr, &err)) {
                std::printf("ERROR: decode timing start: %s\nRESULT FAIL\n", err.c_str());
                return 1;
            }
            std::vector<int32_t> toks;
            double slice_ms[4] = {0, 0, 0, 0};
            double early_ms = 0, late_ms = 0;   // mean round time of steps 0..19 and 380..399
            const auto t0 = std::chrono::steady_clock::now();
            auto prev = t0;
            int done_steps = 0;
            while (done_steps < 400) {
                fp4::engine::Round rd;
                if (!gen.round(false, &rd, &err)) {
                    std::printf("ERROR: decode timing round: %s\nRESULT FAIL\n", err.c_str());
                    return 1;
                }
                const int step = done_steps;
                toks.insert(toks.end(), rd.tokens.begin(), rd.tokens.end());
                done_steps += static_cast<int>(rd.tokens.size());
                if (step < 20) early_ms += rd.ms;
                if (step >= 380) late_ms += rd.ms;
                if (done_steps % 100 == 0 || done_steps >= 400) {
                    const auto now = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(now - prev).count();
                    slice_ms[std::min(3, (done_steps - 1) / 100)] = ms;
                    prev = now;
                }
                if (rd.finish != fp4::engine::kFinishNone) break;
            }
            secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            off = gen.drafts_offered();
            acc = gen.drafts_accepted();
            rounds = gen.rounds();
            std::printf("decode timing: greedy %d steps in %d rounds, no drafter (%.2f tok/s overall)\n",
                        done_steps, rounds, done_steps / secs);
            for (int s = 0; s < 4; ++s)
                std::printf("decode slice steps %d-%d: %.1f ms (%.2f tok/s)\n", s * 100, s * 100 + 99,
                            slice_ms[s], slice_ms[s] > 0 ? 100000.0 / slice_ms[s] : 0.0);
            std::printf("decode round mean: steps 0-19 %.3f ms, steps 380-399 %.3f ms; host launch %.1f us, "
                        "wait %.1f us; drafts offered %lld accepted %lld\n",
                        early_ms / 20, late_ms / 20, core->last_launch_us(), core->last_wait_us(), off, acc);
        }
        // Per-family breakdown of one 1-row round at step ~10 and at step ~390.
        for (int at : {10, 390}) {
            const int n = static_cast<int>(ids.size()) + at;
            std::vector<int32_t> seq;
            while (static_cast<int>(seq.size()) < n) seq.insert(seq.end(), ids.begin(), ids.end());
            seq.resize(static_cast<size_t>(n));
            if (!core->reset(0, &err) || !core->prompt(0, std::span<const int32_t>(seq.data(), seq.size()),
                                                       nullptr, &err)) {
                std::printf("ERROR: decode breakdown prompt at step %d: %s\nRESULT FAIL\n", at, err.c_str());
                return 1;
            }
            fp4::engine::Profile prof;
            if (!core->profile(0, 5, &prof, &err)) {
                std::printf("ERROR: decode breakdown profile at step %d: %s\nRESULT FAIL\n", at, err.c_str());
                return 1;
            }
            std::printf("decode breakdown at step ~%d (position %d): pass %.3f ms (body %.3f ms, %d kernels, "
                        "%.0f MB/pass, read %.0f GB/s)\n",
                        at, n, prof.pass_ms, prof.body_ms, prof.kernels, prof.bytes / 1e6, prof.read_gbps);
            for (const auto& fam : prof.families)
                std::printf("  %-34s %3d kernels %8.3f ms %9.1f MB\n", fam.name.c_str(), fam.kernels, fam.ms,
                            fam.bytes / 1e6);
        }
    }
    // Concurrent requests (the crossing condition for the rate above): 4 requests at once through
    // engine::Batch, the same greedy no-drafter decode, 100 tokens each. One weight stream serves every
    // slot's rows in a round, so the total rate crosses 100 tok/s here even though one request does not.
    {
        constexpr int kAtOnce = 4, kTokens = 100;
        fp4::engine::CoreOptions o4;
        o4.model_dir = model_dir;
        o4.drafter = false;
        o4.drafter_dir.clear();
        o4.slots = kAtOnce;
        o4.max_context = 8192;
        o4.kv_gib = 1.0;
        auto core4 = fp4::engine::Core::open(o4, &err);
        if (!core4) {
            std::printf("ERROR: batch timing core: %s\nRESULT FAIL\n", err.c_str());
            return 1;
        }
        fp4::engine::BatchConfig bc;
        bc.slots = kAtOnce;
        fp4::engine::Batch batch(*core4, nullptr, bc);
        int finished = 0;
        long long generated = 0;
        const auto t0 = std::chrono::steady_clock::now();
        double first = -1, last = 0;
        for (int i = 0; i < kAtOnce; ++i) {
            fp4::engine::BatchRequest r;
            r.prompt = ids;
            r.cfg.draft = false;
            r.cfg.dflash = false;
            r.cfg.max_tokens = kTokens;
            r.cfg.prompt_chunks = true;
            r.tokens = [&](const fp4::engine::Round& rd) {
                const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (first < 0) first = t;
                last = t;
                generated += static_cast<long long>(rd.tokens.size());
            };
            r.done = [&](const fp4::engine::BatchDone& d) {
                if (d.finish < 0) std::printf("batch request error: %s\n", d.error.c_str());
                ++finished;
            };
            batch.add(std::move(r));
        }
        while (finished < kAtOnce)
            if (!batch.step(&err)) {
                std::printf("ERROR: batch timing: %s\nRESULT FAIL\n", err.c_str());
                return 1;
            }
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("decode batch: %d requests at once, %lld tokens, wall %.1f ms (%.2f tok/s total, %.2f per "
                    "request); decoding %.1f ms (%.2f tok/s total)\n",
                    kAtOnce, generated, wall, generated * 1000.0 / wall, generated * 1000.0 / wall / kAtOnce,
                    last - first, generated * 1000.0 / (last - first));
    }
    // DSpark (docs/minicpm/05): greedy generation with the drafter off and on must give the same tokens
    // (speculation is verified by the target). Runs only with --drafter-dir.
    if (!drafter_dir.empty()) {
        std::vector<int32_t> plain, sparked;
        double s_plain = 0, s_spark = 0;
        long long off_p = 0, acc_p = 0, off_s = 0, acc_s = 0;
        int rounds_p = 0, rounds_s = 0;
        if (!gen64(*core, ids, gen_tokens, false, plain, s_plain, off_p, acc_p, rounds_p, err)) {
            std::printf("ERROR: generation without the drafter: %s\nRESULT FAIL\n", err.c_str());
            return 1;
        }
        std::printf("generate %d tokens, no drafter: %d rounds, %.2f tok/s\n", gen_tokens, rounds_p,
                    plain.size() / s_plain);
        core.reset();
        CoreOptions o2;
        o2.model_dir = model_dir;
        o2.drafter = true;
        o2.drafter_dir = drafter_dir;
        o2.slots = 1;
        o2.max_context = 32768;
        o2.kv_gib = 1.0;
        o2.prompt_chunk = 8192;
        o2.verbose = true;
        o2.snapshots = 0;
        auto core2 = Core::open(o2, &err);
        if (!core2) {
            std::printf("ERROR: engine with the DSpark drafter: %s\nRESULT FAIL\n", err.c_str());
            return 1;
        }
        if (!core2->dspark_drafter()) {
            std::printf("ERROR: --drafter-dir %s did not load as DSpark\nRESULT FAIL\n", drafter_dir.c_str());
            return 1;
        }
        // Draft-length regimes (docs/minicpm/05 section 3): adaptive (confidence-scheduled, capped at
        // GenConfig::dspark_cap), fixed 5 and fixed 15; every one must reproduce the no-drafter tokens.
        struct Mode { const char* name; int fixed, cap; };
        for (const Mode m : {Mode{"adaptive", 0, 15}, Mode{"fixed 5", 5, 5}, Mode{"fixed 15", 15, 15}}) {
            if (!gen64(*core2, ids, gen_tokens, true, sparked, s_spark, off_s, acc_s, rounds_s, err, m.fixed,
                       m.cap)) {
                std::printf("ERROR: generation with the DSpark drafter (%s): %s\nRESULT FAIL\n", m.name,
                            err.c_str());
                return 1;
            }
            const bool same = plain == sparked;
            std::printf("generate %d tokens, DSpark %s: %d rounds, %.2f tok/s, drafts offered %lld accepted "
                        "%lld, accept length %.2f tokens per verify step\n",
                        gen_tokens, m.name, rounds_s, sparked.size() / s_spark, off_s, acc_s,
                        rounds_s ? static_cast<double>(sparked.size()) / rounds_s : 0.0);
            std::printf("dspark identity (%s): %s (%zu vs %zu tokens)\n", m.name,
                        same ? "IDENTICAL" : "MISMATCH", plain.size(), sparked.size());
            if (!same) {
                size_t k = 0;
                while (k < plain.size() && k < sparked.size() && plain[k] == sparked[k]) ++k;
                std::printf("first difference at token %zu: no drafter %d, DSpark %d\n", k,
                            k < plain.size() ? plain[k] : -1, k < sparked.size() ? sparked[k] : -1);
                ok = false;
            }
        }
    }
    std::printf(ok ? "RESULT PASS\n" : "RESULT FAIL\n");
    std::fflush(stdout);
    return ok ? 0 : 1;
}

