// ngram_ssd.cpp - the host side of --ngram-ssd (see ngram_ssd.h and docs/design/ngram-ssd.md).
#include "src/engine/ngram_ssd.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <chrono>
#include <cstring>
#include <format>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/load/reader.h"
#include "src/model/model.h"

namespace fp4::engine {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kPageShift = 12, kPageBytes = 4096, kRowBytes = 128, kHeads = 16;
constexpr int kStageRow = kHeads * kRowBytes;   // 2048: one token's 16 rows in the staging buffer
constexpr int kReaders = 32;                    // reader threads (reads in flight at once)
constexpr int kQueueDepth = 64;                 // overlapped reads in flight from the calling thread
// Batches up to this many misses are read by the calling thread (overlapped, no thread to wake: a decode round);
// larger ones by the reader pool (a prompt chunk). NGRAM_POOL_FROM overrides it (tests).
constexpr size_t kPoolFrom = 512;
constexpr int kMaxPagesPerRow = 2 * kHeads;     // a row may straddle two pages

uint64_t page_key(int file, uint64_t page) { return (static_cast<uint64_t>(file) << 48) | page; }

}  // namespace

// The 16 row numbers of one token (spec 06 4.1): heads 0-7 hash (id, prev1), heads 8-15 (id, prev1, prev2), where
// prev2 is EOS when prev1 is EOS. Same arithmetic as the device hash in src/kern/ple/ple.cu.
void ngram_rows(const ple::Consts& c, int32_t id, int32_t prev1, int32_t prev2, uint64_t g[16]) {
    const uint64_t x0 = static_cast<uint32_t>(id), c1 = static_cast<uint32_t>(prev1);
    const uint64_t c2 = prev1 == ple::kEos ? static_cast<uint64_t>(ple::kEos) : static_cast<uint32_t>(prev2);
    const uint64_t mixed2 = (x0 * c.m[0]) ^ (c1 * c.m[1]);
    const uint64_t mixed3 = mixed2 ^ (c2 * c.m[2]);
    for (int h = 0; h < 8; ++h) g[h] = mixed2 % c.P[h] + c.O[h];
    for (int h = 8; h < 16; ++h) g[h] = mixed3 % c.P[h] + c.O[h];
}

struct NgramSsd::Impl {
    ple::Consts c{};
    int shards = 0;
    uint64_t rows_per_shard = 0;
    std::vector<int> shard_file;        // file index per shard
    std::vector<uint64_t> shard_base;   // absolute file offset of the shard's row 0
    std::vector<std::filesystem::path> paths;
    std::vector<int> qfile_of;          // the index's file -> file index here (-1: holds no shard)

    // The page cache: one 4 KiB slot per page, clock replacement. A slot used by the batch being assembled
    // (epoch == the batch's) is never a victim, so a batch never evicts its own pages.
    struct Slot {
        uint64_t key = ~0ull;   // page_key, ~0: empty
        uint32_t epoch = 0;
        bool clock = false;
    };
    std::vector<Slot> slots;
    uint8_t* bufs = nullptr;   // [slots][4096], 4 KiB aligned (unbuffered reads land here directly)
    size_t hand = 0;
    uint32_t epoch = 0;
    std::unordered_map<uint64_t, int> where;   // page_key -> slot

    // The readers: unbuffered synchronous reads from a pool of threads, each with its own handles (Windows
    // serializes synchronous I/O on one file object; one thread issuing overlapped reads reached ~25K reads/s
    // here, the SSD gives ~260K/s with 32+ reads at once). The calling thread reads too.
    struct Miss {
        int slot, file;
        uint64_t page;
    };
    std::vector<Miss> misses;
    std::vector<std::vector<HANDLE>> handles;   // [reader][file]; the last reader is the calling thread
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable wake, finished;
    uint64_t gen = 0;
    size_t left = 0;   // readers that finished the current generation (the batch waits for all of them)
    bool stop = false;
    std::atomic<size_t> next{0}, done{0};
    std::atomic<uint32_t> error{0};
    std::unique_ptr<load::ReadQueue> queue;    // the calling thread's overlapped reads
    size_t pool_from = kPoolFrom;

    NgramSsdTotals t{};

    ~Impl() {
        {
            std::lock_guard lock(mu);
            stop = true;
        }
        wake.notify_all();
        for (std::thread& th : threads) th.join();
        queue.reset();   // cancels and drains its reads before bufs goes
        for (auto& hs : handles)
            for (HANDLE h : hs) CloseHandle(h);
        if (bufs) _aligned_free(bufs);
    }

    // Reads misses[next++] until none are left.
    void read_misses(size_t reader) {
        const size_t n = misses.size();
        for (size_t k; (k = next.fetch_add(1)) < n;) {
            const Miss& m = misses[k];
            OVERLAPPED ov{};
            const uint64_t off = m.page << kPageShift;
            ov.Offset = static_cast<DWORD>(off);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD got = 0;
            if (!ReadFile(handles[reader][static_cast<size_t>(m.file)], bufs + static_cast<size_t>(m.slot) * kPageBytes,
                          kPageBytes, &got, &ov) || got != kPageBytes) {
                const DWORD e = GetLastError();
                uint32_t none = 0;
                error.compare_exchange_strong(none, e ? e : 0xFFFFFFFFu);
            }
            done.fetch_add(1);
        }
    }

    void worker(size_t reader) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock lock(mu);
                wake.wait(lock, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
            }
            read_misses(reader);
            {
                std::lock_guard lock(mu);
                ++left;
            }
            finished.notify_all();
        }
    }

    // Small batches: overlapped reads from this thread, up to kQueueDepth in flight.
    Result<void> read_queued() {
        size_t sent = 0, landed = 0;
        load::ReadQueue::Done out[kQueueDepth];
        while (landed < misses.size()) {
            while (sent < misses.size() && queue->in_flight() < kQueueDepth) {
                const Miss& x = misses[sent];
                uint32_t tag = 0;   // a free tag: the queue's own check refuses a busy one
                for (; tag < kQueueDepth; ++tag)
                    if (tag_busy[tag] == 0) break;
                FP4_TRY(queue->submit(static_cast<uint32_t>(x.file), x.page << kPageShift, kPageBytes,
                                      bufs + static_cast<size_t>(x.slot) * kPageBytes, tag));
                tag_busy[tag] = 1;
                ++sent;
            }
            auto got = queue->wait(out);
            if (!got) return std::unexpected(got.error());
            for (size_t i = 0; i < *got; ++i) {
                tag_busy[out[i].tag] = 0;
                if (out[i].error || out[i].bytes != kPageBytes)
                    return fail("ngram-ssd: a table page read failed (error {}, {} bytes)", out[i].error, out[i].bytes);
            }
            landed += *got;
        }
        return {};
    }
    uint8_t tag_busy[kQueueDepth]{};

    // Reads every miss of the batch and returns when all have landed.
    Result<void> read_all() {
        if (misses.empty()) return {};
        if (misses.size() < pool_from) return read_queued();
        next = 0, done = 0, error = 0;
        const bool pool = misses.size() > 1;
        if (pool) {
            {
                std::lock_guard lock(mu);
                left = 0;
                ++gen;
            }
            wake.notify_all();
        }
        read_misses(handles.size() - 1);
        if (pool) {   // every reader has left this generation before the list changes again
            std::unique_lock lock(mu);
            finished.wait(lock, [&] { return left == threads.size(); });
        }
        if (done.load() != misses.size()) return fail("ngram-ssd: {} of {} page reads done", done.load(), misses.size());
        if (const uint32_t e = error.load()) return fail("ngram-ssd: a table page read failed ({})", e);
        return {};
    }

    // A slot for a new page: empty, or not referenced lately and not used by this batch.
    int victim() {
        const size_t n = slots.size();
        for (size_t i = 0; i < 2 * n + 1; ++i) {
            const size_t at = hand;
            hand = hand + 1 == n ? 0 : hand + 1;
            Slot& s = slots[at];
            if (s.key == ~0ull) return static_cast<int>(at);
            if (s.epoch == epoch) continue;
            if (s.clock) {
                s.clock = false;
                continue;
            }
            return static_cast<int>(at);
        }
        return -1;
    }

    // The page's slot: a hit, or a new slot whose read is added to the batch's misses.
    Result<int> want(int file, uint64_t page, NgramSsdTotals& d) {
        ++d.last_requested;
        const uint64_t key = page_key(file, page);
        if (auto it = where.find(key); it != where.end()) {
            Slot& s = slots[static_cast<size_t>(it->second)];
            s.epoch = epoch;
            s.clock = true;
            ++d.last_hit;
            return it->second;
        }
        const int v = victim();
        if (v < 0) return fail("ngram-ssd: the page cache is too small for one batch");
        Slot& s = slots[static_cast<size_t>(v)];
        if (s.key != ~0ull) where.erase(s.key);
        s = Slot{key, epoch, true};
        where[key] = v;
        misses.push_back({v, file, page});
        ++d.last_reads;
        return v;
    }
};

NgramSsd::~NgramSsd() = default;

Result<int> NgramSsd::warm(const std::filesystem::path& list) {
    Impl& m = *impl_;
    std::FILE* f = _wfopen(list.c_str(), L"rb");
    if (!f) return fail("ngram-ssd: cannot read the hot-page list {}", list.string());
    std::vector<uint64_t> keys(m.slots.size() * 3 / 4);
    keys.resize(std::fread(keys.data(), 8, keys.size(), f));
    std::fclose(f);
    NgramSsdTotals d{};
    ++m.epoch;
    m.misses.clear();
    for (uint64_t k : keys) {
        const size_t fi = static_cast<size_t>(k >> 48);
        if (fi >= m.qfile_of.size() || m.qfile_of[fi] < 0) return fail("ngram-ssd: {} is not a hot-page list of this checkpoint", list.string());
        auto s = m.want(m.qfile_of[fi], k & ((1ull << 48) - 1), d);
        if (!s) return std::unexpected(s.error());
    }
    if (auto r = m.read_all(); !r) return std::unexpected(r.error());
    const int n = static_cast<int>(m.misses.size());
    m.misses.clear();
    return n;
}

int NgramSsd::pages() const { return static_cast<int>(impl_->slots.size()); }

void NgramSsd::totals(NgramSsdTotals* out) const { *out = impl_->t; }

Result<std::unique_ptr<NgramSsd>> NgramSsd::open(const model::TensorIndex& idx, const model::TextConfig& cfg,
                                                const ple::Consts& c, int cache_mib) {
    if (cache_mib < 64 || cache_mib > 65536) return fail("--ngram-cache-mib must be 64..65536, not {}", cache_mib);
    std::unique_ptr<NgramSsd> s(new NgramSsd());
    s->impl_ = std::make_unique<Impl>();
    Impl& m = *s->impl_;
    m.c = c;
    m.shards = cfg.split_ngram_parts;
    if (m.shards <= 0) return fail("ngram-ssd: the config has no n-gram shards");
    // The shard tensors by the number in their name (joined in numeric order, spec 06 3).
    std::vector<const model::TensorInfo*> shard(static_cast<size_t>(m.shards), nullptr);
    const std::string pre = std::format("model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_", cfg.ple_layer);
    for (const model::TensorInfo& t : idx.tensors()) {
        if (t.name.size() <= pre.size() + 7 || t.name.compare(0, pre.size(), pre) != 0 ||
            t.name.compare(t.name.size() - 7, 7, ".weight") != 0)
            continue;
        const std::string num = t.name.substr(pre.size(), t.name.size() - pre.size() - 7);
        if (num.empty() || num.size() > 4 || !std::all_of(num.begin(), num.end(), [](char ch) { return ch >= '0' && ch <= '9'; }))
            return fail("ngram-ssd: unexpected tensor {}", t.name);
        const int k = std::stoi(num);
        if (k >= m.shards || shard[static_cast<size_t>(k)]) return fail("ngram-ssd: unexpected tensor {}", t.name);
        shard[static_cast<size_t>(k)] = &t;
    }
    for (int k = 0; k < m.shards; ++k) {
        const model::TensorInfo* t = shard[static_cast<size_t>(k)];
        if (!t) return fail("ngram-ssd: shard {} missing", k);
        if (t->dtype != model::DType::f8_e4m3 || t->bytes % kRowBytes || t->bytes != shard[0]->bytes)
            return fail("ngram-ssd: shard {} is {} {} (E4M3, all shards the same size)", k, model::dtype_name(t->dtype), t->shape_text());
    }
    m.rows_per_shard = shard[0]->bytes / kRowBytes;
    if (m.rows_per_shard * static_cast<uint64_t>(m.shards) != ple::kTableRows)
        return fail("ngram-ssd: {} rows, the kernels expect {}", m.rows_per_shard * m.shards, ple::kTableRows);
    std::vector<int> qfile(idx.files().size(), -1);
    m.shard_file.resize(static_cast<size_t>(m.shards));
    m.shard_base.resize(static_cast<size_t>(m.shards));
    for (int k = 0; k < m.shards; ++k) {
        const model::TensorInfo* t = shard[static_cast<size_t>(k)];
        if (qfile[t->file] < 0) {
            qfile[t->file] = static_cast<int>(m.paths.size());
            m.paths.push_back(idx.files()[t->file]);
        }
        m.shard_file[static_cast<size_t>(k)] = qfile[t->file];
        m.shard_base[static_cast<size_t>(k)] = t->offset;
    }
    m.qfile_of = qfile;
    m.handles.resize(kReaders + 1);
    for (auto& hs : m.handles)
        for (const auto& p : m.paths) {
            HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING |
                                   FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h == INVALID_HANDLE_VALUE) return fail("ngram-ssd: cannot open {} unbuffered ({})", p.string(), GetLastError());
            hs.push_back(h);
        }
    const size_t nslots = static_cast<size_t>(cache_mib) * (1u << 20) / kPageBytes;
    m.slots.assign(nslots, Impl::Slot{});
    m.where.reserve(nslots);
    m.bufs = static_cast<uint8_t*>(_aligned_malloc(nslots * kPageBytes, kPageBytes));
    if (!m.bufs) return fail("ngram-ssd: cannot allocate {} MiB of page cache", cache_mib);
    // Commit the cache now: a fresh page faults on its first read (~1 s per GiB here), which would land on the first prompt.
    std::memset(m.bufs, 0, nslots * kPageBytes);
    auto q = load::ReadQueue::open(m.paths, kQueueDepth);
    if (!q) return std::unexpected(q.error());
    m.queue = std::move(*q);
    if (const char* e = std::getenv("NGRAM_POOL_FROM")) m.pool_from = static_cast<size_t>(std::max(1, std::atoi(e)));
    for (size_t r = 0; r < kReaders; ++r) m.threads.emplace_back([&m, r] { m.worker(r); });
    return s;
}

Result<void> NgramSsd::prepare(const ple::Row* rows, int n, uint8_t* staging) {
    Impl& m = *impl_;
    if (n < 0) return fail("ngram-ssd: {} rows", n);
    NgramSsdTotals d{};
    const auto t0 = Clock::now();
    // Batches small enough that their pages always fit the cache next to the reads in flight.
    const int batch = static_cast<int>(std::max<size_t>(1, m.slots.size() / kMaxPagesPerRow / 2));
    struct Part {
        int slot, in_page, dst, len;
    };
    std::vector<Part> parts;
    parts.reserve(static_cast<size_t>(std::min(n, batch)) * kHeads + 64);
    uint64_t g[kHeads];
    for (int j0 = 0; j0 < n; j0 += batch) {
        const int j1 = std::min(n, j0 + batch);
        ++m.epoch;
        parts.clear();
        m.misses.clear();
        // 1. Every page the batch needs: hits are marked, misses listed.
        for (int j = j0; j < j1; ++j) {
            ngram_rows(m.c, rows[j].id, rows[j].prev1, rows[j].prev2, g);
            for (int h = 0; h < kHeads; ++h) {
                const uint64_t sh = g[h] / m.rows_per_shard;
                if (sh >= static_cast<uint64_t>(m.shards)) return fail("ngram-ssd: row {} out of range", g[h]);
                const uint64_t off = m.shard_base[sh] + (g[h] % m.rows_per_shard) * kRowBytes;
                const int qf = m.shard_file[sh];
                const int in = static_cast<int>(off & (kPageBytes - 1));
                const int first = std::min(kRowBytes, kPageBytes - in);
                const int dst = j * kStageRow + h * kRowBytes;
                auto s0 = m.want(qf, off >> kPageShift, d);
                if (!s0) return std::unexpected(s0.error());
                parts.push_back({*s0, in, dst, first});
                if (first < kRowBytes) {
                    auto s1 = m.want(qf, (off >> kPageShift) + 1, d);
                    if (!s1) return std::unexpected(s1.error());
                    parts.push_back({*s1, 0, dst + first, kRowBytes - first});
                }
            }
        }
        // 2. Read the misses: layer 1 never runs without its rows.
        if (auto r = m.read_all(); !r) {
            for (const Impl::Miss& x : m.misses) {   // their slots hold no page
                m.where.erase(m.slots[static_cast<size_t>(x.slot)].key);
                m.slots[static_cast<size_t>(x.slot)] = Impl::Slot{};
            }
            m.misses.clear();
            return std::unexpected(r.error());
        }
        m.misses.clear();
        // 3. Assemble the batch's rows.
        for (const Part& p : parts)
            std::memcpy(staging + p.dst, m.bufs + static_cast<size_t>(p.slot) * kPageBytes + p.in_page, static_cast<size_t>(p.len));
    }
    d.last_wait_us = static_cast<uint64_t>(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    m.t.pages_requested += d.last_requested;
    m.t.pages_hit += d.last_hit;
    m.t.ssd_reads += d.last_reads;
    m.t.wait_us += d.last_wait_us;
    m.t.last_requested = d.last_requested;
    m.t.last_hit = d.last_hit;
    m.t.last_reads = d.last_reads;
    m.t.last_wait_us = d.last_wait_us;
    return {};
}

}  // namespace fp4::engine
