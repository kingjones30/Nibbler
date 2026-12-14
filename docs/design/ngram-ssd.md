# PLE n-gram table on the SSD: measurements and design

Step 1 of the n-gram-SSD project: analysis and design only. No engine code
changes here. Numbers below are measured on the 128 GB N1X dev PC with
`tools/ngram/row_stats.py` (numpy only, checkpoint headers only, 54 s wall).

## 1. Measured: what the table costs per token

Corpus: 9,650,450 tokens from 413 real files, read-only (no sampling, no
synthesis): `src/` (195 C++/CUDA files), `docs/` (32, incl. the TSV spec
tables), `surface-ultra-local-ai/app/src/` (159 TypeScript), `.../scripts/`
(27 PowerShell). Tokenized with `tools/ref/tokenizer_ref.py` verbatim (its
`regex` import is bridged by `tools/ngram/_regex_shim.py`, a stdlib-only
`compile`/`escape`/`finditer` that translates `\p{L,M,N}` from
`unicodedata`; the bridge reproduces the reference's own golden checks
exactly: 77/77 texts plus the 200 KB vector, decode exact).

Hash: spec 06 4.1 exactly (multipliers, primes and offsets re-derived from
the 4.0 formulas and asserted against the printed values; the 9-token
worked example of 4.6 reproduces **144/144 rows**). Pages: from the real
file layout parsed out of the safetensors headers of `model-00001..05`
(128 shards found, 160,003,584 bytes each, data starts
4384/4392/4392/4400/3272 as the spec says; row `g` = shard `g // 1250028`,
local row `g % 1250028`, byte `base + 128·local`).

| quantity | measured |
|---|---|
| rows per token | 16.0000 (heads live in disjoint ranges, so always 16 distinct) |
| distinct rows | 7,696,073 (**797,483 per million tokens**) |
| 4 KiB page touches per token | 16.4152 (**16,415 per 1K prompt tokens**) |
| rows crossing a page boundary (2 touches) | 2.59% of row reads |
| distinct pages | 3,793,918 |

Reuse: fraction of reads served by a hot set of N entries (rows: 128 B,
pages: 4 KiB). `in` = optimal static set; `split` = hot set of the first
half of the stream, hits counted on the second half (what a real cache sees
on new text — note it matches `in` within ~1 point, so the hot set
generalises across C++, English, TypeScript and PowerShell).

| N | rows in | rows split | pages in | pages split | bytes as rows | bytes as pages |
|---|---|---|---|---|---|---|
| 64K | 0.8806 | 0.9199 | 0.8811 | 0.8743 | 8 MiB | 0.2 GiB |
| 256K | 0.9106 | 0.9237 | 0.9153 | 0.8828 | 34 MiB | 1.0 GiB |
| 1M | 0.9425 | 0.9335 | 0.9583 | 0.9084 | 134 MiB | 4.0 GiB |
| 4M | 0.9773 | 0.9424 | 1.0000 | 0.9697 | 537 MiB | 16.0 GiB |

Raw output: `tools/ngram/row_stats.json`. Takeaways for the design:

- The unit must be the **page**, not the row: unbuffered reads are 4 KiB
  units, and 16.4 touches/token ≈ 16 rows/token (only +2.6% from spans).
- A 1 GiB page cache (256K pages) serves ~88% of touches; 4 GiB ~91%.
  The remaining ~12% / ~9% is the SSD traffic (next section).
- A row cache alone cannot work with unbuffered I/O; a page cache gives
  both, since rows are assembled out of resident pages on the host.

## 2. How the engine holds the table today

All of the 19.07 GiB table lives in pinned, GPU-mapped host RAM, and the
GPU gathers from it directly:

- Placement: `src/load/plan.cpp:124-125` (`host: n-gram table`, `Where::mapped`),
  shards copied to `k · shard_bytes` i.e. joined in numeric order
  (`plan.cpp:143-151`, check at `core.cpp:1347`).
- Load: unbuffered overlapped 4 MiB reads into a ring of pinned mapped
  buffers, 16 in flight, one conversion kernel per block
  (`src/load/loader.cpp:57-64,88-151`, `src/load/reader.h:18-35`,
  `src/load/reader.cpp:46-62`); mapped regions come from `cudaHostAlloc`
  (`src/gpu/arena.cpp:68-85`), which pins for seconds on a 19 GiB region
  (`loader.cpp:44-55`). Startup accounts ~20.3 GiB of pinned RAM for table
  + embeddings (`src/engine/core.cpp:873-893`).
- Use: `core.cpp:1324-1366` wires `ple_gather` (hash consts copied from the
  checkpoint's three I64 tensors + `weight_scale`, `1342-1345`; `table` =
  the mapped region, `1346-1349`). Per decode window `core.cpp:2276-2286`
  runs `gather_rows` → two `prod` → `mix_rows` right after layer 0's MoE.
  Row ids come from `prow` (`ple::Row{id,prev1,prev2,pos,slot}`), written on
  the host in `fill()` (`core.cpp:2707-2714`, leaves `2726-2735`).
- Kernel: `src/kern/ple/ple.cu:21-54` — hash on device (`39-42`, same 4.1
  rule), `table + g·128` read straight out of mapped RAM (`43`), BF16 pack.
  Ring `[slots][48][8192]` (`core.cpp:57,1001`), no zeroing/undo (spec 06 6).
- Cost today (`src/kern/ple/README.md:73-85`): gather is latency-bound on
  the mapped table — 4.1 µs at 1 row, 15 µs at 8, 55 µs at 32.

Consequence for a 64 GB PC with a 32 GB GPU share (Windows keeps ~32 GB):
the 19 GiB pinned table does not fit next to the dense weights, the KV
state and the snapshots. Everything else about the block stays — only the
source of the 16 rows per token changes.

## 3. Design: read the rows from the SSD

**Principle.** Row numbers are known on the host before layer 1 runs, so
page reads are issued early, collected late, and layer 0 (plus the drafter)
hides them. The GPU keeps reading mapped pinned RAM — but a 64 KiB staging
buffer per window instead of the 19 GiB table. The cache is page-granular.

### 3.1 Where the row numbers are computed

On the host in `fill()` (`core.cpp:2672`), which already derives
`prev1/prev2` per row (`2711-2713`). Extend `ple::Row` (or a side array)
with the 16 row numbers `g[16]` (u64 host hash: 3 mults, 2 XORs, 16 mods
per token — ~100 ns, noise). The device hash in `gather` stays as the
cross-check during development, then the staged kernel skips it.

### 3.2 When reads are issued so they finish before layer 1

- **Decode.** Draft ids are known a full round early: the previous round's
  `draft_round` (`core.cpp:2348-2353`) produces them, `generate.cpp:120-150`
  selects them. Issue page reads for (accepted row + all drafted rows +
  leaves) **when drafts are created**, and re-issue any missing ones in
  `fill()` as a backstop. Collection happens just before the PLE gather
  (`core.cpp:2277-2279`), i.e. after the whole layer 0 — about a millisecond
  of hiding for a ~100 µs read.
- **Prefill / prompt chunks.** All ids are known up front. Issue reads for a
  sliding window of chunk rows ahead of the layer-0 passes over that chunk
  (same pattern as the loader's 16-in-flight ring); collect per sub-chunk
  before its `mix_rows`. At 6,500 tok/s the raw touch rate is only
  ~13 MB/s; the cache (next) removes ~90% of it.

### 3.3 Reads: reuse the loader's pattern

New small `ReadQueue` (`src/load/reader.h:18-35` reused as-is) over files
01..05 (own handles, `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`,
completion port, 4 KiB-aligned). Whole 4 KiB pages go into page-cache
slots; 16–32 reads in flight. Nothing is mapped and no buffered handle to
the same files may stay open (else Windows keeps a second copy — spec 06
7.3).

### 3.4 Cache: 256K pages (1 GiB), 1M pages (4 GiB) if RAM allows

| cache | pinned | serves (split-half) | SSD traffic per decode round | per 1K prompt tokens |
|---|---|---|---|---|
| 256K pages | 1 GiB | 88.3% | 16.4 · 11.7% ≈ **1.9 pages** (~8 KB) | 16,415 · 11.7% ≈ 1,921 pp ≈ 7.9 MB |
| 1M pages | 4 GiB | 90.8% | 16.4 · 9.2% ≈ **1.5 pages** (~6 KB) | ≈ 1,510 pp ≈ 6.2 MB |

Recommendation: **256K-page cache (1 GiB pinned)** as the default — 88%
hit for 1 GiB; the 1M-page (4 GiB) variant is a one-line option for boxes
with headroom. The cache is global (request-independent: split-half ≈
in-sample), so no snapshot/restore is needed; a clock hand per slot is
enough, all on the host thread that already runs `fill()`. Optional
warmup: preload the pages of the top-64K rows (≈ 244 MB, ~0.3 s queued)
for a ~92% row-hit rate from the first token.

### 3.5 Staging buffer the GPU reads, and misses

On a hit (or once the read completes) the host `memcpy`s the 16 rows into
a contiguous per-window staging area: `[rows][16][128]`, 2 KiB per token,
64 KiB for a 32-row window, allocated once from the mapped arena next to
`Control`. The gather kernel changes by ~3 lines (`table + g·128` →
`stage + (j·16+h)·128`; `prow`/`nrows`/graphs untouched). GPU-side
bandwidth is unchanged (still mapped reads at ~242 GB/s); the 4.1 µs
1-row gather stays ~4 µs.

A miss at collect time blocks that window only: spin on the completion
port with a ~2 ms deadline, then fall back to a synchronous unbuffered
4 KiB read of the missing page into a spare slot (always correct, just a
latency spike). Layer 1 never runs without its rows — no silent fallback,
no zero rows.

### 3.6 Cost (assumption, to be measured by the orchestrator)

Assume NVMe 4 KiB random ≈ 100 µs at QD1, ≈ 800 MB/s sustained random at
QD16–32 (this box's real numbers are not measured here).

- **Decode round:** ~2 SSD pages, issued a round early and overlapped with
  the drafter + layer 0 (~1 ms). Typical extra latency **≈ 0–50 µs**
  (tail: one QD1 miss ≈ 100 µs vs today's 4.1 µs gather — a few % of a
  ~18 ms round). The 150 µs K+V products dominate either way.
- **Prefill per 1K tokens:** ~1.9K pages ≈ 7.9 MB (1 GiB cache) ≈ **~10 ms
  at 800 MB/s**, fully overlapped with the chunk's layer-0 passes (which
  take several times that for 1K rows) — ~0 visible; unhidden worst case
  ≈ +6% on a 6,000-tok/s prompt rate.
- **RAM:** −19.07 GiB (table no longer pinned) + 1 GiB (cache) + KiB
  (staging) ≈ **18 GiB freed** — the point of the exercise.

### 3.7 Files that would change (a later step, not this one)

- `src/engine/ngram_cache.{h,cpp}` (new): page cache over files 01..05,
  host hash (spec 06 4.1), issue/collect, warmup, stats.
- `src/engine/core.cpp`: allocate cache + queue + staging at startup;
  issue at draft creation (`~2348-2353`) and in `fill()` (`~2672-2714`);
  collect before the PLE gather (`~2276-2286`); skip `ngram_region` pin.
- `src/kern/ple/ple.h`, `ple.cu`: staged-gather variant (base + stride).
- `src/load/plan.cpp`: mark the 128 shard tensors `skip` when SSD mode is
  on (frees the 19 GiB mapped region; `plan.cpp:143-151`).
- `src/load/reader.{h,cpp}`: reused unchanged (second queue instance).
- Tests: extend `kern_ple_tests` with staged-vs-mapped bit equality;
  `tools/ngram/row_stats.py` (this step) stays as the regression oracle
  for the host hash and the hot-set numbers.

## 4. As built (`--ngram-ssd`), and measured

Off by default; without the switch the table is pinned exactly as before (the loader, plan and kernels take the old
paths). With it:

- `src/load/plan.cpp`: the shards are still checked, but not placed; `loader.cpp` skips the empty region. The RAM
  check no longer counts the 19.1 GiB and counts the page cache instead.
- `src/engine/ngram_ssd.{h,cpp}`: the host hash (spec 06 4.1, the device hash's twin), a 4 KiB page cache with clock
  replacement (a batch never evicts its own pages), and reads by a pool of 32 threads with their own unbuffered
  handles. Measured here: one thread issuing overlapped reads costs ~30-40 us of CPU per 4 KiB read (~25K reads/s),
  so the reads have to be spread over threads (~230-270K reads/s).
- `src/engine/core.cpp`: `fill()` (every window) and `job_fill_chunk()` (every prompt chunk) stage their rows into a
  mapped buffer of their own right before the launch; `ple::Gather::staged` makes the gather read those instead of
  hashing into the table. Same bytes, so the same results.
- Warm start: `--ngram-warm FILE` loads a hot-page list (`tools/ngram/hot_pages.py`, the top 196,608 pages of the
  real-text corpus, 768 MiB) at start: 0.70 s.
- Counters in `/metrics` (`engine.ngram_ssd`): pages, hits, ssd_reads, stage_us.

Tests (`tests/engine/ngram_ssd_tests.cpp`):
- `cpu`: 6,000 real tokens, every staged row byte-identical to the file, cold / warm / with a 64 MiB cache that evicts
  all the time: PASS.
- `gpu --ssd 0|1` + `compare`: a 2,999-token prompt through the prompt chunks, then 64 greedy steps with exact
  logits: the prompt's last logits and all 64 steps' logits are bit-identical, the same 64 tokens: PASS.

Server, `--ctx 32768 --slots 2 --kv-gib 4 --no-vision`, Qwen4 + DFlash 2, 1 GiB cache:

| | pinned | `--ngram-ssd --ngram-warm` |
|---|---|---|
| Windows RAM taken at start | 21.98 GB | 5.83 GB |
| process working set | 23.81 GB | 5.77 GB |
| GPU memory | 29.36 GB | 29.36 GB |
| start | 19.0 s | 12.9 s |
| read ~14K tokens of new C++ (3 runs) | 4,943 / 5,302 / 5,231 tok/s | 4,350 / 4,386 / 3,942 tok/s |
| write 400 tokens of prose (3 runs) | 183.6 / 160.6 / 137.9 tok/s | 157.0 / 142.8 / 124.5 tok/s |

So ~16 GB less Windows RAM for about 15-18% slower prompt reads and roughly 10% slower writing. Decode rounds miss
most: drafted rows of new text find only ~32% of their pages in the cache (prompt reads ~69% with the warm list),
and a round's ~190 reads take ~1-5 ms against a ~20 ms round. Left for later: issue a round's reads while the GPU
runs layer 0 (the gather would wait on a mapped flag), and prefetch the next prompt chunk's pages during the
current chunk.
