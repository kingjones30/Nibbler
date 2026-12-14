"""Row statistics for the PLE n-gram table (docs/spec/06-ple-ngram.md, section 4.1).

Computes the 16 row numbers per token exactly as the spec defines them
(hash of the token with its two predecessors, the stored multipliers and
primes, the EOS cut rule), over a real-text corpus (>= 2M tokens, tokenized
with tools/ref/tokenizer_ref.py), and reports:

  - rows per token, distinct rows (total and per million tokens)
  - distinct 4 KiB file pages touched, from the table's real file layout
    (which shard and offset each row lives at, from the checkpoint's
    safetensors headers -- headers only, the 19 GiB table is never read)
  - the reuse curve: fraction of row reads (and page touches) that hit a
    cache holding the N hottest rows (pages), for N = 64K/256K/1M/4M,
    both in-sample (optimal static set) and split-half (first-half hot
    set measured on the second half, i.e. what a real cache would see)

Run ONLY as:
  /c/Users/you/src/nibbler-ref/.venv/Scripts/python.exe -I tools/ngram/row_stats.py
"""

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _regex_shim as _shim  # noqa: E402

sys.modules["regex"] = _shim
sys.path.insert(0, "C:/Users/you/src/nibbler-ngram/tools/ref")
import tokenizer_ref  # noqa: E402

# ---------------------------------------------------------------- constants (spec 06 4.0)

EOS = 248044
N_HEADS = 16
TABLE_ROWS = 160003584
ROWS_PER_SHARD = 1250028
N_SHARDS = 128
USED_ROWS = 160003086
ROW_BYTES = 128
PAGE = 4096

CKPT = Path(
    "C:/Users/you/AppData/Local/Nibbler/models/qwen4-nvfp4"
)
CORPUS_ROOTS = [
    Path("C:/Users/you/src/nibbler-ngram/src"),
    Path("C:/Users/you/src/nibbler-ngram/docs"),
    Path("C:/Users/you/src/surface-ultra-local-ai/app/src"),
    Path("C:/Users/you/src/surface-ultra-local-ai/scripts"),
]
CACHE_NS = (65536, 262144, 1048576, 4194304)

# the 16 head sizes, spec 06 4.0 (asserted below against a fresh sieve)
SPEC_P = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
    10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
    10000261, 10000271, 10000303, 10000339,
)
SPEC_M = (23703573157769, 20109073645365, 8052911324071)


def splitmix64(v):
    v = (v + 0x9E3779B97F4A7C15) % 2**64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) % 2**64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) % 2**64
    return v ^ (v >> 31)


def derive_consts():
    bound = (2**63 - 1) // 248320
    half = max(1, bound // 2)
    base = 1234 + 10007 * 0
    m = tuple(
        2 * (splitmix64((base + 0x9E3779B97F4A7C15 * (p + 1)) % 2**64) % half) + 1
        for p in range(3)
    )
    assert m == SPEC_M, m
    # first 16 primes strictly above 9_999_999
    lo, size = 10_000_000, 200_000
    sieve = bytearray(b"\x01") * size
    sieve[0] = sieve[1] = 0
    import math

    for f in range(2, int(math.isqrt(lo + size)) + 1):
        start = max(f * f, ((lo + f - 1) // f) * f)
        sieve[start - lo :: f] = b"\x00" * ((size - 1 - (start - lo)) // f + 1)
    primes = [lo + i for i in range(size) if sieve[i]][:16]
    assert tuple(primes) == SPEC_P, primes
    P = np.array(primes, dtype=np.uint64)
    O = np.zeros(16, dtype=np.uint64)
    O[1:] = np.cumsum(P)[:-1]
    assert O[15] + P[15] == USED_ROWS
    assert USED_ROWS == N_SHARDS * ROWS_PER_SHARD - 498
    return np.array(m, dtype=np.uint64), P, O


# ------------------------------------------------- checkpoint layout (headers only)


def read_layout():
    """Global row g -> (file index 0..4, byte offset in file).

    From the safetensors headers of model-00001..05: the shard tensors'
    data_offsets within the file, plus the header length (data starts at
    header_len + 8). The table itself is never read.
    """
    base = {}  # shard k -> (file, absolute file offset of local row 0)
    data_start = {}
    files = []
    for fi in range(5):
        path = CKPT / f"model-0000{fi + 1}-of-00011.safetensors"
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        files.append(path.name)
        data_start[fi] = hlen + 8
        for name, info in hdr.items():
            if not name.startswith("__") and name.endswith(".weight"):
                pass
        prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
        for name, info in hdr.items():
            if name.startswith(prefix) and name.endswith(".weight"):
                k = int(name[len(prefix) : -len(".weight")])
                s, e = info["data_offsets"]
                assert e - s == ROWS_PER_SHARD * ROW_BYTES, (name, e - s)
                assert info["dtype"] == "F8_E4M3", info["dtype"]
                base[k] = (fi, data_start[fi] + s)
    assert len(base) == N_SHARDS, len(base)
    assert sorted(base) == list(range(N_SHARDS))
    return files, data_start, base


# ------------------------------------------------------------------ tokenize


def tokenize_corpus(tok):
    ids_per_file = []
    n_bytes = 0
    n_files = 0
    per_root = []
    for root in CORPUS_ROOTS:
        rb = rf = 0
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            data = p.read_bytes()
            ids = tok.encode_bytes(data)
            if ids:
                ids_per_file.append(np.array(ids, dtype=np.int64))
            rb += len(data)
            rf += 1
        per_root.append((str(root), rf, rb))
        n_bytes += rb
        n_files += rf
    x = np.concatenate(ids_per_file)
    return x, ids_per_file, n_files, n_bytes, per_root


# ------------------------------------------------------------------ hashing (spec 06 4.1)


def hash_rows(x_list, m, P, O):
    """16 row numbers (int32) for every token. Each file restarts the
    context (c1 = c2 = EOS), as a fresh sequence would."""
    c1_all, c2_all, x_all = [], [], []
    for x in x_list:
        n = len(x)
        c1 = np.full(n, EOS, dtype=np.int64)
        c1[1:] = x[:-1]
        c2 = np.full(n, EOS, dtype=np.int64)
        ok = c1[2:] != EOS
        idx = np.where(ok)[0] + 2
        c2[idx] = x[idx - 2]
        c1_all.append(c1)
        c2_all.append(c2)
        x_all.append(x)
    x = np.concatenate(x_all).astype(np.uint64)
    c1 = np.concatenate(c1_all).astype(np.uint64)
    c2 = np.concatenate(c2_all).astype(np.uint64)
    mixed2 = (x * m[0]) ^ (c1 * m[1])
    mixed3 = mixed2 ^ (c2 * m[2])
    rows = np.empty((len(x), N_HEADS), dtype=np.int64)
    for h in range(8):
        rows[:, h] = (mixed2 % P[h] + O[h]).astype(np.int64)
    for h in range(8, 16):
        rows[:, h] = (mixed3 % P[h] + O[h]).astype(np.int64)
    assert rows.max() < USED_ROWS and rows.min() >= 0
    return rows.reshape(-1).astype(np.int32)


# ------------------------------------------------------------------ pages


def pages_of(rows, base):
    """Row numbers -> 4 KiB file-page ids (global across files 01..05).

    A row whose 128 bytes cross a page boundary (1 row in 32: the files'
    data starts are 32/40/48/72 mod 128) touches two pages; both are
    recorded, since an SSD read must fetch both.
    """
    # per-shard file and base offset, indexed by shard number
    shard_file = np.empty(N_SHARDS, dtype=np.int64)
    shard_base = np.empty(N_SHARDS, dtype=np.int64)
    for k, (fi, off) in base.items():
        shard_file[k] = fi
        shard_base[k] = off
    g = rows.astype(np.int64)
    k = g // ROWS_PER_SHARD
    local = g % ROWS_PER_SHARD
    off = shard_base[k] + local * ROW_BYTES
    # global page id: cumulative file pages + page number in file
    file_sizes = {}
    for fi in range(5):
        p = CKPT / f"model-0000{fi + 1}-of-00011.safetensors"
        file_sizes[fi] = p.stat().st_size
    cum = {}
    acc = 0
    for fi in range(5):
        cum[fi] = acc
        acc += file_sizes[fi] // PAGE + 1
    file_cum = np.array([cum[0], cum[1], cum[2], cum[3], cum[4]], dtype=np.int64)
    row_file = shard_file[k]  # per-row file index via its shard
    page_lo = off // PAGE + file_cum[row_file]
    page_hi = (off + ROW_BYTES - 1) // PAGE + file_cum[row_file]
    span = page_hi != page_lo
    return page_lo.astype(np.int64), page_hi.astype(np.int64), span, acc


# ------------------------------------------------------------------ reuse


def hot_hit_rates(reads, ns, total_values):
    """In-sample: hot set = N most frequent values; split-half: hot set
    from the first half, hits counted on the second half."""
    vals, counts = np.unique(reads, return_counts=True)
    order = np.argsort(counts)[::-1]
    sorted_counts = counts[order]
    tot = len(reads)
    in_sample = {
        n: float(sorted_counts[:n].sum()) / tot for n in ns
    }
    half = tot // 2
    first = reads[:half]
    second = reads[half:]
    fvals, fcounts = np.unique(first, return_counts=True)
    forder = np.argsort(fcounts)[::-1]
    split = {}
    mark = np.zeros(total_values, dtype=np.bool_)
    for n in ns:
        mark[:] = False
        mark[fvals[forder[:n]]] = True
        split[n] = float(mark[second].sum()) / len(second)
    return in_sample, split


# spec 06 4.6 worked example: token ids and their 144 rows (pair heads 0..7,
# then triple heads 8..15). The checker below must reproduce all of them.
ORACLE_IDS = (248045, 846, 198, 9419, 1814, 0, 248044, 9419, 1814)
ORACLE_ROWS = (
    (9099422, 11480803, 26399629, 33825922, 40884038, 50040723, 60718268, 75471548,
     89441606, 93962207, 102222825, 119876381, 121298804, 137535089, 144108711, 155630898),
    (2419336, 19611887, 21448030, 33184542, 47371739, 56506875, 66462407, 75933623,
     82894921, 97588741, 101171030, 115532674, 128996622, 138118655, 143090465, 158357039),
    (7539652, 16838735, 22812952, 34889164, 47047222, 51736549, 67492514, 74582228,
     87700376, 97127815, 103994581, 119145462, 128238742, 133182201, 147709567, 150199344),
    (6887857, 15331316, 29197731, 33780825, 49806920, 57232298, 63056552, 70782889,
     84370454, 91994328, 105817957, 114076661, 128668564, 139805017, 142403123, 153221892),
    (6718905, 10386091, 29077140, 31804322, 45567921, 51605686, 67476765, 70348321,
     80260612, 98847355, 105303795, 114355219, 129938002, 132206584, 147635681, 150194351),
    (4890578, 19877990, 24608347, 35931970, 47491987, 52124405, 67283984, 74176668,
     80672442, 96212314, 103313612, 119175240, 123782109, 137241971, 147813984, 158691981),
    (1588242, 12699658, 29673291, 34351347, 47127480, 54232182, 63082576, 75845081,
     83080147, 99851440, 105585692, 119304505, 120853188, 135881537, 145058880, 158184875),
    (6859134, 19245882, 28076495, 30402469, 45473891, 50280956, 60026288, 76926879,
     88534154, 97479650, 103450693, 111819513, 127198202, 136060796, 147061722, 152032497),
    (6718905, 10386091, 29077140, 31804322, 45567921, 51605686, 67476765, 70348321,
     80171344, 97839327, 108780095, 111739578, 121076949, 138556198, 141183265, 152868609),
)


def check_oracle(m, P, O):
    got = hash_rows([np.array(ORACLE_IDS, dtype=np.int64)], m, P, O).reshape(-1, N_HEADS)
    want = np.array(ORACLE_ROWS, dtype=np.int32)
    bad = int((got != want).sum())
    assert bad == 0, f"oracle mismatch: {bad} of 144 rows differ"
    return True


def main():
    t0 = time.perf_counter()
    m, P, O = derive_consts()
    print(f"consts ok in {time.perf_counter() - t0:.1f}s: "
          f"m={list(m)}, P[0]={P[0]}, P[15]={P[15]}, O[15]={O[15]}", flush=True)
    check_oracle(m, P, O)
    print("oracle ok: 144/144 rows of spec 06 4.6 reproduced", flush=True)

    files, data_start, base = read_layout()
    print(f"layout ok: {len(base)} shards in {files}, "
          f"data starts {[data_start[i] for i in range(5)]}", flush=True)

    tok = tokenizer_ref.Tokenizer(CKPT)
    x, x_list, n_files, n_bytes, per_root = tokenize_corpus(tok)
    t_tok = time.perf_counter() - t0
    print(f"tokenized {len(x)} tokens from {n_files} files "
          f"({n_bytes} bytes) in {t_tok:.1f}s", flush=True)
    for root, rf, rb in per_root:
        print(f"  {root}: {rf} files, {rb} bytes", flush=True)
    assert len(x) >= 2_000_000, f"only {len(x)} tokens, need 2M"

    rows = hash_rows(x_list, m, P, O)
    t_hash = time.perf_counter() - t0 - t_tok
    print(f"hashed {len(rows)} row reads in {t_hash:.1f}s", flush=True)

    # rows per token (heads live in disjoint ranges, so 16 by construction;
    # verify on the head of the stream)
    head = rows[: 10_000 * N_HEADS].reshape(-1, N_HEADS)
    assert all(len(set(r)) == N_HEADS for r in head[:1000])

    page_lo, page_hi, span, n_pages_total = pages_of(rows, base)
    touches = np.where(span, 2, 1)
    n_touches = int(touches.sum())
    page_reads = np.empty(n_touches, dtype=np.int64)
    page_reads[: len(rows)] = page_lo
    # append the second page of spanning rows in stream order behind (order
    # within a token does not matter for the statistics below)
    page_reads[len(rows) :] = page_hi[span]

    n_tok = len(x)
    distinct_rows = len(np.unique(rows))
    row_in, row_split = hot_hit_rates(rows, CACHE_NS, TABLE_ROWS)
    page_in, page_split = hot_hit_rates(page_reads, CACHE_NS, n_pages_total)

    print("---- rows ----", flush=True)
    print(f"tokens: {n_tok}", flush=True)
    print(f"row reads: {len(rows)} ({len(rows) / n_tok:.4f} rows/token)", flush=True)
    print(f"distinct rows: {distinct_rows} "
          f"({distinct_rows / n_tok * 1e6:.0f} per million tokens)", flush=True)
    print("---- pages (4 KiB, real file layout) ----", flush=True)
    print(f"page touches: {n_touches} ({n_touches / n_tok:.4f} pages/token, "
          f"{n_touches / n_tok * 1000:.0f} per 1K tokens)", flush=True)
    print(f"spanning rows (2 pages): {int(span.sum())} "
          f"({span.mean() * 100:.2f}% of row reads)", flush=True)
    print(f"distinct pages: {len(np.unique(page_reads))}", flush=True)
    print("---- reuse: hit fraction of an N-entry hot cache ----", flush=True)
    print("N        rows(in) rows(split) pages(in) pages(split)  "
          "rowMiB pageGiB", flush=True)
    for n in CACHE_NS:
        print(f"{n:>7}  {row_in[n]:.4f}   {row_split[n]:.4f}      "
              f"{page_in[n]:.4f}   {page_split[n]:.4f}       "
              f"{n * 128 / 1e6:6.0f}  {n * 4096 / 2**30:5.1f}", flush=True)
    print(f"total {time.perf_counter() - t0:.1f}s", flush=True)

    out = {
        "tokens": n_tok,
        "files": n_files,
        "bytes": n_bytes,
        "row_reads": len(rows),
        "rows_per_token": len(rows) / n_tok,
        "distinct_rows": distinct_rows,
        "distinct_rows_per_mtok": distinct_rows / n_tok * 1e6,
        "page_touches": n_touches,
        "pages_per_token": n_touches / n_tok,
        "pages_per_1k": n_touches / n_tok * 1000,
        "span_rows": int(span.sum()),
        "span_frac": float(span.mean()),
        "distinct_pages": len(np.unique(page_reads)),
        "hot": {
            str(n): {
                "rows_in": row_in[n],
                "rows_split": row_split[n],
                "pages_in": page_in[n],
                "pages_split": page_split[n],
            }
            for n in CACHE_NS
        },
    }
    (HERE / "row_stats.json").write_text(json.dumps(out, indent=2))
    print("wrote tools/ngram/row_stats.json", flush=True)


if __name__ == "__main__":
    main()
