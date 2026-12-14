"""The n-gram table's hottest 4 KiB pages over a real-text corpus, for --ngram-warm.

Uses row_stats.py's exact hash (spec 06 4.1, checked against the 144-row oracle) and file layout, counts how often
each page is touched over the corpus, and writes the top N pages, most touched first, as little-endian u64:
(index of the file among the checkpoint's *.safetensors sorted by name) << 48 | page number in that file.
The engine reads that list at start and loads those pages into its page cache, so the first requests find the
common rows in RAM instead of on the SSD.

usage: python -I tools/ngram/hot_pages.py --out FILE [--pages 196608]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import row_stats as rs  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import tokenizer_ref  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", type=int, default=196608)  # 768 MiB: 3/4 of the default 1 GiB cache
    a = ap.parse_args()
    t0 = time.perf_counter()
    m, P, O = rs.derive_consts()
    rs.check_oracle(m, P, O)
    files, _, base = rs.read_layout()
    names = sorted(p.name for p in rs.CKPT.glob("*.safetensors"))
    tok = tokenizer_ref.Tokenizer(rs.CKPT)
    x, x_list, n_files, _, _ = rs.tokenize_corpus(tok)
    rows = rs.hash_rows(x_list, m, P, O)
    # (file, page) per touch: both pages of a row that spans two
    shard_file = np.empty(rs.N_SHARDS, dtype=np.int64)
    shard_base = np.empty(rs.N_SHARDS, dtype=np.int64)
    for k, (fi, off) in base.items():
        shard_file[k] = names.index(files[fi])
        shard_base[k] = off
    g = rows.astype(np.int64)
    k = g // rs.ROWS_PER_SHARD
    off = shard_base[k] + (g % rs.ROWS_PER_SHARD) * rs.ROW_BYTES
    f = shard_file[k]
    lo = (f << 48) | (off // rs.PAGE)
    hi = (f << 48) | ((off + rs.ROW_BYTES - 1) // rs.PAGE)
    keys = np.concatenate([lo, hi[hi != lo]])
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    top = uniq[order[: a.pages]].astype("<u8")
    Path(a.out).write_bytes(top.tobytes())
    covered = counts[order[: a.pages]].sum() / counts.sum()
    print(f"{len(x)} tokens from {n_files} files; {len(uniq)} distinct pages; wrote the top {len(top)} "
          f"({len(top) * 4096 / 2**20:.0f} MiB) to {a.out}: {covered:.1%} of the corpus's page touches; "
          f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
