"""Exact numpy reference of the MiniCPM-V 4.7 35B-A3B text model, written from the specs.

Model it on tools/ref/forward_ref.py (same arithmetic definition): token ids to per-layer
residual streams and logits on the CPU. It reads the MiniCPM checkpoint
(C:\\Users\\you\\models\\nibbler-dev\\minicpm-nvfp4 by default) through read-only
memory maps at the offsets of each file's own safetensors header, and touches only
what a step needs: one embedding row per token, the layer's dense weights, the
experts the tokens chose.

Specs: docs/minicpm/01-tensor-map.md and docs/minicpm/02-math-differences.md, ground
truth C:\\Users\\you\\src\\nibbler-ref\\transformers\\qwen3_5_moe\\modeling_qwen3_5_moe.py.

Differences from Qwen4 (forward_ref.py) that this implements:
  * plain residual stream with input_layernorm and post_attention_layernorm
    (zero-centered RMSNorm, gain 1 + w), no hyper-connections;
  * no PLE / n-gram table;
  * full attention without the QSA indexer (dense causal over all cells);
  * the SiLU gated norm in Gated DeltaNet (Qwen4 uses sigmoid there);
  * compressed-tensors names and scale convention for routed AND shared experts:
    w = e2m1(code) * e4m3(weight_scale) / weight_global_scale, low nibble first;
  * vocab 248144, a final RMS norm, then lm_head; no bias anywhere.
Text positions only: all three mrope axes equal the token position (so the mrope
section shuffle changes nothing and the rotary is the plain 1D form).

Arithmetic (the definition):
  * every stored value is float32; every operation of a spec step is evaluated in
    float64 from float32 inputs and rounded to float32 once (sums, dot products,
    norms, softmax, exp, sigmoid, silu all in float64);
  * weights exactly as stored: BF16 to float64; NVFP4 experts decoded exactly
    (E2M1 code x E4M3 block scale exact in float32; divided by weight_global_scale
    in float64);
  * routed and shared experts take the unrounded activations (no quantised input);
  * rotary angles exact: float64 p * 1e7^(-i/32), cos and sin rounded to float32;
  * ties: router top-8 to the lower index, argmax to the lower token id.
Rows run token by token in order for the recurrent parts (Gated DeltaNet state,
causal attention): the decode form. Products with weights are batched over rows,
which changes only the order of float64 sums, so a row's float32 result does not
depend on its neighbours except for rare one-ulp double roundings.
Sequences run layer by layer (every weight converted once per layer and pass),
from empty state.

    python -I tools/ref/minicpm_forward_ref.py --ids 760,6511,314
    python -I tools/ref/minicpm_forward_ref.py --text "The capital of France is"
    python -I tools/ref/minicpm_forward_ref.py --ids 1,2,3 --save out.npz
Option --model-dir DIR: the checkpoint folder (default below).
Option --save FILE.npz: writes the last-position logits (float32 [V]) and ids.
Option --expect-out FILE: writes the layer RMS lines + top-10 (the test's --expect input).
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("MINICPM_MODEL_DIR") or r"C:\Users\you\models\nibbler-dev\minicpm-nvfp4")

P = "model.language_model."
EPS = 1e-6
V = 248144

np.seterr(over="ignore", under="ignore")


# --------------------------------------------------------------------------------------------- numbers

def r32(a) -> np.ndarray:
    return np.asarray(a).astype(np.float32)


f32, f64 = np.float32, np.float64


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, f64)))      # safe for large |x|


def silu(x):
    x = np.asarray(x, f64)
    return x / (1.0 + np.exp(-x))


def bf16_to_f64(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16).astype(np.uint32) << np.uint32(16)).view(f32).astype(f64)


def _e4m3_table() -> np.ndarray:
    t = np.empty(256, f64)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            t[b] = np.nan
            continue
        v = m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10)
        t[b] = -v if b & 0x80 else v
    return t


E4M3 = _e4m3_table()
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], f64)

_b = np.arange(65536)
QUADS = np.stack([E2M1[(_b >> k) & 15] for k in (0, 4, 8, 12)], axis=1).astype(f32)   # 2 bytes -> 4 codes, low nibble first


def decode_qs(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """E2M1 code x E4M3 block scale; exact in float32 (at most 6 significant bits); [R, C]."""
    r, half = codes.shape
    q = np.take(QUADS, np.ascontiguousarray(codes).view(np.uint16), axis=0).reshape(r, half // 8, 16)
    return (q * E4M3[scales].astype(f32)[:, :, None]).reshape(r, half * 2)


# --------------------------------------------------------------------------------------------- checkpoint

DTYPES = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8}


class Checkpoint:
    """Tensors by name from each shard's own safetensors header, read through one memory map per file."""

    def __init__(self, model_dir: Path | None = None):
        self.dir = Path(model_dir) if model_dir else MODEL_DIR
        self.t: dict[str, tuple] = {}
        self.files: list[str] = sorted(p.name for p in self.dir.glob("model-*.safetensors"))
        if not self.files:
            raise ValueError(f"no model-*.safetensors shards in {self.dir}")
        for fn in self.files:
            with open(self.dir / fn, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            base = 8 + n
            for name, h in hdr.items():
                if name == "__metadata__":
                    continue
                shp = tuple(h["shape"])
                b, e = h["data_offsets"]
                if e - b != int(np.prod(shp, dtype=np.int64)) * np.dtype(DTYPES[h["dtype"]]).itemsize:
                    raise ValueError(f"{name}: header offsets disagree with dtype/shape")
                self.t[name] = (h["dtype"], shp, fn, base + b)
        self.maps: dict[str, np.memmap] = {}

    def raw(self, name: str) -> np.ndarray:
        dt, shp, fn, off = self.t[name]
        if fn not in self.maps:
            self.maps[fn] = np.memmap(self.dir / fn, dtype=np.uint8, mode="r")
        nbytes = int(np.prod(shp, dtype=np.int64)) * np.dtype(DTYPES[dt]).itemsize
        return self.maps[fn][off:off + nbytes].view(DTYPES[dt]).reshape(shp)

    def w(self, name: str) -> np.ndarray:
        """Exact float64 values of a BF16 or F32 tensor."""
        dt = self.t[name][0]
        a = self.raw(name)
        return bf16_to_f64(a) if dt == "BF16" else np.asarray(a, f64)


# --------------------------------------------------------------------------------------------- model

class Model:
    def __init__(self, ck: Checkpoint | None = None, log=None):
        self.ck = ck or Checkpoint()
        self.log = log or (lambda s: print(s, flush=True))
        self.pool = ThreadPoolExecutor(8)
        cfg = json.loads((self.ck.dir / "config.json").read_text(encoding="utf-8"))["text_config"]
        want = dict(hidden_size=2048, num_hidden_layers=40, vocab_size=V, rms_norm_eps=1e-6, head_dim=256,
                    num_attention_heads=16, num_key_value_heads=2, attention_bias=False,
                    linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
                    linear_value_head_dim=128, linear_conv_kernel_dim=4, num_experts=256,
                    num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512,
                    full_attention_interval=4, hidden_act="silu")
        for k, v in want.items():
            if cfg.get(k) != v:
                raise ValueError(f"config.json text_config.{k} = {cfg.get(k)!r}, this reference assumes {v!r}")
        rp = cfg["rope_parameters"]
        if (rp["rope_theta"], rp["partial_rotary_factor"], rp["mrope_section"]) != (10000000, 0.25, [11, 11, 10]):
            raise ValueError("rope_parameters differ from what this reference assumes")
        self.full = [t == "full_attention" for t in cfg["layer_types"]]
        assert self.full == [l % 4 == 3 for l in range(40)]

    # ---- products: y[n, o] = sum_i W[o, i] * x[n, i], float64 sums; caller rounds
    def prod(self, W: np.ndarray, x: np.ndarray) -> np.ndarray:
        return (W @ np.asarray(x, f32).astype(f64).T).T     # this order is ~10x faster in OpenBLAS here

    # ---- zero-centered RMSNorm, gain 1 + w (input/post layernorms, q/k norms, final norm)
    @staticmethod
    def rmsn(v: np.ndarray, w64: np.ndarray) -> np.ndarray:
        v64 = v.astype(f64)
        return r32(v64 / np.sqrt(np.mean(v64 * v64, -1, keepdims=True) + EPS) * (1.0 + w64))

    # ---- Gated DeltaNet (decode form; output gate is SiLU for MiniCPM, not sigmoid)
    def gdn(self, x: np.ndarray, L: int) -> np.ndarray:
        p = f"{P}layers.{L}.linear_attn."
        n = x.shape[0]
        m = r32(self.prod(self.ck.w(p + "in_proj_qkv.weight"), x))                   # step 1
        zr = r32(self.prod(self.ck.w(p + "in_proj_z.weight"), x))
        b = r32(self.prod(self.ck.w(p + "in_proj_b.weight"), x))
        a = r32(self.prod(self.ck.w(p + "in_proj_a.weight"), x))
        cw = self.ck.w(p + "conv1d.weight").reshape(8192, 4)
        mm = np.concatenate([np.zeros((3, 8192), f64), m.astype(f64)])               # step 2, causal, zero history
        u = r32(cw[:, 0] * mm[0:n] + cw[:, 1] * mm[1:n + 1] + cw[:, 2] * mm[2:n + 2] + cw[:, 3] * mm[3:n + 3])
        y = r32(silu(u))                                                            # step 3
        qr = y[:, :2048].reshape(n, 16, 128).astype(f64)                            # step 4
        kr = y[:, 2048:4096].reshape(n, 16, 128).astype(f64)
        v = y[:, 4096:].reshape(n, 32, 128).astype(f64)
        qs = r32(qr / np.sqrt((qr * qr).sum(-1, keepdims=True) + EPS) * 128 ** -0.5)   # steps 6, 7
        kn = r32(kr / np.sqrt((kr * kr).sum(-1, keepdims=True) + EPS))
        beta = r32(sigmoid(b))                                                      # step 5
        A = np.exp(self.ck.w(p + "A_log"))
        wsp = a.astype(f64) + self.ck.w(p + "dt_bias")
        softplus = np.where(wsp > 20, wsp, np.log1p(np.exp(np.minimum(wsp, 20))))
        g = -A * softplus
        dec = r32(np.exp(g))
        o = np.empty((n, 32, 128), f32)
        S = np.zeros((32, 128, 128), f32)
        for i in range(n):                                                          # step 8, token by token
            knh = np.repeat(kn[i], 2, axis=0).astype(f64)                           # value head h uses key head h // 2
            qsh = np.repeat(qs[i], 2, axis=0).astype(f64)
            Sd = S.astype(f64) * dec[i].astype(f64)[:, None, None]
            pr = np.einsum("hij,hi->hj", Sd, knh)
            d = (v[i] - pr) * beta[i].astype(f64)[:, None]
            S = r32(Sd + knh[:, :, None] * d[:, None, :])
            o[i] = r32(np.einsum("hij,hi->hj", S.astype(f64), qsh))                 # read from the NEW state
        o64 = o.astype(f64)                                                          # step 9
        nw = self.ck.w(p + "norm.weight")
        rr = r32(o64 / np.sqrt(np.mean(o64 * o64, -1, keepdims=True) + EPS) * nw * silu(zr.reshape(n, 32, 128)))
        return r32(self.prod(self.ck.w(p + "out_proj.weight"), rr.reshape(n, 4096)))  # step 10

    # ---- full attention, dense causal over all cells (no indexer)
    @staticmethod
    def rope(pos: np.ndarray):
        inv = 10000000.0 ** (-np.arange(32, dtype=f64) / 32.0)
        th = np.asarray(pos, f64)[:, None] * inv[None, :]
        return r32(np.cos(th)), r32(np.sin(th))

    @staticmethod
    def rot(v: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        v64 = v.astype(f64)
        c64, s64 = c.astype(f64), s.astype(f64)
        out = v64.copy()
        out[..., :32] = v64[..., :32] * c64 - v64[..., 32:64] * s64
        out[..., 32:64] = v64[..., 32:64] * c64 + v64[..., :32] * s64
        return r32(out)

    @staticmethod
    def attend(q: np.ndarray, K64: np.ndarray, V64: np.ndarray):
        """One token: q [16, 256]; K64, V64 [t, 2, 256]; query head h reads key/value head h // 8."""
        qh = q.astype(f64).reshape(2, 8, 256)
        a = 0.0625 * np.einsum("jhd,njd->jhn", qh, K64)
        a = np.exp(a - a.max(-1, keepdims=True))
        wt = a / a.sum(-1, keepdims=True)
        o = np.einsum("jhn,njd->jhd", wt, V64).reshape(16, 256)
        return r32(o)

    def attn(self, x: np.ndarray, pos: np.ndarray, L: int) -> np.ndarray:
        p = f"{P}layers.{L}.self_attn."
        n = x.shape[0]
        qg = r32(self.prod(self.ck.w(p + "q_proj.weight"), x)).reshape(n, 16, 512)
        kraw = r32(self.prod(self.ck.w(p + "k_proj.weight"), x)).reshape(n, 2, 256)
        v = r32(self.prod(self.ck.w(p + "v_proj.weight"), x)).reshape(n, 2, 256)
        c, s = self.rope(pos)
        cq, sq = c[:, None, :], s[:, None, :]
        q = self.rot(self.rmsn(qg[:, :, :256], self.ck.w(p + "q_norm.weight")), cq, sq)
        k = self.rot(self.rmsn(kraw, self.ck.w(p + "k_norm.weight")), cq, sq)
        K64, V64 = k.astype(f64), v.astype(f64)
        o = np.empty((n, 16, 256), f32)
        for t in range(n):                                                          # dense causal: cells 0..t
            o[t] = self.attend(q[t], K64[:t + 1], V64[:t + 1])
        u = r32(o.astype(f64) * sigmoid(qg[:, :, 256:])).reshape(n, 4096)
        return r32(self.prod(self.ck.w(p + "o_proj.weight"), u))

    # ---- mixture of experts (router + routed NVFP4 experts + NVFP4 shared expert)
    def expert_mat(self, prefix: str, nm: str):
        """Decoded float64 weight: e2m1(code) * e4m3(scale) / global_scale."""
        W = decode_qs(self.ck.raw(prefix + nm + ".weight_packed"),
                      self.ck.raw(prefix + nm + ".weight_scale")).astype(f64)
        return W / float(self.ck.raw(prefix + nm + ".weight_global_scale")[0])

    def expert(self, prefix: str, X: np.ndarray) -> np.ndarray:
        Wg = self.expert_mat(prefix, "gate_proj")
        Wu = self.expert_mat(prefix, "up_proj")
        Wd = self.expert_mat(prefix, "down_proj")
        G = r32(self.prod(Wg, X))
        U = r32(self.prod(Wu, X))
        h = r32(silu(G) * U.astype(f64))
        return r32(self.prod(Wd, h))

    def moe(self, x: np.ndarray, L: int):
        p = f"{P}layers.{L}.mlp."
        n = x.shape[0]
        lg = r32(self.prod(self.ck.w(p + "gate.weight"), x))                         # step 1
        z = r32(self.prod(self.ck.w(p + "shared_expert_gate.weight"), x))[:, 0]
        idx = np.argsort(-lg.astype(f64), axis=1, kind="stable")[:, :8]              # step 3, ties: lower index
        ls = np.take_along_axis(lg, idx, 1).astype(f64)
        t = np.exp(ls - ls[:, :1])
        wr = r32(t / t.sum(1, keepdims=True))                                        # step 4
        Y = np.zeros((n, 8, 2048), f32)

        def run(e):
            rows, ranks = np.nonzero(idx == e)
            return rows, ranks, self.expert(f"{p}experts.{int(e)}.", x[rows])
        for rows, ranks, Ye in self.pool.map(run, np.unique(idx)):       # experts are independent
            Y[rows, ranks] = Ye
        G = r32(self.prod(self.expert_mat(f"{p}shared_expert.", "gate_proj"), x))    # step 8
        U = r32(self.prod(self.expert_mat(f"{p}shared_expert.", "up_proj"), x))
        hs = r32(silu(G) * U.astype(f64))
        s = r32(self.prod(self.expert_mat(f"{p}shared_expert.", "down_proj"), hs))
        a = r32(sigmoid(z))                                                          # step 9
        out = r32(np.einsum("nr,nrc->nc", wr.astype(f64), Y.astype(f64))
                    + a.astype(f64)[:, None] * s.astype(f64))                        # steps 6d, 7, 10
        return out, idx, wr

    # ---- head
    def head(self, h: np.ndarray, chunk: int = 16384) -> np.ndarray:
        W = self.ck.raw("lm_head.weight")
        hx = np.asarray(h, f32).astype(f64)
        out = np.empty((h.shape[0], V), f32)
        for v0 in range(0, V, chunk):
            out[:, v0:v0 + chunk] = r32(bf16_to_f64(W[v0:v0 + chunk]) @ hx.T).T
        return out

    def embed(self, ids: np.ndarray) -> np.ndarray:
        return r32(bf16_to_f64(self.ck.raw(P + "embed_tokens.weight")[np.asarray(ids, np.int64)]))

    # ---- whole model, layer by layer over all rows
    def forward(self, ids: list[int]):
        n = len(ids)
        pos = np.arange(n)
        t0 = time.perf_counter()
        h = self.embed(np.array(ids))
        rms = [float(np.sqrt(np.mean(h[-1].astype(f64) ** 2)))]
        for L in range(40):
            res = h
            hn = self.rmsn(h, self.ck.w(f"{P}layers.{L}.input_layernorm.weight"))
            y = self.attn(hn, pos, L) if self.full[L] else self.gdn(hn, L)
            h = r32(res.astype(f64) + y.astype(f64))
            res = h
            h = r32(res.astype(f64) + self.moe(
                self.rmsn(h, self.ck.w(f"{P}layers.{L}.post_attention_layernorm.weight")), L)[0].astype(f64))
            rms.append(float(np.sqrt(np.mean(h[-1].astype(f64) ** 2))))
            self.log(f"  layer {L:2d} {'attn' if self.full[L] else 'gdn '} done, {time.perf_counter() - t0:7.1f} s")
        h = self.rmsn(h, self.ck.w(P + "norm.weight"))
        logits = self.head(h[-1:])
        self.log(f"  head done, {time.perf_counter() - t0:7.1f} s for {n} rows")
        return h, logits, rms, time.perf_counter() - t0


# --------------------------------------------------------------------------------------------- tokenizer
# Minimal pure-Python BPE over the checkpoint's tokenizer.json (stdlib only): the Split
# pre-tokenizer pattern of the file (replicated with unicodedata categories, since the
# run interpreter has no `regex` module), then ByteLevel byte mapping, then merges by
# rank. Plain text only: added/special tokens are decoded but never produced.

def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    o = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + o)
            o += 1
    return dict(zip(bs, (chr(c) for c in cs)))


B2U = _bytes_to_unicode()
U2B = {c: b for b, c in B2U.items()}

_CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")   # in pattern order


def _isL(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _isM(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def _isN(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def _presplit(s: str) -> list[str]:
    """Pieces of the Split pattern: contractions | opt-prefix + letters | number | ...

    other-run | newline-run | trailing-spaces | spaces, first match wins."""
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == "'":
            done = False
            for cand in _CONTRACTIONS:
                if s[i + 1:i + 1 + len(cand)].lower() == cand:
                    out.append(s[i:i + 1 + len(cand)])
                    i += 1 + len(cand)
                    done = True
                    break
            if done:
                continue
        if _isL(c) or _isM(c) or (c not in ("\r", "\n") and not _isL(c) and not _isM(c) and not _isN(c)
                                  and i + 1 < n and (_isL(s[i + 1]) or _isM(s[i + 1]))):
            j = i
            if not (_isL(s[j]) or _isM(s[j])):
                j += 1
            while j < n and (_isL(s[j]) or _isM(s[j])):
                j += 1
            out.append(s[i:j])
            i = j
            continue
        if _isN(c):
            out.append(c)
            i += 1
            continue
        if c == " " or not c.isspace():
            j = i + (1 if c == " " else 0)
            if c == " " and (j >= n or s[j].isspace() or _isL(s[j]) or _isM(s[j]) or _isN(s[j])):
                j = i
            else:
                k = j
                while k < n and not s[k].isspace() and not _isL(s[k]) and not _isM(s[k]) and not _isN(s[k]):
                    k += 1
                if k == j:
                    j = i
                else:
                    while k < n and s[k] in ("\r", "\n"):
                        k += 1
                    out.append(s[i:k])
                    i = k
                    continue
        if c.isspace():
            j = i
            nl = False
            while j < n and s[j].isspace():
                if s[j] in ("\r", "\n"):
                    nl = True
                j += 1
            if nl:
                k = i
                while k < n and s[k] not in ("\r", "\n"):
                    k += 1
                m = k
                while m < n and s[m] in ("\r", "\n"):
                    m += 1
                out.append(s[i:m])
                i = m
                continue
            rest_ws = True
            for ch in s[i:]:
                if not ch.isspace():
                    rest_ws = False
                    break
            if rest_ws:
                out.append(s[i:])
                break
            out.append(s[i:j])
            i = j
            continue
        out.append(c)
        i += 1
    return out


class MiniCPMTokenizer:
    def __init__(self, model_dir: Path):
        d = json.loads((Path(model_dir) / "tokenizer.json").read_text(encoding="utf-8"))
        m = d["model"]
        assert m["type"] == "BPE"
        self.vocab: dict[str, int] = dict(m["vocab"])
        self.merges: dict[tuple[str, str], int] = {tuple(p): i for i, p in enumerate(m["merges"])}
        self.added = d["added_tokens"]
        self.inv_vocab = {i: s for s, i in self.vocab.items()}
        for t in self.added:
            self.inv_vocab[t["id"]] = t["content"]

    def bpe(self, piece: str) -> list[int]:
        word = [B2U[b] for b in piece.encode("utf-8")]
        if len(word) > 1:
            while True:
                best, bi = None, -1
                for i in range(len(word) - 1):
                    r = self.merges.get((word[i], word[i + 1]))
                    if r is not None and (best is None or r < best):
                        best, bi = r, i
                if best is None:
                    break
                pair = (word[bi], word[bi + 1])
                merged: list[str] = []
                i = 0
                while i < len(word):                       # every occurrence of the best pair, left to right
                    if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                        merged.append(word[i] + word[i + 1])
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                word = merged
                if len(word) == 1:
                    break
        return [self.vocab[w] for w in word]

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in _presplit(text):
            out.extend(self.bpe(piece))
        return out

    def token_bytes(self, i: int) -> bytes:
        s = self.inv_vocab[i]
        if i < 248044:
            return bytes(U2B[c] for c in s)
        return s.encode("utf-8")

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", "replace")


# --------------------------------------------------------------------------------------------- commands

def _out(s: str) -> None:
    try:
        sys.stdout.write(s + "\n")
    except UnicodeEncodeError:
        sys.stdout.write(s.encode(sys.stdout.encoding or "utf-8", "replace").decode() + "\n")


def main(argv: list[str]) -> int:
    global MODEL_DIR
    ids: list[int] | None = None
    text: str | None = None
    save: str | None = None
    expect_out: str | None = None
    rest = []
    i = 0
    while i < len(argv):
        if argv[i] == "--model-dir":
            MODEL_DIR = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--ids":
            ids = [int(s) for s in argv[i + 1].split(",") if s != ""]
            i += 2
        elif argv[i] == "--text":
            text = argv[i + 1]
            i += 2
        elif argv[i] == "--save":
            save = argv[i + 1]
            i += 2
        elif argv[i] == "--expect-out":
            expect_out = argv[i + 1]
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    if rest or (ids is None and text is None):
        print(__doc__)
        return 2
    tok = MiniCPMTokenizer(MODEL_DIR)
    full = (tok.encode(text) if text is not None else []) + (ids or [])
    if not full:
        print("no token ids", flush=True)
        return 2
    m = Model()
    _, logits, rms, secs = m.forward(full)
    lines: list[str] = []
    for L, r in enumerate(rms[1:]):
        lines.append(f"layer {L:2d} rms {r:.6f}")
    lp = logits[0].astype(f64)
    lp = lp - lp.max()
    lp = lp - math.log(float(np.exp(lp).sum()))
    top = np.argsort(-lp, kind="stable")[:10]
    for t in top:
        lines.append(f"{int(t):7d} {float(logits[0, t]):12.5f} {float(lp[t]):9.4f} {tok.decode([int(t)])!r}")
    for ln in lines:
        _out(ln)
    if expect_out:
        Path(expect_out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        _out(f"wrote {expect_out}")
    if save:
        np.savez(save, logits=np.asarray(logits[0]), ids=np.asarray(full, np.int64))
        _out(f"saved {save}")
    _out(f"{secs:.0f} s for {len(full)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
