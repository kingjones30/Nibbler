# 05 — DSpark drafter for MiniCPM-V 4.7 text

The DSpark checkpoint (`Qwen3DSparkModel`, `dflash_config.projector_type
"dspark"`) next to the MiniCPM text backbone: its draft math, and how it maps
onto Nibbler's DFlash 2 runtime (spec 08). DSpark only proposes tokens; the
target verifies every row, so at temperature 0 the output is the target's
greedy output with or without the drafter.

## Sources

- The paper: DSpark, arXiv 2607.05147 (sections 3.1, 3.2), fetched 2026-12-14.
- vLLM (fetched 2026-12-14): `vllm/model_executor/models/qwen3_dspark.py`,
  `vllm/model_executor/models/qwen3_dflash.py`,
  `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`, and its adaptive
  verification note (survival = running product of the confidences).
- SpecForge's `dspark.py` (the RadixArk DSpark checkpoint file): `VanillaMarkov`
  and `AcceptRatePredictor`, adapted from DeepSeek's DeepSpec.
- llama.cpp's DSpark docs (fetched 2026-12-14): `--spec-draft-p-min` truncates
  a block at the first position whose confidence-head estimate falls below the
  threshold; its formula is `logits'(i) = logits(i) + markov_w2 . markov_w1[prev(i)]`.
- The checkpoint itself: `config.json` and the `model.safetensors` header
  (every tensor name, dtype and shape below was read from the header).

What is assumed, not read from a MiniCPM-specific source: that the five taps
are the target's residual stream after target layers 3, 11, 19, 27, 35 (the
Qwen3 aux-hidden-state convention of the sources above; MiniCPM's plain
residual stream is that hidden state), and that `confidence_head_alpha` (1.0)
is the training loss weight, not an inference factor (vLLM's
`compute_confidence` is a plain sigmoid of the projection, bias included).

## 1. Tensor map (all BF16, `[out, in]`)

| Name | Shape | Use |
| --- | --- | --- |
| `fc.weight` | [2048, 10240] | the 5 taps concatenated (tap k at `k*2048+d`) to 2048 |
| `hidden_norm.weight` | [2048] | plain RMS norm after `fc` (the context row `c`) |
| `layers.l.input_layernorm.weight` | [2048] | plain RMS norm, per drafter layer |
| `layers.l.self_attn.q_proj.weight` | [2048, 2048] | 8 heads of 256 |
| `layers.l.self_attn.k_proj.weight`, `v_proj.weight` | [512, 2048] | 2 KV heads of 256 |
| `layers.l.self_attn.q_norm.weight`, `k_norm.weight` | [256] | plain RMS norm per head |
| `layers.l.self_attn.o_proj.weight` | [2048, 2048] | |
| `layers.l.post_attention_layernorm.weight` | [2048] | plain RMS norm |
| `layers.l.mlp.gate_proj.weight`, `up_proj.weight` | [6144, 2048] | SiLU gate times up |
| `layers.l.mlp.down_proj.weight` | [2048, 6144] | |
| `norm.weight` | [2048] | final plain RMS norm |
| `markov_head.markov_w1.weight` | [248144, 256] | `W1`: embedding row of the previous token |
| `markov_head.markov_w2.weight` | [248144, 256] | `W2`: bias over the vocab, `bias[v] = sum_r W1[prev][r] * W2[v][r]` |
| `confidence_head.proj.weight` | [1, 2304] | over `[h; W1[prev]]` (2048 + 256) |
| `confidence_head.proj.bias` | [1] | added before the sigmoid |

There are no convolution tensors (unlike DFlash 2), no candidate-selector
codebooks, and no `lm_head` or embedding of its own: both are the target's
(248144 rows). `l` is 0..4. Sizes: hidden 2048, 8 query heads / 2 KV heads of
256, MLP 6144, RoPE theta 1e7 over all 256 dims (pairs `(d, d+128)`),
`block_size` 15, `mask_token_id` 248076, eps 1e-6 everywhere.

## 2. The math

Commit (once per committed token at position t, from its 5 taps):
`c = rms(fc @ concat(taps); hidden_norm)`, then per layer
`K_l(t) = rope(rms(k_proj_l @ c; k_norm_l), t)`, `V_l(t) = v_proj_l @ c`,
stored in the ring (10,240 bytes per position). A position's cells depend on
its own taps and position alone, as in spec 08 4.2.

Block (anchor a at position p; 15 rows): rows `[E[a], E[mask] x 14]` at
positions `p .. p+14`. Per layer: plain pre-norm residual form
(`x += attn(rms(x))`, `x += mlp(rms(x))`), q/k norm then RoPE, attention over
the context cells of positions `< p` plus **all 15 block rows** (non-causal
inside the block: the vLLM DFlash backbone resolves this checkpoint's layers
to non-causal, and its DSpark docstring says "non-causal query-block
forward"), scale `1/sqrt(256)`, softmax in float32, then `o_proj`, the MLP
half. After layer 4, `h[i] = rms(x[i]; norm)`, i = 0..14. Every row is a
prediction row: row i predicts the token at `p+1+i` (anchor-as-first-
prediction in the vLLM speculator; DFlash's `1 + N` mask layout is the
Speculators-format variant and is not this checkpoint's).

Base logits: `U[i] = lm_head @ h[i]` over all 248144 rows (the target's head).

Markov head (the sequential stage; the paper's equation for `B`, SpecForge's
`apply_block_logits`, llama.cpp's formula): sampled (here: argmax) left to
right with `prev` starting at the anchor,

```
logits_i = U[i] + W2 @ W1[prev];   d_i = argmax(logits_i);   prev = d_i
```

Confidence head (paper 3.2.1, vLLM `compute_confidence`): per position, with
the same `prev` that produced the position's bias,

```
c_i = sigmoid( w . [h[i]; W1[prev]] + b )
```

`c_i` estimates the probability that draft i survives verification given
that all before it survived, so the prefix survival is the running product
`S_i = prod_{j<=i} c_j` (vLLM's adaptive verification).

Verification and acceptance are Nibbler's existing ones: the target runs the
window `[a, d_1 .. d_k]`, keeps the longest prefix of drafts equal to its own
argmax rows, and emits that prefix plus its own next token (the bonus, the
next anchor). The output is therefore the target's greedy output exactly;
the drafter's arithmetic only changes how many drafts are kept.

## 3. How the runtime uses the confidence head

Three runtimes, three forms of the same idea: the paper's hardware-aware
scheduler admits draft positions by cumulative survival under a global
budget; vLLM's adaptive verification does the same with
`S(r,i) = prod_{j<=i} confidence(r,j)`; llama.cpp truncates the block at the
first position whose own confidence falls below `--spec-draft-p-min`
(default off, i.e. the full block; the checkpoint README's vLLM example also
sets `enable_adaptive_verification: false`, so it verifies all 15).

Nibbler (single-request decode path): the DSpark round returns all 15 drafts
with their `c_i` (`WindowOut::draft_q` = `c_i`; `dspark_round`'s own cut is
off, `kDsConfCut` 0). The generator then chooses how many to offer
(`GenConfig::dspark_fixed` / `dspark_cap`, DSpark slots only):

- adaptive (the shipped form, `dspark_fixed` 0): the `w <= dspark_cap` that
  maximises `E(w) / T(1 + w)`, with `E(w) = 1 + sum_j prod_{i<=j} c_i` (the
  prefix survival itself, no calibration bins) and `T` the measured round
  cost with the drafter block in it. The winner must beat a plain one-row
  round (`1 / T(1)` without the block); if no `w` does, the round offers
  nothing, and after 3 such judgements in a row the drafter stays off for
  the rest of the request (plain one-row rounds, the drafter-off rate).
- fixed (`dspark_fixed` 5 or 15): offer exactly that many (a measurement
  form; the test reports both).

Measured on this machine (engine test, 64 greedy tokens from the 5-id
prompt, short context; ABBA drift applies): no drafter 49.3 tok/s,
adaptive (cap 15) 98.3, fixed 5 85.7, fixed 15 104.2, accept length
4.0-5.3 tokens per verify step (the README's 5-6 range). So the cap is 15,
the measured best here; published GB10 runs (llama.cpp 107 off / 112 at 5 /
79.5 at 15; vLLM ~100, +15-18 % short, slower long) say long blocks lose
where verify rows cost more, which is the regime the adaptive rule and its
latch exist for. Every regime's tokens were identical to no drafter.

## 4. Mapping onto Nibbler's runtime

- Loading: `CoreOptions::drafter` with `drafter_dir` pointing at the DSpark
  folder. `DrafterConfig` gains the DSpark fields (`dspark` kind from
  `architectures: Qwen3DSparkModel` / `projector_type "dspark"`, top-level
  `block_size`, `markov_rank`, the confidence switches); the Qwen4 DFlash 2
  fields and path are unchanged. All DSpark tensors go to the device region
  like the DFlash 2 weights (no codebooks, so nothing is mapped host).
- Taps: MiniCPM's residual stream after layers 3, 11, 19, 27, 35, captured
  per row in the window and chunk records into the same taps buffer the
  DFlash 2 path uses ([row][5][2048] f32). Qwen4's taps (layers 20, 24, 28,
  32, 36 of the HC read) are untouched.
- Ring: the same tag-checked ring idea as spec 08 5.1, at DSpark's width
  (5 layers x 2 x 512 BF16 values = 10,240 B per position, 2064 cells). The
  ring keeps the newest 2063 committed positions; older positions simply
  stop being read (their tag no longer matches), which costs acceptance,
  never correctness.
- Block, Markov walk and confidence: `src/kern/draft/dspark.*`, products
  through `kern::prod` (BF16 as shipped, A1), the head through the same
  product. The greedy walk is on the device: per step it adds the Markov
  bias to the candidate rows only through the full-vocab bias row
  (`W2 @ W1[prev]`, one 248144-row product per step is avoided: the bias is
  computed as a product of the [248144, 256] matrix with the 256-vector,
  then added before the argmax).
- Windows: `WindowOut::draft` holds up to 15 drafts (`draft_n` says how
  many; Qwen4 still writes 7). A MiniCPM decode round verifies anchor + up
  to 15 drafts in the existing window/accept path (16 rows, bucket 16/32).
  Sampled requests keep the greedy walk and sample-and-match acceptance, as
  for DFlash 2; speculative sampling (`WindowIn::spec`) is not offered for
  DSpark slots.
- Server: `nibbler.exe` with a MiniCPM checkpoint uses the drafter when
  `--drafter-dir` names the DSpark folder (or a default is found); without
  it, MiniCPM serves exactly as before.
