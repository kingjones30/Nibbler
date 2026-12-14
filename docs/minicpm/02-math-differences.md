# Math differences: qwen3_5_moe (MiniCPM-V 4.7 text) vs qwen4_moe (Nibbler)

Ground truth: `qwen3_5_moe/modeling_qwen3_5_moe.py` (cited `Q5:<line>`, read
directly, 2221 lines) against `qwen4_moe/modeling_qwen4_moe.py` (cited
`M:<line>`; line numbers are the ones Nibbler's specs verified against that
file). Order follows `docs/spec/01-forward.md`. Reference dtype is BF16 in
both (`dtype: bfloat16` in both configs). For each item: what Qwen4 does, what
MiniCPM does, and the Nibbler files that implement the Qwen4 version.

Headline: the Gated DeltaNet, the attention projections/norms/rotary/gate,
and the whole MoE reference math are IDENTICAL. The differences are
architectural: no hyper-connections (plain residuals + norms instead), no PLE,
no QSA indexer (plain full attention), a final RMS norm, a smaller vocab.

## 1. Embedding

Same. Plain row lookup, no multiplier, no position term. Qwen4 `M:1622-1623`;
MiniCPM `Q5:1423` (`inputs_embeds = self.embed_tokens(input_ids)`).
Nibbler: `src/load/plan.cpp:139-142` (mapped host region), `src/model/model.h`.

## 2. Top-level dataflow (the big one)

- Qwen4: embedding row copied into 4 streams; 40 layers of hc-read ->
  block -> write -> hc-read -> MoE -> write; PLE added in layer 1; final
  mixer read -> h (`M:1555-1574`, `M:1665-1678`; spec 01 4.3, 4.7).
- MiniCPM: single stream. Per layer: `residual = h; h = block(
  input_layernorm(h)); h = residual + h; residual = h; h = mlp(
  post_attention_layernorm(h)); h = residual + h` (`Q5:1057-1090`); after
  layer 39: `h = norm(h)` (`Q5:1471`). No PLE, no mixer, no writes.
- Nibbler: `src/kern/hc/` (`hc.cu`, `chunk.cu`, `window.cu`), `src/engine/core.cpp`,
  `src/engine/run.cpp`.

## 3. Gated DeltaNet (30 layers): no difference found

Step by step against spec 02 4.1:

| step | Qwen4 | MiniCPM | verdict |
| --- | --- | --- | --- |
| projections, no bias | `M:526-533` | `Q5:632-639` (`in_proj_qkv/z/b/a`) | same |
| causal depthwise conv k=4, then SiLU | `M:535-542` | `Q5:641-648` (same conv, activation passed in) | same |
| split q/k/v | `M:544-557` | `Q5:651-659` | same |
| `beta=sigmoid(b)`; `g=-exp(A_log)*softplus(a+dt_bias)`, `dec=exp(g)` | `M:559-561` | `Q5:665-667` (`.float()` casts identical) | same |
| L2 norm q/k, eps 1e-6 on the sum | `M:290-292` | `Q5:342-345` | same |
| query scale `128^-0.5`, head pairing `h//2` | `M:294-295`, `M:279-282` | `Q5:400-401`, `Q5:386-388` | same |
| delta rule (decay, correct, read new state) | `M:432-443` | `Q5:538-549` | same |
| gated output norm (`weight * n * silu(z)`, gain init 1) | `M:641-645` | `Q5:210-226`, init `Q5:213` | same |
| `out_proj`, no bias | `M:645-647` | `Q5:750` | same |

`A_log`/`dt_bias` init identical (`Q5:597-601`, `Q5:1111-1117` vs spec 02
2/4.1). Nibbler: `src/kern/gdn/gdn.cu`, `gdn.h`. Reusable as-is.

## 4. Full attention (10 layers): same block, no indexer

Same in both:

- Projections without bias (MiniCPM `attention_bias: false`,
  `config.json:11`; Qwen4 has no bias tensors). `Q5:849-860`; spec 03 4.4.
- `q_proj` is 2x wide; query = first half, output gate = second half
  (`Q5:878-881`; spec 03 4.4: `qg[512h+d]` query, `qg[512h+256+d]` gate).
- `q_norm`/`k_norm` over 256, gain `1 + w`, float32 inside, BF16 out
  (`Q5:861-864` zero-centered RMSNorm; spec 03 4.1, 4.5).
- Rotary: 32 freqs `1e7^(-i/32)`, float32, BF16 cos/sin duplicated halves,
  mrope sections [11,11,10], interleaved, theta 1e7; text rows all equal so
  sections change nothing (`Q5:176-194`, `Q5:196-205`; spec 03 4.2).
  Application is `rotate_half` style in both (`Q5:754-797`;
  `modeling_qwen4_moe.py:1246-1284`; spec 03 4.3).
- Scale `0.0625` (`Q5:846`; spec 03 4.10), 8x GQA repeat (`Q5:800-809`;
  spec 03 4.10 `h div 8`), softmax float32 -> BF16 (`Q5:829`; spec 03 4.10),
  gate `sigmoid` multiply (`Q5:909`; spec 03 4.11), `o_proj` (`Q5:911`).
- v gets no norm/rotation; gate gets neither (`Q5:883-885`; spec 03 4.4-4.5).

Different: Qwen4 routes through the QSA indexer (index queries, per-4-token
group keys, float32 scores, top-512 groups + tail, budget 2048; spec 03
4.6-4.9, `M:1329-1360`). MiniCPM has no indexer tensors and no selection:
`attention_mask` is the plain causal mask (`Q5:1452-1454`,
`Q5:897-906`); every query token attends to all previous tokens.
Nibbler: `src/kern/qsa/qsa.cu`, `qsa.h`, `src/engine/mrope.cpp`.

## 5. MoE (40 layers): same reference math, different storage

Same in both (Qwen4 `M:697-743` per spec 04 4.1; MiniCPM `Q5:980-1010`):

- Router: `softmax` over all 256 in float32, top-8 descending, divide by the
  8-sum (unconditional renorm), cast back (`Q5:982-987`; spec 04 steps 2-5).
- Experts: gate = FIRST half, `silu(gate) * up`, down, times routing weight,
  summed (`Q5:962-968`; spec 04 steps 6-7).
- Shared expert: silu branch plus ONE scalar sigmoid gate, added on top
  outside the renorm (`Q5:1002-1008`; spec 04 steps 8-10).

Different only in storage (see `01-tensor-map.md` 2-3): MiniCPM's routed AND
shared experts are NVFP4 (`weight_packed`/`weight_scale`/`weight_global_scale`,
no `input_scale`: NVFP4A16); Qwen4's routed experts are modelopt NVFP4 with
`input_scale`, its shared experts BF16. Decoded reference math is the same.
Nibbler: `src/kern/moe/moe.cu`, `moe_a8*.cuh`, `src/load/plan.cpp:152-170`,
`src/load/convert.cu`, `src/load/fragment.h`, `src/model/model.h:103-116`.

## 6. Final norm and output head

- Qwen4: no norm after layer 39; the final mixer READ produces `h`
  (`M:1678`); `logits = lm_head.weight @ h`, no bias (`M:2600`; spec 01 4.2).
- MiniCPM: `h = RMSNorm(h)` (`Q5:1399`, `Q5:1471`), then `logits =
  lm_head(h)` (`Q5:2032`, `Q5:2139`; wrapper `minicpmv4_7:1297,1355`).
  Head untied in both (`tie_word_embeddings: false`).
- Vocab rows: 248144 vs 248320 (`01-tensor-map.md` 1).
- Nibbler: `src/kern/head/head.cu`, `head2.cu`, `src/engine/sampler.cpp`.

## 7. Vocab and special tokens

| item | Qwen4 (spec 01 2, 4.2) | MiniCPM (`config.json`, `generation_config.json`, `tokenizer_config.json`) |
| --- | --- | --- |
| vocab | 248320 | 248144 |
| eos | 248044 (generation: 248046, 248044) | 248044, 248046 |
| bos | - | 248045 (`<\|im_start\|>`) |
| pad | null in `text_config` (248044 in generation config) | `<\|endoftext\|>` (id not in the inputs) |
| image / video | 248056 / 248057 | 248056 / 248057 (same) |
| other | - | image_start 248078, image_end 248079, slice 248088/248089, newline_id 198 |

Tokenizer class is `Qwen2Tokenizer` (BPE-compatible path in Nibbler:
`src/text/tokenizer.cpp`).

## 8. Config keys that shape the engine (no per-token math)

Present in Qwen4, absent in MiniCPM: `hc_count`, `hc_lowrank`, `ple_*`,
`indexer_*` (Nibbler REQUIRES them: `src/model/config.cpp:64,74-82,93-96`;
`ple_layer` and `split_ngram_parts` gate loading in
`src/load/plan.cpp:143-151,179`). MiniCPM-only: `attn_output_gate`,
`attention_bias` (both match Qwen4 behavior, just explicit). Same:
`hidden_size` 2048, 40 layers, same `layer_types` pattern, 256 experts top-8,
expert width 512, 16 q / 2 kv heads of 256, `rms_norm_eps` 1e-6, silu,
`full_attention_interval` 4. `max_position_embeddings` 262144 vs 1048576
(cache sizing only). `mtp_num_hidden_layers: 1` is declared but NO mtp tensors
ship in the headers, and both codebases ignore `^mtp.*` on load (`Q5:1101`).

## 9. Ranked code changes (smallest first)

1. **Vocab constant 248144** for embed/head rows and buffers
   (`config.cpp`, `plan.cpp:140`, `kern/head/`). One number.
2. **Config loader tolerance**: `hc_*`/`ple_*`/`indexer_*` absent (skip those
   regions); expect `input/post_attention_layernorm` + final `norm` instead
   (`config.cpp`, `model.h:70-87`, `plan.cpp`).
3. **Loader name mapping**: `weight_packed`/`weight_scale`/`weight_global_scale`
   per projection, no `input_scale`; shared experts through the same quantized
   path; no n-gram region (`plan.cpp:35-51,143-151,181-182`).
4. **`weight_global_scale` semantics**: multiplier or reciprocal — UNSETTLED
   (`01-tensor-map.md` 2). One scalar application (`fragment.h`,
   `convert.cu`); blocks correct MiniCPM weights until decided.
5. **QSA bypass**: keep q/k/v/o + norms + rotary + gate + softmax, skip group
   keys/scores/top-512, attend all previous tokens (`kern/qsa/`).
6. **Dataflow rewire (largest, but a simplification)**: single residual stream,
   two RMSNorms per layer, final norm; delete hc reads/writes/mixer and the
   PLE hook (`engine/core.cpp`, `run.cpp`; `kern/hc/`, `kern/ple/` unused).

Unchanged: `kern/gdn/` (section 3), MoE reference math (section 5),
attention Q/K/V/O + norms + rotary + gate (section 4), sampler.

## Checked by the orchestrator (2026-12-14), corrections first

- **CORRECTION, Gated DeltaNet output gate.** The two layers are NOT identical. Qwen4 builds the gated norm with
  `activation=config.output_gate_type or config.hidden_act` (qwen4_moe M:494-495), and the Qwen4 checkpoint sets
  `output_gate_type: "sigmoid"` (docs/spec/02 trap 9, row 10). Qwen3.5 / MiniCPM builds it with the default `"silu"`
  (Q5:603, Q5:215); MiniCPM's config has no `output_gate_type`. So the output gate is `weight * norm(o) * silu(z)` for
  MiniCPM and `weight * norm(o) * sigmoid(z)` for Qwen4: src/kern/gdn needs the SiLU form.
- Rotary settings are the same in both configs (theta 1e7, partial rotary 0.25, interleaved mrope [11, 11, 10]).
- Settled from compressed-tensors' own source (`nibbler-ref\compressed-tensors`): nibble order is element 2i in the
  low nibble, 2i+1 in the high (`helpers.py:412`, unpack `:436-440`), as in modelopt; the modelopt converter keeps
  the codes and the E4M3 block scales and inverts the per-tensor scales: `weight_global_scale = 1 / weight_scale_2`,
  `input_global_scale = 1 / input_scale` (`modelopt_nvfp4_test.py:43-63`). Measured on this checkpoint: layer 0
  expert 0 `weight_global_scale` 30080 / 31104, shared expert 8576 / 13248, i.e. 2688 / amax. Dequant:
  `w = e2m1(code) * e4m3(weight_scale) / weight_global_scale`.
