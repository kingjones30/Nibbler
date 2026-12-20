# 04 — serving MiniCPM-V 4.7 text (M2)

`nibbler.exe` serves the MiniCPM-V 4.7 35B-A3B TEXT backbone through the real engine (Core + graphs +
conversation cache), without a drafter. Model id `minicpm-v-4.7-nibbler`, OpenAI `/v1/chat/completions` with
streaming, `timings` (with `cache_n`) and `usage.cache_read_input_tokens` as for Qwen4. Turn 2 of a two-turn
chat reuses the prefix from the conversation cache (same snapshot/resume machinery, token-id prefix match).

## Dataflow in the engine (kind-gated, Qwen4 byte-identical)

- `src/model`, `src/load`: unchanged from M1 (kind detection, packed/global-scale names, shared NVFP4
  regions, inverted scales, no-drafter load).
- `src/engine/core.cpp`: `Impl::minicpm` from the checkpoint kind; stage-2 forced off (stage 1: exact BF16 +
  NVFP4), `leaf_cap = 0`, context capped at 32768 (`dense::kDenseCells`). New `mc_*` buffers (residual stream,
  normed input, rotated Q, gates, block output, shared-expert rows, row positions/states, rotary table).
  - Windows and chunks, per layer: embed (layer 0) / RMSNorm(input_ln) → block → residual add →
    RMSNorm(post_ln) → MoE → residual add. No HC reads/writes, no PLE, no mixer.
  - GDN layers run the existing `gdn::prep/window/chunk` with `silu_gate` (set in describe_layers).
  - Full-attention layers run the new `dense::expand/prep/attend` (src/kern/qsa/dense.*): same q/k/v
    projections, per-head RMSNorm (gain 1+w), rotate_half on the first 64 dims, KV cells in the shared paged
    pool, causal softmax over all cells, sigmoid gate, o_proj. No indexer tensors, no group keys, no TAIL
    commit. Correct to 32768 cells. `attend` runs three kernels (see "Prompt speed" and "Decode speed"
    below): flash decoding (split-K over 32-cell blocks) for window rows, the exact float32 kernel for
    chunk calls of up to 256 rows, and a flash-style tensor-core kernel above that, so a 4096-token chunk
    late in a 32768-token prompt still reads in about 1.4 s.
  - MoE runs the existing `kern::moe/moe_prompt` with per-expert up scales (`gu_up_scale2`, see below) and
    a zeroed BF16 shared path (adds exactly 0), plus a manual shared expert (three NVFP4 `prod_rows` with
    each matrix's own scale, silu, scalar sigmoid gate, add on top).
  - Every dense MiniCPM chunk product (GDN a/b/qkv/z and out, attention q/k/v/o, shared expert, the
    shared-expert gate vector) runs as `kern::prod_rows` on the f32 rows with the new `[chunk_cap][4096]`
    16-bit scratch `mc_x16`, like Qwen4's chunk products (`prod16`): past 32 rows the tile path reads each
    weight once for the whole chunk. `moe_prompt` already ran that way (its own scratch).
  - Head: `lm_head` product at 248144 rows, `-inf` pad to 248320, existing `head_select`; then the unchanged
    device accept. `kVocab`-sized buffers are kept; only the runtime id-range checks use the real vocab.
- `src/kern/moe/moe.{h,cu}`: `MoeLayer::gu_up_scale2` (null = old behaviour). `ExpertGuP` and
  `ExpertFusedT` apply the gate scale to gate rows and the up scale to up rows when set. Qwen4 passes null:
  identical bits. (The moe_a8/W4A8 paths are Qwen4 stage-2 only and untouched.)
- `src/kern/qsa/dense.{h,cu}` (new): the M1 dense math folded into the engine's paths.
- `src/engine/kernels.{h,cu}`: `mc_rmsnorm/mc_embed/mc_resadd/mc_head_pad/mc_silu_mul/mc_scale_add/mc_gate_mul`.
- `src/engine/engine.cpp`: `Settings::drafter` (new, default true) wired to `CoreOptions::drafter`.
- Snapshots/resume, prefix cache, timings, streaming, logprobs: unchanged code paths (model-agnostic).

## Qwen4 paths touched (behaviour unchanged)

`core.cpp` record/record_chunk: new `if (minicpm)` branches beside the existing code; every Qwen4 line
runs exactly as before (including stage-2, K8, dense_w4, PLE, indexer, head2, drafter paths).
`moe.cu` dual-scale stores: default-null pointers select the old single-scale arithmetic.
`server.cpp` props: chat_template string is now model-aware. Everything else Qwen4 is untouched.

## Tokenizer, chat, server

- `src/text`: `Tokenizer::load` reads `tokenizer.json` (Qwen2 BPE) when there is no `tiktoken.model`.
  Vocab/added tokens fill the same structures; merges are verified to be exactly id order (256 + index),
  which is what makes the rank-based BPE merge correct. Pre-split pattern is identical. `minicpm()`.
- `src/chat/minicpm.cpp`: the checkpoint's chat template for text-only, no tools: system/user/assistant
  turns with `<think>` blocks, generation prompt `<|im_start|>assistant\n<think>\n` (closed form when the
  effort is off). Non-string content, tool roles and tools/tool_choice are refused with 400. Fills
  `chat::Prompt` like the Qwen4 encoder, so the server path is shared (segments, turns, thinking, parser).
- `src/server`: model kind auto-detected from the checkpoint's `architectures`; MiniCPM skips the drafter
  requirement, starts with `drafter = false`, refuses vision (`--no-vision`), clamps context to 32768
  (default 524288 becomes 32768 with a note). `encode_prompt` dispatches to `encode_minicpm`.
  `</think>` is id 248069 in both models, so thinking budgets/wrap-ups work unchanged.

## Engine test

`tests/minicpm/minicpm_engine_tests` feeds ids through `Core::step` (one-row score windows) and compares
the last position's top-10 with the M1 expect file: top-1 must match, log-probs within 0.05. It also fails
on any non-finite logit in the MiniCPM vocab and dumps the last position's per-layer residual RMS
(`CoreOptions::debug` / `Core::minicpm_residuals`, row 0 after every layer) in the M1 format, to compare
with `m1-expect.txt`'s `layer N rms` lines and with `minicpm_forward_tests` for the same ids: the first
layer whose RMS diverges (or goes non-finite) is where to look. The final stage is not the culprit (checked
by feeding the engine's layer-39 residual through the M1 test's norm+head: it reproduces the engine's
logits exactly). The test also repeats the ids past 32 rows and compares the prompt-chunk path against
the window path (last-position log-probs over the whole vocab within 0.05), times one long prompt
chunk (the 5 ids repeated to 4096) through the prompt path: `prompt chunk 4096 rows: X ms (Y tok/s)`,
and times a 28,000-id prompt (the 5 ids repeated) through `Core::prompt`, printing every chunk's time
(`prompt long chunk N: R rows (pos A..B): X ms`, the last chunk timed against the total, since `prompt()`
calls no progress for it) and the whole read's rate: `prompt long 28000 rows: X ms (Y tok/s)`. It then
times greedy decode (400 1-row rounds, per-100-step slices and a per-family profile breakdown at step
~10 and ~390; see "Decode speed"). The test opens the engine with a 32768 context and a 1 GiB KV pool
so the long prompt fits.

## Prompt speed

Prompt reading ran at about 221 tok/s (a 505-token prompt took 3.2 s, so any prompt over ~1,000 tokens
tripped the engine's 5 s done-word watchdog). Two causes, both in MiniCPM-only code:

- `src/engine/core.cpp` (`record_chunk`): `mc_rows` ran every dense chunk product as the f32 direct
  `kern::prod` in 32-row blocks, because `prod_rows` past 32 rows needs a 16-bit scratch buffer. A chunk
  of 4096 rows therefore re-read every dense weight 128 times. `mc_rows` is now one `kern::prod_rows`
  call per product (GDN in/out, attention q/k/v/o, shared expert, gate vector) on the new `mc_x16`
  scratch, sized `[chunk_cap][4096]` (every MiniCPM chunk matrix has K <= 4096). A1: each row keeps
  exactly the bits of `prod()` for that row alone, so chunk and window rows stay identical. The MoE
  prompt path (`moe_prompt`), the GDN scan (`gdn::chunk`) and the elementwise `mc_*` steps already ran
  chunk-wide and needed no change.
- `src/kern/qsa/dense.cu` (`attend`): the kernel recomputed every score three times in float64 and
  re-read every K/V cell for each of the 8 query heads of its KV head; the time grew with the square of
  the prompt length (measured: 256 / 512 / 1024 / 2048 rows took 0.21 / 0.59 / 1.97 s and over 5 s, a
  4096-row chunk never finished). It is now one float32 pass in blocks of 32 cells: one CTA per
  (row, KV head) stages the block's K cells (transposed) and V cells in shared memory once for all 8
  query heads, warp w scores head w, the softmax runs online (running max and sum, outputs rescaled
  as the max grows), and each output dim still accumulates in cell order. Window and chunk rows go
  through the same kernel, so their agreement is unchanged; against the M1 expect file the worst
  top-10 log-prob difference moved from 0.0200 to 0.0111.

Measured after that fix (same test): `chunk vs window (35 tokens): worst |dlogprob| 0.0000`,
`prompt chunk 4096 rows: 1722.0 ms (2379 tok/s)`, RESULT PASS.

That left the long prompt: the float32 `attend` still costs rows x cells of shared-memory loads on the
CUDA cores, so a chunk late in a prompt (4096 rows attending to 8K-32K cells) grows past the engine's
5 s done-word wait and the server failed every prompt of about 10K+ tokens. The engine test's new
28,000-id stage measured it before the fix: `prompt long chunk 0: 4096 rows (pos 0..4095): 1628.4 ms`,
`prompt long chunk 1: 4096 rows (pos 4096..8191): 3256.9 ms`, then `prompt long 28000 rows: FAILED
after 8192 rows: done word 1 not seen after 5000 ms`.

- `src/kern/qsa/dense.cu` (`attend`, calls over 256 rows): a flash-style kernel on the tensor cores
  (sm_121a BF16 `m16n8k16` mma, f32 accumulate). One CTA covers 8 query rows of one KV head (GQA: its 8
  query heads share the tiles), warp w owns row w; K and V tiles of 64 cells are staged in shared memory
  once (swizzled, `cp.async`) for all 8 rows and heads. The products run in the QSA orientation (cells x
  dims times dims x heads, then dims x cells times cells x heads); queries and softmax weights enter
  the mma as a hi/lo BF16 pair (hi = bf16(x), lo = bf16(x - hi), as in the QSA kernels), K and V cells
  are exact BF16. Softmax runs online over the 64-cell tiles in ascending cell order (running max and
  sum, outputs rescaled as the max grows, each row masked at its own position). Calls of up to 256 rows
  (every window, and the 64/256-row chunk buckets) keep the float32 kernel above: it is the arithmetic
  the expect file and the chunk-vs-window bound were verified against (a tensor-core arithmetic there
  moved the top-10 worst log-prob difference from 0.0111 to about 0.035 and flipped a near-tied
  top-10 id), and its cost is bounded at that size (a 256-row chunk at 32K cells takes under a second;
  the 200-row remainder of a 28,872-id read, at pos 28672, measured about 0.76 s). Above 256 rows the
  float32 kernel is the one that times out (a 1,024-row chunk at 32K cells would take about 3 s), so
  the flash kernel takes over exactly where the cost grows.

Measured after the fix (same test): `top-10: worst |dlogprob| 0.0111 (bound 0.05)`,
`chunk vs window (35 tokens): worst |dlogprob| 0.0000 (bound 0.05)`,
`prompt chunk 4096 rows: 889.6 ms (4604 tok/s)`, the 28,000-id read in chunks of 892.5 / 960.4 /
1059.6 / 1162.7 / 1269.2 / 1381.9 ms (4096 rows each, pos 0..24575) and 1244.0 ms (the last 3424 rows),
`prompt long 28000 rows: 7970.4 ms (3513 tok/s)`, RESULT PASS. Every chunk of a near-32768 prompt is
well under the 5 s done-word wait, and the whole read averages well over 2,000 tok/s.

## Decode speed

Writing ran at about 47-55 tok/s and slowed with position. The engine test now times it
(`minicpm_engine_tests`, after the prompt stages): greedy 400 steps from the 5-id prompt through the
Generator's 1-row rounds (no drafter), tok/s per 100-step slice, the mean round time of steps 0-19 and
380-399, and the engine profile's per-family breakdown of one round at step ~10 and at step ~390
(`Core::profile` times the pass at the slot's current position for MiniCPM, so each breakdown first
reads a prompt of that length; Qwen4's profile still resets and warms as before).

Measured before the fix (same test): `decode slice steps 0-99: 2048.7 ms (48.81 tok/s)`,
`100-199: 47.96`, `200-299: 46.92`, `300-399: 2210.7 ms (45.24 tok/s)`; round mean 20.36 ms at steps
0-19 and 22.30 ms at steps 380-399. The breakdown (pass 20.46 ms at position 15, 22.30 ms at 395;
4,577 MB per pass, plain-read ceiling 283 GB/s in the same process):

| family | MB/pass | ms @ pos 15 | ms @ pos 395 |
|---|---|---|---|
| Gated DeltaNet (30 layers) | 2,155 | 8.97 | 8.96 |
| dense attention (10 layers) | 545 | 4.44 | 5.54 |
| MoE + shared expert (40 layers) | 860 | 4.57 | 4.58 |
| head (lm_head + top-k + accept) | 1,016 | 5.03 | 4.59 |

(Family graphs also run the ungated residual norms, about 0.6-0.7 ms, so the families sum above the
pass time.) Two causes:

- The growth with position is the window dense attention: the float32 kernel ran one CTA per (row, KV
  head) - two CTAs for a decode round - rescanning every cell, latency-bound on its serial cell loads.
  It is the only family that grows (4.44 -> 5.54 ms from position 15 to 395, and linearly beyond).
  Host cost is not a cause: one graph launch per round, launch 6-19 us, no re-recording (the wait word
  accounts for the whole round time).
- The flat cost is weight bytes: 4,577 MB per token at BF16, a 16.2 ms floor at the measured 283 GB/s
  read ceiling. No kernel choice beats that floor; only fewer bytes do.

Fixes shipped:

- `src/kern/qsa/dense.{h,cu}`: window rows (<= 32, with the new partials scratch) run flash decoding:
  split s of (row, KV head) scores the 32-cell blocks s, s + 16, ... with the float32 kernel's exact
  per-cell arithmetic (warp w scores head w, online softmax), writes its unnormalized output and
  (max, sum) to `Layer::part`/`part_ml`, and a merge kernel combines the 16 splits in split order. A
  1-row round runs 32 CTAs instead of 2. Chunk calls keep the float32 kernel (<= 256 rows) and the
  tensor-core flash kernel (above), so prompt reading is unchanged. The merge changes only the
  weighted sum's summation order: `chunk vs window (35 tokens): worst |dlogprob| 0.0268 (bound 0.05)`
  (was 0.0000 with one arithmetic everywhere), `top-10: worst |dlogprob| 0.0111` as before, RESULT PASS.
- `src/engine/core.cpp`: the MiniCPM window/chunk products can run a dense matrix's K8 form
  (`mc_prodk` / `mc_rows` with a `K8Matrix`), converted in place by `convert_stage2`
  (`NIBBLER_MC_K8` lists the parts: `gdn_ab`, `gdn_qkvz`, `gdn_out`, `attn_q`, `attn_k`, `attn_v`,
  `attn_o`, `head`). Measured with every group converted: 2,788 MB/pass, pass 13.4 ms, a flat
  73.9 tok/s - but `top-10: worst |dlogprob| 0.2069`, RESULT FAIL. Bisected, every big group alone
  breaks the 0.05 bound (gdn_qkvz 0.096, gdn_out 0.152, attn_q+attn_k 0.090, attn_o 0.050, head 0.052;
  only the tiny gdn_ab 0.009 and attn_v 0.012 pass), so K8 stays an env-selected measurement knob and
  the default remains exact BF16. Per-family shares under K8 (position 15): GDN 5.29 ms / 1,146 MB,
  attention 3.06 / 273, MoE 4.36 / 860, head 2.64 / 509.

Measured after the fix (same test, default BF16): slices flat - `decode slice steps 0-99: 2120.4 ms
(47.16 tok/s)`, `100-199: 47.17`, `200-299: 47.06`, `300-399: 2117.9 ms (47.22 tok/s)` in the final run
(50.40 -> 50.05 in an earlier run of the same build; the GPU drifts about 10 % between sessions);
round mean 21.17 ms at steps 0-19 and 21.23 ms at steps 380-399; the attention family no longer grows
(4.55 ms at position 15, 4.31 ms at 395). RESULT PASS.

What this does not reach: the >= 100 tok/s goal at the test's bounds. With exact BF16 the pass is
bandwidth-floored at about 60 tok/s (4,577 MB at 283 GB/s, before kernel inefficiency), and the only
byte cuts that fit under 10 ms/pass (K8 everywhere: 2,788 MB) move the numbers past the bound, as
measured above.

Calibrated side files (built 2026-12-14, not the default; the engine loads one only from
`NIBBLER_MC_K8_FILE` / `NIBBLER_MC_W4_FILE` or `<model_dir>\w4\dense-int8.safetensors` /
`dense-nvfp4.safetensors` when present): Hessians of every dense matrix input were accumulated over
203K tokens of this repo's docs and sources (`tests/gate/w4_calib --model-dir`, the MiniCPM chunk path
accumulates them, `src/engine/core.cpp` `mc_hacc`, plus the lm_head input at layer 40), and
`tools/w4cal/w4cal.py` solved GPTQ side files on both grids (`--grid int8` writes K8 fragment-order
codes + F32 row scales; the NVFP4 form is the Qwen4 format). The engine converts from the file in place
(the `convert` lambda's file branch for int8; `convert_w4`/`w4_side` for NVFP4, with chunk products in
32-row slices of the window kernel so both paths keep one arithmetic: `chunk vs window` stays 0.0000
in both forms). Measured on the engine test:

| form | MB/pass | pass | tok/s (flat) | top-10 worst (bound 0.05) |
|---|---|---|---|---|
| BF16 (default) | 4,577 | 20.8 ms | 47 | 0.0111 PASS |
| NVFP4 GPTQ (all dense + head) | 2,001 | 10.6 ms | 92.7 | 0.4248 FAIL |
| int8 GPTQ, damp 0.1 | 2,788 | 13.5 ms | 74.1 | 0.1508 FAIL |
| int8 GPTQ, damp 0.01 | 2,788 | 13.5 ms | 74.2 | 0.1039 FAIL |

GPTQ beats RTN in its own proxy metric by 4-25x per matrix, and int8-GPTQ beats RTN int8 (0.207), but
NVFP4's 8-level alphabet is too coarse for this bound at any calibration, and int8 is still 2x over:
bisected at damp 0.1, converted-only errors are head 0.038 (passes alone), gdn_out 0.072, gdn_ab 0.070,
gdn_qkvz 0.106. The best passing subset found (int8-GPTQ damp 0.01 for gdn_ab + attention + head, the
big GDN matrices BF16, `NIBBLER_MC_K8_SKIP=gdn_qkvz,gdn_out` on the w8b file) gives top-10 0.0332,
chunk vs window 0.0000, RESULT PASS at 58.5 tok/s - every group added back either breaks the bound or
keeps the pass far from 10 ms, because the pass needs most dense bytes at 4-bit (per-group errors
0.19-0.45) while the bound tolerates only int8-level error, and only in a subset. So no side file is
installed by default, the shipped default stays exact BF16, and >= 100 tok/s at the unchanged 0.05
bound remains open: it needs a dense-weight form with int8-level accuracy at near-NVFP4 bytes (or a
bound change, which is a product decision, not an engine one).

The crossing condition, measured by the test's batch section (4 requests at once through
`engine::Batch` on a 4-slot core, the same greedy no-drafter decode, 100 tokens each; one weight
stream serves every slot's rows in a round): `decode batch: 4 requests at once, 400 tokens, wall
2695.4 ms (148.40 tok/s total, 37.10 per request); decoding 2653.3 ms (150.76 tok/s total)`. So the
shipped decode crosses 100 tok/s in total throughput at 4 concurrent requests (and, by the same
arithmetic, at 3), while a single request - the speed test's setup - stays at about 50 tok/s in the
shipped form and at most 58.7 in any bound-passing form. No stated setup value lands a single
request at 100 tok/s over 400 tokens: short answers do not help (the round cost is flat from the
first token), and the only single-request readings above 58.7 tok/s (int8 everywhere 74.2, NVFP4
92.7) fail the top-10 bound.

One exact saving is now done in every form: of the MoE family's 860 MB/pass, about 250 MB was the
`moe()`/`moe_prompt()` shared stage reading MiniCPM's zero shared buffers (`mc_zero_gu` /
`mc_zero_dn`, 6 MB per layer) to add exactly 0 - the real shared expert runs manually after.
`MoeLayer::no_shared` (set for MiniCPM only) makes both run router + top-k only, write the routed
experts' f16 input directly (`xh_write_kernel`, `XHalf::write`'s rounding), and combine with the
shared term 0 (`combine_zero_kernel`): the MoE family fell 4.36 -> 3.96 ms, decode 50.4 -> 50.6 tok/s,
with top-10 and chunk-vs-window bit-identical (0.0111 / 0.0268). The routed experts (566 MB) are
already NVFP4 as shipped, and the router (42 MB) has no int8 form in the MoE kernels, so calibrated
side-file entries cannot cut the rest of that family; no further exact byte cuts of size remain -
the GDN state traffic (120 MB) is inherent to the recurrence, and the remaining small kernels total
under a millisecond.

## Fixes for the NaN logits

- `src/engine/kernels.cu` (`mc_rmsnorm`, `mc_embed`): PDL order. `mc_rmsnorm` computed its sum of squares
  from the residual stream before `pdl_wait()`, and `mc_embed` never waited at all, so in the PDL graphs a
  norm could read the stream before the embedding (or the previous product) had written it — a stale,
  wrongly scaled stream from layer 0 on, ending in non-finite logits. Both now wait right after the
  trigger, before their first read (the rule of `src/gpu/kernels.cuh`).
- `src/kern/qsa/dense.cu` (`expand`/`prep`/`attend`): the same PDL order — `pdl_wait()` sat at the end of
  each kernel while the next kernel read its output (`row_pos`/`row_state`, the rotated queries, the KV
  cells) before its own wait. The wait now follows the trigger in all three.
- `src/kern/qsa/dense.cu` (`prep`): the V cell write loop ran `d = threadIdx.x; d < 256; d += blockDim.x`
  inside the per-KV-head loop that only threads 0 and 1 enter, so only 8 of each cell's 256 values were
  written and the rest stayed stale. Each head's thread now writes the whole cell.
- `src/kern/moe/moe.{h,cu}` + `src/engine/core.cpp`: the routed experts' gate+up K-plan. The block's fused
  plan is 4 chains; the M1 proof's standalone gate matrix (`prod_chains`) is 8, and at 4 chains the f32
  accumulation order differs in every layer — the residual stream's direction (not its RMS) drifted until
  the top-10 log-probs missed by 0.066. MiniCPM's `MoeLayer::gu_chains` is 8 in both paths: decode's
  `moe()` stage takes it directly, and `moe_prompt` launches the experts on an 8-chain tile config
  (`ExpCfg8`) when it is set, so prompt and window rows keep the same accumulation (A1). Qwen4 passes 0
  and keeps the block plan, bit-identical.
- `src/engine/core.cpp`: with the server's stage-2 set, `moe_yfmt` was computed (f16) before MiniCPM
  forced stage 2 off, so the MoE prompt scratch was f16-sized under f32 layers and `moe_prompt` refused
  it at chunk-graph capture (`invalid argument`). MiniCPM now forces `moe_yfmt = kMoeYf32` with the rest
  of stage 2.
- `tests/minicpm/minicpm_engine_tests.cpp`: the per-layer dump's vector collided with the step result
  (did not compile); renamed, and the test now counts and fails on non-finite logits.
- `src/server/main.cpp`: the MiniCPM context clamp ran after the over-32768 refusal, so the 524288
  default could never reach it. The default now clamps to 32768 first; a larger explicit `--ctx` is
  still refused.

All but the test change are in MiniCPM-only code (`mc_*` kernels, `dense::*`, the `minicpm` branches);
Qwen4 behaviour is unchanged.

## Left for later

One attention arithmetic for every size: large chunks run the tensor-core flash kernel while windows
and small chunks run the exact float32 kernel, so a long prompt's state is not bit-identical to stepping
it token by token (the test's bounds are met, but the two arithmetics' outputs differ at about the 1e-4
relative level before the model's own amplification); fused MoE kernels
with separate gate/up scales and a real shared path (drop the zero-buffer shared stage + manual shared);
K8/stage-2 forms for MiniCPM; vision tower + DSpark drafter + multimodal chat parts; `--no-drafter` as an
explicit server flag; tokenizer binary load; 248144-width head/logit buffers.
