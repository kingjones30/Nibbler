# 03 — engine port to MiniCPM-V 4.7 text (M1)

M1 runs the MiniCPM-V 4.7 35B-A3B TEXT backbone on the GPU — one prefill plus greedy one-token decode,
no drafter — and agrees with `tools/ref/minicpm_forward_ref.py`. Vision, the DSpark drafter, the tokenizer
and the HTTP server are later tasks and are untouched.

## What the test does

`tests/minicpm/minicpm_forward_tests.exe --model-dir DIR --ids 760,6511,314,9338,369` (new component
`tests/minicpm`, wired into `components.cmake` with that one line):

- loads the checkpoint through `src/load` with an empty drafter dir (no drafter folder needed),
- refs the `text_config` kind check (`MiniCPMV4_7ForConditionalGeneration` / `qwen3_5_moe_text`),
- runs the prompt as one prefill through the plain residual dataflow (input_layernorm → block →
  post_attention_layernorm → MoE, final norm, lm_head; no hyper-connections, no PLE, no n-gram memory),
- Gated DeltaNet layers use the engine's `gdn::chunk` (state kept across calls, so decode steps continue it)
  with the SiLU output gate; full-attention layers use dense causal attention over all cells (correct to
  8,192; no QSA indexer, no budget, no top-512),
- MoE runs per-expert `kern::prod_rows` with each matrix's own inverted scale (routed gate and up global
  scales differ, so no fused gate_up form anywhere; the shared expert is three separate NVFP4 products plus
  the scalar sigmoid gate outside the top-8 renorm), router top-8/renorm in float64 on the host,
- prints per-layer RMS of the last token, the top-10 ids/logits/log-probs (same numeric format as the
  reference; the trailing glyph comes from a decode-only read of the checkpoint's `tokenizer.json`), then
  16 greedy decode ids, `RESULT PASS`, exit 0.

## What changed, file by file

- `src/model/model.h` — new `enum class Kind { qwen4, minicpm }`, `TextConfig::kind` (defaults qwen4).
- `src/model/config.cpp` — kind decided from root `architectures` + `text_config.model_type`; for MiniCPM
  the Qwen4-only keys (`hc_*`, `ple_*`, `indexer_*`, `ple_layer_ids`) are not required and keep their
  zero defaults; the Qwen4 path reads exactly what it read before.
- `src/load/plan.cpp` — expert names accept `weight_packed` / `weight_global_scale` (kind-neutral:
  Qwen4 names match as before); new per-layer shared-expert regions (`shared_codes/scales/scale2`) parsed
  from `mlp.shared_expert.{gate,up,down}_proj.{weight_packed,weight_scale,weight_global_scale}`; the
  input_scale requirement and its region apply to Qwen4 only (MiniCPM has none); no n-gram tensors expected
  when `split_ngram_parts` is 0.
- `src/load/loader.h`, `loader.cpp` — new regions + `Weights::shared(layer, proj)`; zero-byte mapped
  regions are skipped at alloc; after load, MiniCPM scale values are inverted once (host copies and device
  buffers: `1 / weight_global_scale`), so the engine keeps multiplying by scale2; `Weights::matrix` also
  resolves the packed/global_scale name pair.
- `src/kern/gdn/gdn.h`, `gdn.cu` — `Layer::silu_gate` (default false): the gated output norm uses
  `x * sigmoid(x)` when set (MiniCPM), `sigmoid` otherwise (Qwen4, operations unchanged). The conv SiLU and
  every other gate are identical in both models and shared.
- `tests/minicpm/` (new) — `mc_kernels.h/.cu` (rmsnorm, rotary+q/k-norms, dense attention, gates,
  gather/scatter) + `minicpm_forward_tests.cpp` (load, layer loop, host router/top-k, printout).
- `components.cmake` — one line: `tests/minicpm`.
- Untouched on purpose: HC/PLE/QSA/vision/drafter/tokenizer/server/Core graphs, all kernel arithmetic
  except the one gate branch, every existing test.

## Left for later

- Core/graph integration (windows, chunks, KV pages, snapshots) on the plain-residual + dense-attention
  dataflow; per-layer norms and the final norm as engine buffers; vocab constant 248144 at the call sites
  that still hard-code 248320 (head, HC embed ids, draft screen, tokenizer); long-context attention speed;
  fused MoE kernels with separate gate/up scales (the test runs one product per expert matrix — correct
  but ~10 min for the 5+16 run); drafter-off engine start-up (Core still requires its folders); the
  DSpark drafter, vision tower, real tokenizer, HTTP.
