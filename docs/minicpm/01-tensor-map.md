# MiniCPM-V 4.7 text backbone: tensor map against Nibbler's Qwen4 checkpoint

Scope: the TEXT backbone only (`model.language_model.*`, `lm_head`). Vision
(`model.vision_tower.*`) is out of scope. No `mtp.*`, resampler, merger or
`model.mtp` tensors exist in either header.

Inputs (all read-only): `C:\Users\you\src\nibbler-ref\minicpm\nvfp4-shard1.header.json`
(layers 0-34), `.../nvfp4-shard2.header.json` (layers 35-39, `lm_head`,
`model.language_model.norm`; verified by direct lookup of layer-0/34 vs
layer-35/39 expert tensors), `nvfp4-config.json`, `nvfp4-recipe.yaml`,
`config.json`, `model.safetensors.index.json`, Nibbler's
`docs/spec/tensors-main.patterns.txt`, and the transformers sources
`qwen3_5_moe/modeling_qwen3_5_moe.py` (MiniCPM's language backbone, 2221 lines)
and `minicpmv4_7/modeling_minicpmv4_7.py` (wrapper: `language_model =
AutoModel.from_config(config.text_config)`, line 603; plain `lm_head`, line
1297; no embedding rescale anywhere in the file).

Execution note: `tools/minicpm/map_tensors.py` (standard library only) prints
the table of section 1 and the totals of section 4 from the two headers. This
lane cannot execute interpreters (the run was denied), so the script is
provided UNRUN; the table below was built by hand from the same headers with
targeted lookups, and the totals are arithmetic from the verified
dtype/shape/count of each kind. Anything the script would count exactly
(counts per kind) is marked as hand-verified below.

## 1. Kind table

`{L}` = layer 0..39, `{E}` = expert 0..255. Counts: 40 layers everywhere;
256 experts per layer (expert 0 and expert 255 verified present in layers 0 and
39; shared experts verified in layers 0 and 19); 30 `linear_attn` layers and 10
`self_attn` layers (full-attention layers 3, 7, ..., 39, from the config
`layer_types` and the `nvfp4-config.json` ignore list, which enumerates every
layer). dtypes/shapes below are the header values, one example per kind.

| MiniCPM name pattern | dtype | shape | count | Nibbler counterpart | status |
| --- | --- | --- | --- | --- | --- |
| `lm_head.weight` | BF16 | 248144x2048 | 1 | `lm_head.weight` | reshaped: 248144 rows vs 248320 (vocab) |
| `model.language_model.embed_tokens.weight` | BF16 | 248144x2048 | 1 | `model.language_model.embed_tokens.weight` | reshaped: 248144 rows vs 248320 (vocab) |
| `model.language_model.norm.weight` | BF16 | 2048 | 1 | none | only in MiniCPM (final RMS norm; Qwen4 ends in the `hyper_connection_mixer` read) |
| `model.language_model.layers.{L}.input_layernorm.weight` | BF16 | 2048 | 40 | none | only in MiniCPM (Qwen4 has no per-block norms; 81 `hc_norm` gains instead) |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | BF16 | 2048 | 40 | none | only in MiniCPM |
| `...layers.{L}.linear_attn.in_proj_qkv.weight` | BF16 | 8192x2048 | 30 | same name | same |
| `...linear_attn.in_proj_z.weight` | BF16 | 4096x2048 | 30 | same name | same |
| `...linear_attn.in_proj_b.weight` | BF16 | 32x2048 | 30 | same name | same |
| `...linear_attn.in_proj_a.weight` | BF16 | 32x2048 | 30 | same name | same |
| `...linear_attn.conv1d.weight` | BF16 | 8192x1x4 | 30 | same name | same |
| `...linear_attn.dt_bias` | BF16 | 32 | 30 | same name (also suffix-less in Nibbler) | same |
| `...linear_attn.A_log` | BF16 | 32 | 30 | same name | same |
| `...linear_attn.norm.weight` | BF16 | 128 | 30 | same name | same |
| `...linear_attn.out_proj.weight` | BF16 | 2048x4096 | 30 | same name | same |
| `...layers.{L}.self_attn.q_proj.weight` | BF16 | 8192x2048 | 10 | same name | same (rows 0..4095 query, 4096..8191 output gate, both) |
| `...self_attn.k_proj.weight` | BF16 | 512x2048 | 10 | same name | same |
| `...self_attn.v_proj.weight` | BF16 | 512x2048 | 10 | same name | same |
| `...self_attn.o_proj.weight` | BF16 | 2048x4096 | 10 | same name | same |
| `...self_attn.q_norm.weight` | BF16 | 256 | 10 | same name | same |
| `...self_attn.k_norm.weight` | BF16 | 256 | 10 | same name | same |
| `...layers.{L}.mlp.gate.weight` | BF16 | 256x2048 | 40 | same name | same |
| `...mlp.shared_expert_gate.weight` | BF16 | 1x2048 | 40 | same name | same |
| `...mlp.experts.{E}.gate_proj.weight_packed` | U8 | 512x1024 | 10240 | `...gate_proj.weight` | renamed: `_packed` suffix; same code bytes |
| `...experts.{E}.gate_proj.weight_scale` | F8_E4M3 | 512x128 | 10240 | `...gate_proj.weight_scale` | same |
| `...experts.{E}.gate_proj.weight_global_scale` | F32 | scalar | 10240 | `...gate_proj.weight_scale_2` | renamed; global-scale meaning NOT settled (section 2) |
| `...experts.{E}.up_proj.weight_packed` | U8 | 512x1024 | 10240 | `...up_proj.weight` | renamed, as gate |
| `...experts.{E}.up_proj.weight_scale` | F8_E4M3 | 512x128 | 10240 | `...up_proj.weight_scale` | same |
| `...experts.{E}.up_proj.weight_global_scale` | F32 | scalar | 10240 | `...up_proj.weight_scale_2` | renamed, NOT settled |
| `...experts.{E}.down_proj.weight_packed` | U8 | 2048x256 | 10240 | `...down_proj.weight` | renamed, as gate |
| `...experts.{E}.down_proj.weight_scale` | F8_E4M3 | 2048x32 | 10240 | `...down_proj.weight_scale` | same |
| `...experts.{E}.down_proj.weight_global_scale` | F32 | scalar | 10240 | `...down_proj.weight_scale_2` | renamed, NOT settled |
| `...mlp.shared_expert.gate_proj.weight_packed` | U8 | 512x1024 | 40 | `...shared_expert.gate_proj.weight` (BF16 512x2048) | renamed storage: NVFP4-packed here, BF16 there |
| `...shared_expert.gate_proj.weight_scale` | F8_E4M3 | 512x128 | 40 | none (BF16, no scales) | renamed storage |
| `...shared_expert.gate_proj.weight_global_scale` | F32 | scalar | 40 | none | renamed storage |
| `...mlp.shared_expert.up_proj.weight_packed` | U8 | 512x1024 | 40 | `...shared_expert.up_proj.weight` (BF16) | renamed storage |
| `...shared_expert.up_proj.weight_scale` | F8_E4M3 | 512x128 | 40 | none | renamed storage |
| `...shared_expert.up_proj.weight_global_scale` | F32 | scalar | 40 | none | renamed storage |
| `...mlp.shared_expert.down_proj.weight_packed` | U8 | 2048x256 | 40 | `...shared_expert.down_proj.weight` (BF16 2048x512) | renamed storage |
| `...shared_expert.down_proj.weight_scale` | F8_E4M3 | 2048x32 | 40 | none | renamed storage |
| `...shared_expert.down_proj.weight_global_scale` | F32 | scalar | 40 | none | renamed storage |

Deliberately absent from MiniCPM (only in Qwen4/Nibbler): all 81
`hyper_connection_mixer` / `attn_hyper_connection` / `mlp_hyper_connection`
tensors (686,047,232 B, `tensors-main.patterns.txt:6-12,39-42,86-92`);
`layers.{1}.ple.*` incl. the 128-shard n-gram table (20,480,458,752 B +
~42 MB small tensors, `patterns:43-53`); `self_attn.indexer.*` in the 10 full
layers (57,148,928 B/layer, 571,489,280 B total, `patterns:54-56`);
`mtp.*` (Nibbler skips it at load, `src/load/plan.cpp:137`).

No biases anywhere in the MiniCPM text backbone (no `.bias` under
`model.language_model` in either header). `dt_bias`/`A_log` carry no `.weight`
suffix in both checkpoints.

## 2. The 4-bit format, exactly

Nibbler (modelopt, from `docs/spec/05-nvfp4.md`): per matrix, `weight` U8
`[R, C/2]` with the LOW nibble = even column (`05` 4.2 W1); `weight_scale`
E4M3 `[R, C/16]`, one scale per 16 consecutive INPUT columns, row-major
(`05` 3.1, 4.2); `weight_scale_2` F32 scalar multiplies (`05` 4.2 W4-W5:
`W = q * s * g`, decode order `fl32(s*g)` then `fl32(q*d)`);
`input_scale` F32 scalar = calibrated activation maximum / 2688, used only by
W4A4 back ends (`05` 4.4).

MiniCPM (compressed-tensors, from the files in hand): per matrix,
`weight_packed` U8 `[R, C/2]`, `weight_scale` F8_E4M3 `[R, C/16]`,
`weight_global_scale` F32 scalar; NO `input_scale` and NO
`input_global_scale` tensors anywhere in either header (searched both).
Config facts: `nvfp4-config.json:24` `"format": "nvfp4-pack-quantized"`;
`:25` `"input_activations": null`; `:35-48` weights `num_bits 4`,
`group_size 16`, `scale_dtype "torch.float8_e4m3fn"`, `strategy
"tensor_group"`, `symmetric true`, `actorder/block_structure null`;
`:27-33` targets = routed `experts.{gate,up,down}_proj` plus
`shared_expert.{gate,up,down}_proj`; `nvfp4-recipe.yaml:8` scheme
`NVFP4A16` (4-bit weights, 16-bit activations); recipe `:6-7` ignore =
`lm_head, embed_tokens, self_attn, linear_attn, mlp.gate,
shared_expert_gate, norm, vision_tower, merger`.

NOT settled by the files in hand (no compressed-tensors source or doc is
among the inputs; the transformers files do not define the packing):

- Nibble order of `weight_packed`: low-nibble-first (modelopt order, `05`
  4.2 W1) or high-nibble-first is NOT decidable from `[R, C/2]` shapes alone.
  The 36-byte interleaved sub-block order some runtimes use is NOT present in
  the file: the stored tensors are plain `[R, K/2]` + `[R, K/16]`.
- Memory layout of `weight_scale`: `[512,128]`/`[2048,32]` is consistent with
  row-major, one scale per 16 consecutive input columns (as modelopt), but a
  transposed or grouped layout with the same shape is not ruled out by a
  header.
- `weight_global_scale` semantics: whether the F32 scalar is the multiplier
  `g` (as `weight_scale_2` is in `05` 4.2) or its reciprocal is NOT stated in
  `nvfp4-config.json` or the recipe. The name differs from `weight_scale_2`;
  do not assume equality.
- The runtime activation form: NVFP4A16 declares 16-bit expert inputs, so no
  activation quantiser is needed; nothing in the files contradicts that.

What IS settled: same block size (16), same code/scale dtypes and shapes as
modelopt NVFP4, symmetric, E4M3 scales, one F32 scalar per matrix, and no
stored activation scales.

## 3. Which modules stay BF16

Rule: everything the quantiser targets is 4-bit (the 6 module patterns of
section 1: 3 routed + 3 shared-expert projections); everything else stays
BF16. The config's ignore list (`nvfp4-config.json:53ff`, text entries
`:222-491`) enumerates per layer: `linear_attn.{out_proj, in_proj_qkv,
in_proj_z, in_proj_b, in_proj_a}`, `self_attn.{q,k,v,o}_proj`, `mlp.gate`,
`mlp.shared_expert_gate` (recipe `:6` adds the broad prefixes, incl. `norm`,
`lm_head`, `embed_tokens`, `vision_tower`, `merger`). Not ignored but also not
targeted, hence BF16 as stored in the headers: `conv1d`, `dt_bias`, `A_log`,
`linear_attn.norm`, `self_attn.q_norm/k_norm`, both layernorms, final `norm`,
`embed_tokens`, `lm_head`. Header dtypes confirm: every non-target text tensor
is BF16; every target is `weight_packed`/`weight_scale`/`weight_global_scale`.

## 4. Byte totals by status (text backbone)

Per-kind sizes from the verified dtype/shape/count values:

| status | bytes | GiB | what |
| --- | --- | --- | --- |
| same | 2,610,484,480 | 2.432 | GDN BF16 2,023,107,840 (30 x 67,436,928) + full-attn BF16 545,269,760 (10 x 54,526,976) + router 41,943,040 + shared gate 163,840 |
| renamed (storage) | 18,190,295,520 | 16.941 | routed experts 18,119,516,160 (10240 x 1,769,484) + shared experts 70,779,360 (40 x 1,769,484) |
| reshaped (vocab rows) | 2,032,795,648 | 1.893 | embed 1,016,397,824 + head 1,016,397,824 (248144 x 2048 BF16 each) |
| only in MiniCPM | 331,776 | 0.0003 | input+post layernorms 327,680 + final norm 4,096 |
| TOTAL backbone | 22,833,907,424 | 21.266 | |

One expert = 1,572,864 code bytes + 196,608 scale bytes + 12 scalar bytes =
1,769,484 B (4.5 bit/weight, as modelopt). For comparison, the Qwen4-only
structures these replace/extend: hyper-connections 686,047,232 B, n-gram
table 20,480,458,752 B, indexer 571,489,280 B.

## Settled after this map was written (orchestrator, 2026-12-14)

The three open format questions are settled; see the last section of 02-math-differences.md: low nibble first,
block scales unchanged, `weight_global_scale = 1 / weight_scale_2`.
