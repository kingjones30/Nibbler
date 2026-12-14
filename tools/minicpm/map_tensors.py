"""map_tensors.py - tensor map for the MiniCPM-V 4.7 NVFP4 checkpoint (text backbone).

Reads the two safetensors JSON headers plus nothing else, groups tensors by
KIND (layer index -> {L}, expert index -> {E}), and prints one row per kind:
MiniCPM name pattern, dtype, shape, count, the Nibbler (Qwen4) counterpart and
a status. Then prints total bytes of the text backbone by status.

Standard library only. Run from the repo root:

    python -I tools/minicpm/map_tensors.py [shard1.json] [shard2.json]

Defaults point at the reference headers the map was built from.
"""

import json
import re
import sys

SHARD1 = r"C:\Users\you\src\nibbler-ref\minicpm\nvfp4-shard1.header.json"
SHARD2 = r"C:\Users\you\src\nibbler-ref\minicpm\nvfp4-shard2.header.json"

DTYPE_BYTES = {
    "BF16": 2, "F16": 2,
    "F32": 4, "U32": 4,
    "U8": 1, "F8_E4M3": 1,
    "I64": 8, "U64": 8, "F64": 8,
    "BOOL": 1,
}

# MiniCPM kind pattern -> (Nibbler counterpart pattern, status).
# Status: same | reshaped | renamed | only-minicpm | only-qwen4.
# "reshaped"/"renamed" say how in the note.
KIND_MAP = {
    # -- top level --
    "lm_head.weight": (
        "lm_head.weight", "reshaped",
        "same name; rows = vocab 248144 vs 248320 in Nibbler"),
    "model.language_model.embed_tokens.weight": (
        "model.language_model.embed_tokens.weight", "reshaped",
        "same name; rows = vocab 248144 vs 248320 in Nibbler"),
    "model.language_model.norm.weight": (
        "none", "only-minicpm",
        "final RMS norm; Qwen4 ends in the hyper_connection_mixer read"),
    # -- per-layer norms --
    "model.language_model.layers.{L}.input_layernorm.weight": (
        "none", "only-minicpm",
        "Qwen4 has no per-block norms; 81 hc_norm gains instead"),
    "model.language_model.layers.{L}.post_attention_layernorm.weight": (
        "none", "only-minicpm",
        "see input_layernorm"),
    # -- Gated DeltaNet (all 9 leaves identical in name, dtype, shape) --
    "model.language_model.layers.{L}.linear_attn.A_log": (
        "model.language_model.layers.{L}.linear_attn.A_log", "same", ""),
    "model.language_model.layers.{L}.linear_attn.conv1d.weight": (
        "model.language_model.layers.{L}.linear_attn.conv1d.weight", "same", ""),
    "model.language_model.layers.{L}.linear_attn.dt_bias": (
        "model.language_model.layers.{L}.linear_attn.dt_bias", "same",
        "stored without a .weight suffix in both checkpoints"),
    "model.language_model.layers.{L}.linear_attn.in_proj_a.weight": (
        "model.language_model.layers.{L}.linear_attn.in_proj_a.weight", "same", ""),
    "model.language_model.layers.{L}.linear_attn.in_proj_b.weight": (
        "model.language_model.layers.{L}.linear_attn.in_proj_b.weight", "same", ""),
    "model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight": (
        "model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight", "same", ""),
    "model.language_model.layers.{L}.linear_attn.in_proj_z.weight": (
        "model.language_model.layers.{L}.linear_attn.in_proj_z.weight", "same", ""),
    "model.language_model.layers.{L}.linear_attn.norm.weight": (
        "model.language_model.layers.{L}.linear_attn.norm.weight", "same", ""),
    "model.language_model.layers.{L}.linear_attn.out_proj.weight": (
        "model.language_model.layers.{L}.linear_attn.out_proj.weight", "same", ""),
    # -- full attention (6 of Qwen4's 9 leaves; no indexer.*) --
    "model.language_model.layers.{L}.self_attn.k_norm.weight": (
        "model.language_model.layers.{L}.self_attn.k_norm.weight", "same", ""),
    "model.language_model.layers.{L}.self_attn.k_proj.weight": (
        "model.language_model.layers.{L}.self_attn.k_proj.weight", "same", ""),
    "model.language_model.layers.{L}.self_attn.o_proj.weight": (
        "model.language_model.layers.{L}.self_attn.o_proj.weight", "same", ""),
    "model.language_model.layers.{L}.self_attn.q_norm.weight": (
        "model.language_model.layers.{L}.self_attn.q_norm.weight", "same", ""),
    "model.language_model.layers.{L}.self_attn.q_proj.weight": (
        "model.language_model.layers.{L}.self_attn.q_proj.weight", "same",
        "rows 0..4095 query, 4096..8191 output gate in both"),
    "model.language_model.layers.{L}.self_attn.v_proj.weight": (
        "model.language_model.layers.{L}.self_attn.v_proj.weight", "same", ""),
    # -- MoE dense --
    "model.language_model.layers.{L}.mlp.gate.weight": (
        "model.language_model.layers.{L}.mlp.gate.weight", "same", ""),
    "model.language_model.layers.{L}.mlp.shared_expert_gate.weight": (
        "model.language_model.layers.{L}.mlp.shared_expert_gate.weight", "same", ""),
    # -- routed experts: same code/scale shapes, modelopt-style names in Nibbler --
    "model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight_packed": (
        "model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight",
        "renamed", "U8 [512,1024] codes; Nibbler name drops _packed"),
    "model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight_scale": (
        "model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight_scale",
        "same", "F8_E4M3 [512,128] in both"),
    "model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight_global_scale": (
        "model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight_scale_2",
        "renamed", "F32 scalar in both; multiplier-vs-reciprocal NOT settled"),
    "model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight_packed": (
        "model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight",
        "renamed", "U8 [512,1024]; Nibbler name drops _packed"),
    "model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight_scale": (
        "model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight_scale",
        "same", "F8_E4M3 [512,128] in both"),
    "model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight_global_scale": (
        "model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight_scale_2",
        "renamed", "F32 scalar in both; multiplier-vs-reciprocal NOT settled"),
    "model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight_packed": (
        "model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight",
        "renamed", "U8 [2048,256]; Nibbler name drops _packed"),
    "model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight_scale": (
        "model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight_scale",
        "same", "F8_E4M3 [2048,32] in both"),
    "model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight_global_scale": (
        "model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight_scale_2",
        "renamed", "F32 scalar in both; multiplier-vs-reciprocal NOT settled"),
    # -- shared experts: BF16 in Nibbler, NVFP4-packed here --
    "model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight_packed": (
        "model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight",
        "renamed", "U8 [512,1024] here vs BF16 [512,2048] in Nibbler"),
    "model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight_scale": (
        "none (BF16, no scales)", "renamed",
        "F8_E4M3 [512,128] here; Nibbler holds one BF16 matrix"),
    "model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight_global_scale": (
        "none (BF16, no scales)", "renamed", "F32 scalar here"),
    "model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight_packed": (
        "model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight",
        "renamed", "U8 [512,1024] here vs BF16 [512,2048] in Nibbler"),
    "model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight_scale": (
        "none (BF16, no scales)", "renamed",
        "F8_E4M3 [512,128] here; Nibbler holds one BF16 matrix"),
    "model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight_global_scale": (
        "none (BF16, no scales)", "renamed", "F32 scalar here"),
    "model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight_packed": (
        "model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight",
        "renamed", "U8 [2048,256] here vs BF16 [2048,512] in Nibbler"),
    "model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight_scale": (
        "none (BF16, no scales)", "renamed",
        "F8_E4M3 [2048,32] here; Nibbler holds one BF16 matrix"),
    "model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight_global_scale": (
        "none (BF16, no scales)", "renamed", "F32 scalar here"),
}

TEXT_PREFIXES = ("model.language_model.", "lm_head")


def kind_of(name):
    """Collapse layer/expert indices: layers.12 -> layers.{L}, experts.3 -> experts.{E}."""
    pat = re.sub(r"layers\.\d+", "layers.{L}", name)
    pat = re.sub(r"experts\.\d+", "experts.{E}", pat)
    return pat


def elements(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def main():
    paths = sys.argv[1:3] or [SHARD1, SHARD2]
    kinds = {}  # kind -> [dtype, shape, count, bytes]
    skipped = 0
    skipped_bytes = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            header = json.load(f)
        for name, info in header.items():
            if not isinstance(info, dict) or "dtype" not in info:
                continue  # e.g. __metadata__
            if not name.startswith(TEXT_PREFIXES):
                skipped += 1
                continue
            kind = kind_of(name)
            dtype = info["dtype"]
            shape = tuple(info["shape"])
            nbytes = elements(shape) * DTYPE_BYTES[dtype]
            if kind not in kinds:
                kinds[kind] = [dtype, shape, 0, 0]
            e = kinds[kind]
            assert e[0] == dtype and e[1] == shape, "kind varies: %s" % kind
            e[2] += 1
            e[3] += nbytes
    print("MiniCPM kind | dtype | shape | count | Nibbler counterpart | status | note")
    totals = {}
    for kind in sorted(kinds):
        dtype, shape, count, nbytes = kinds[kind]
        nib, status, note = KIND_MAP.get(kind, ("???", "UNMAPPED", "not in map"))
        print("%s | %s | %s | %d | %s | %s | %s"
              % (kind, dtype, "x".join(str(d) for d in shape) or "scalar",
                 count, nib, status, note))
        totals[status] = totals.get(status, 0) + nbytes
    print()
    print("text backbone bytes by status:")
    grand = 0
    for status in sorted(totals):
        print("  %s: %d (%0.3f GiB)" % (status, totals[status], totals[status] / 1024**3))
        grand += totals[status]
    print("  TOTAL: %d (%0.3f GiB)" % (grand, grand / 1024**3))
    print("non-text tensors skipped: %d" % skipped)


if __name__ == "__main__":
    main()
