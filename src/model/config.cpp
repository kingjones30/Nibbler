// config.cpp - the config.json values the engine uses, checked for presence. A missing key is an error: the engine
// was written for these values, and a silent default would hide a different checkpoint.
#include <cstdio>
#include <format>

#include "src/json/json.h"
#include "src/model/model.h"

namespace fp4::model {

namespace {

Result<std::string> read_text(const std::filesystem::path& path) {
    std::FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f) return fail("cannot open {}", path.string());
    std::string text;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    return text;
}

struct Reader {
    const json::Value& obj;
    std::string_view where;
    std::string missing;

    int i(std::string_view key) {
        const json::Value* v = obj.find(key);
        if (!v || !v->is_int64()) {
            missing += std::format(" {}.{}", where, key);
            return 0;
        }
        return static_cast<int>(v->as_int64());
    }
    double d(std::string_view key) {
        const json::Value* v = obj.find(key);
        if (!v || !v->is_number()) {
            missing += std::format(" {}.{}", where, key);
            return 0;
        }
        return v->as_double();
    }
};

}  // namespace

Result<TextConfig> load_text_config(const std::filesystem::path& config_json) {
    auto text = read_text(config_json);
    if (!text) return std::unexpected(text.error());
    json::Document doc;
    if (!doc.parse(*text)) return fail("{} is not JSON", config_json.string());
    const json::Value& tc = doc.root()["text_config"];
    if (!tc.is_object()) return fail("{} has no text_config", config_json.string());
    // The model kind (docs/minicpm): MiniCPM's architectures hold MiniCPMV4_7ForConditionalGeneration and its text
    // config is qwen3_5_moe_text; anything else is the original Qwen4 model. The check reads only, so the Qwen4
    // path below keeps its exact behaviour.
    Kind kind = Kind::qwen4;
    if (const json::Value* a = doc.root().find("architectures"); a && a->is_array()) {
        for (const json::Value& v : a->items())
            if (v.is_string() && v.as_string() == "MiniCPMV4_7ForConditionalGeneration") kind = Kind::minicpm;
    }
    if (kind == Kind::minicpm) {
        const json::Value* mt = tc.find("model_type");
        if (!mt || !mt->is_string() || mt->as_string() != "qwen3_5_moe_text")
            return fail("{}: MiniCPM architecture without text_config.model_type qwen3_5_moe_text", config_json.string());
    }
    Reader r{tc, "text_config", {}};
    TextConfig c;
    c.kind = kind;
    c.hidden = r.i("hidden_size");
    c.layers = r.i("num_hidden_layers");
    c.vocab = r.i("vocab_size");
    c.experts = r.i("num_experts");
    c.experts_per_token = r.i("num_experts_per_tok");
    c.moe_intermediate = r.i("moe_intermediate_size");
    c.shared_intermediate = r.i("shared_expert_intermediate_size");
    if (kind == Kind::qwen4) {
        // Qwen4-only structure (hyper-connections, PLE / n-gram, QSA indexer): required there, absent in MiniCPM
        // (plain residuals + norms, no n-gram memory, dense causal full attention). MiniCPM keeps the defaults
        // (zeros, ple_layer -1).
        c.hc_count = r.i("hc_count");
        c.hc_lowrank = r.i("hc_lowrank");
    }
    c.heads = r.i("num_attention_heads");
    c.kv_heads = r.i("num_key_value_heads");
    c.head_dim = r.i("head_dim");
    c.linear_key_heads = r.i("linear_num_key_heads");
    c.linear_value_heads = r.i("linear_num_value_heads");
    c.linear_key_dim = r.i("linear_key_head_dim");
    c.linear_value_dim = r.i("linear_value_head_dim");
    c.linear_conv = r.i("linear_conv_kernel_dim");
    if (kind == Kind::qwen4) {
        c.ple_embed_dim = r.i("ple_embed_dim");
        c.ngram_size = r.i("ngram_size");
        c.heads_per_ngram = r.i("heads_per_ngram");
        c.split_ngram_parts = r.i("split_ngram_parts");
        c.ple_conv = r.i("ple_conv_kernel_size");
        c.indexer_heads = r.i("indexer_n_heads");
        c.indexer_head_dim = r.i("indexer_head_dim");
        c.indexer_budget = r.i("indexer_budget");
        c.indexer_compress = r.i("indexer_compress_ratio");
    }
    c.rms_eps = r.d("rms_norm_eps");
    if (!r.missing.empty()) return fail("{}: missing or not numbers:{}", config_json.string(), r.missing);
    for (const json::Value& v : tc["layer_types"].items()) {
        const std::string_view s = v.as_string();
        if (s == "linear_attention") c.layer_kind.push_back(LayerKind::gdn);
        else if (s == "full_attention") c.layer_kind.push_back(LayerKind::qsa);
        else return fail("{}: unknown layer type '{}'", config_json.string(), s);
    }
    if (static_cast<int>(c.layer_kind.size()) != c.layers)
        return fail("{}: {} layer types for {} layers", config_json.string(), c.layer_kind.size(), c.layers);
    if (kind == Kind::minicpm) return c;   // no PLE: ple_layer stays -1, and the Qwen4-only keys above stay 0
    const auto ple = tc["ple_layer_ids"].items();
    if (ple.size() != 1 || !ple[0].is_int64()) return fail("{}: expected exactly one ple_layer_ids entry", config_json.string());
    // ple_layer_ids counts from 1: its tensors are named layers.<id - 1>.ple (docs/spec/05 2).
    c.ple_layer = static_cast<int>(ple[0].as_int64()) - 1;
    return c;
}

Result<DrafterConfig> load_drafter_config(const std::filesystem::path& config_json) {
    auto text = read_text(config_json);
    if (!text) return std::unexpected(text.error());
    json::Document doc;
    if (!doc.parse(*text)) return fail("{} is not JSON", config_json.string());
    Reader r{doc.root(), "", {}};
    DrafterConfig c;
    c.hidden = r.i("hidden_size");
    c.layers = r.i("num_hidden_layers");
    c.intermediate = r.i("intermediate_size");
    c.vocab = r.i("vocab_size");
    c.heads = r.i("num_attention_heads");
    c.kv_heads = r.i("num_key_value_heads");
    c.head_dim = r.i("head_dim");
    c.rms_eps = r.d("rms_norm_eps");
    const json::Value& dc = doc.root()["dflash_config"];
    Reader q{dc, "dflash_config", {}};
    // DSpark (docs/minicpm/05): its own architecture tag and projector; block_size and the Markov/confidence
    // fields sit at the top level or in dflash_config, and there is no selector or convolution.
    {
        const json::Value* arch = doc.root().find("architectures");
        const std::string a0 =
            arch && !arch->items().empty() ? std::string(arch->items()[0].as_string()) : std::string();
        const json::Value* proj = dc.find("projector_type");
        c.dspark = a0 == "Qwen3DSparkModel" || (proj && proj->as_string() == "dspark");
    }
    if (c.dspark) {
        if (const json::Value* v = doc.root().find("block_size"); v && v->is_int64())
            c.block_size = static_cast<int>(v->as_int64());
        else
            c.block_size = q.i("block_size");
        c.mask_token = q.i("mask_token_id");
        if (const json::Value* v = doc.root().find("markov_rank"); v && v->is_int64())
            c.markov_rank = static_cast<int>(v->as_int64());
        auto on = [&](const char* key) {
            const json::Value* v = dc.find(key);
            if (!v) v = doc.root().find(key);
            return v && v->is_bool() && v->as_bool();
        };
        c.confidence = on("enable_confidence_head");
        c.confidence_markov = on("confidence_head_with_markov");
        if (!r.missing.empty()) return fail("{}: missing or not numbers:{}", config_json.string(), r.missing);
        if (c.block_size <= 0 || c.markov_rank <= 0)
            return fail("{}: DSpark block_size {} and markov_rank {} must be positive", config_json.string(),
                        c.block_size, c.markov_rank);
    } else {
        c.block_size = q.i("block_size");
        c.mask_token = q.i("mask_token_id");
        c.selector_rank = q.i("selector_rank");
        c.selector_top_k = q.i("selector_top_k");
        c.conv_kernel = q.i("conv_kernel_size");
        if (!r.missing.empty() || !q.missing.empty())
            return fail("{}: missing or not numbers:{}{}", config_json.string(), r.missing, q.missing);
    }
    for (const json::Value& v : dc["target_layer_ids"].items()) c.target_layers.push_back(static_cast<int>(v.as_int64()));
    if (c.target_layers.empty()) return fail("{}: no dflash_config.target_layer_ids", config_json.string());
    return c;
}

}  // namespace fp4::model
