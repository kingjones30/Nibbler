// minicpm_forward_tests.cpp - M1: the MiniCPM-V 4.7 35B-A3B text backbone on the GPU, prefill and one-token
// decode without a drafter, against tools/ref/minicpm_forward_ref.py.
//
//   minicpm_forward_tests.exe --model-dir DIR --ids 760,6511,314,9338,369
//
// Loads the checkpoint through src/load (the engine's NVFP4 path, weight_global_scale inverted at load), runs the
// prompt as one prefill, prints the RMS of the last token's residual stream after every layer, then the top-10
// next-token ids with logits and log-probabilities (same numeric format as the reference), then decodes 16 more
// tokens greedily one at a time and prints their ids. Exit 0 on success.
//
// Dataflow (docs/minicpm/02): plain residual stream, per layer input_layernorm (+ block) then
// post_attention_layernorm (+ MoE), final norm, lm_head. Gated DeltaNet layers run the engine's gdn::chunk with the
// SiLU output gate; full-attention layers run dense causal attention over all cells (correct to 8,192) from the
// same projections/norms/rotary/gate as Qwen4 but without the QSA indexer. The MoE runs per-expert products with
// each matrix's own scale (gate and up global scales differ, so no fused gate_up form), routed and shared alike,
// plus the shared sigmoid gate outside the top-8 renorm. Products are the engine's kern::prod_rows (BF16 dense,
// NVFP4 experts); the norms, rotary, dense attention and elementwise steps are the local kernels of mc_kernels.h.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "src/gpu/arena.h"
#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/json/json.h"
#include "src/kern/gdn/gdn.h"
#include "src/kern/prod/prod.h"
#include "src/load/loader.h"
#include "tests/minicpm/mc_kernels.h"

namespace fp4::mc {
namespace {

#define CK(x)                                                                                            \
    do {                                                                                                 \
        cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) {                                                                          \
            std::printf("CUDA FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(1);                                                                                \
        }                                                                                                \
    } while (0)

// ---------------------------------------------------------------- host helpers

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int parse_ids(const char* s, std::vector<int32_t>& out) {
    for (const char* p = s; *p;) {
        char* e = nullptr;
        const long v = std::strtol(p, &e, 10);
        if (e == p) return 1;
        out.push_back((int32_t)v);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return out.empty() ? 1 : 0;
}

// Minimal decode-only tokenizer from the checkpoint's tokenizer.json: vocab id -> bytes (BPE ByteLevel mapping
// for ids below 248044, raw UTF-8 of the added token above), printed Python-repr style.
struct TokDecode {
    std::vector<std::string> bytes;   // per id
    bool ok = false;
};

TokDecode load_tok(const std::filesystem::path& dir) {
    TokDecode t;
    std::FILE* f = std::fopen((dir / "tokenizer.json").string().c_str(), "rb");
    if (!f) return t;
    std::string text;
    char buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    json::Document doc;
    json::ParseOptions po;
    po.max_nodes = 1u << 23;
    if (!doc.parse(text, po)) return t;
    const json::Value& vocab = doc.root()["model"]["vocab"];
    if (!vocab.is_object()) return t;
    // ByteLevel mapping (same table as the reference): byte -> unicode char, then back.
    int bs[256], cs[256], n = 0;
    auto add = [&](int b0, int b1) {
        for (int b = b0; b <= b1; ++b) bs[n] = b, cs[n] = b, ++n;
    };
    add(33, 126);
    add(161, 172);
    add(174, 255);
    int o = 0;
    for (int b = 0; b < 256; ++b) {
        bool have = false;
        for (int i = 0; i < n; ++i)
            if (bs[i] == b) {
                have = true;
                break;
            }
        if (!have) bs[n] = b, cs[n] = 256 + o++, ++n;
    }
    auto u2b = [&](const std::string_view& s, std::string& out) {
        // s is UTF-8 of single unicode chars from the 0..255+o range: decode UTF-8, map back to bytes.
        for (size_t i = 0; i < s.size();) {
            unsigned c;
            const unsigned char a = s[i];
            if (a < 0x80) c = a, ++i;
            else if ((a & 0xE0) == 0xC0 && i + 1 < s.size()) {
                c = ((a & 0x1F) << 6) | (s[i + 1] & 0x3F);
                i += 2;
            } else if ((a & 0xF0) == 0xE0 && i + 2 < s.size()) {
                c = ((a & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
                i += 3;
            } else return;
            bool found = false;
            for (int k = 0; k < 256; ++k)
                if ((unsigned)cs[k] == c) {
                    out.push_back((char)bs[k]);
                    found = true;
                    break;
                }
            if (!found) return;
        }
    };
    t.bytes.assign(kVocab, std::string());
    std::vector<char> seen(kVocab, 0);
    for (const json::Member& m : vocab.members()) {
        const long id = (long)m.value.as_int64();
        if (id < 0 || id >= kVocab) continue;
        std::string b;
        u2b(m.key, b);
        t.bytes[id] = std::move(b);
        seen[id] = 1;
    }
    for (const json::Value& a : doc.root()["added_tokens"].items()) {
        const long id = (long)a["id"].as_int64();
        if (id < 0 || id >= kVocab) continue;
        t.bytes[id] = std::string(a["content"].as_string());
        seen[id] = 1;
    }
    for (char c : seen)
        if (!c) return TokDecode{};
    t.ok = true;
    return t;
}

std::string py_repr(const std::string& bytes) {
    std::string o("'");
    for (unsigned char c : bytes) {
        if (c == '\'') o += "\\'";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c >= 0x20 && c < 0x7F) o += (char)c;
        else {
            const char* d = "0123456789abcdef";
            o += "\\x";
            o += d[c >> 4];
            o += d[c & 15];
        }
    }
    return o + "'";
}

// ---------------------------------------------------------------- the forward pass

struct Bufs {
    float *h = nullptr, *x = nullptr, *x2 = nullptr, *y = nullptr, *r = nullptr, *u = nullptr;
    float *m = nullptr, *z = nullptr, *b = nullptr, *a = nullptr;
    float *qg = nullptr, *kk = nullptr, *vv = nullptr;
    float *Q = nullptr, *gate = nullptr, *O = nullptr;
    float *rl = nullptr, *G = nullptr, *U = nullptr, *HS = nullptr, *Sd = nullptr, *zv = nullptr;
    float *logits = nullptr, *Kc = nullptr, *Vc = nullptr;
    float *gstate = nullptr;
    double* inv = nullptr;
    gdn::Slot* slots = nullptr;
    int* rows = nullptr;
    void alloc(int n) {
        const auto A = [&](float** p, size_t e) {
            CK(cudaMalloc(p, e * 4));
            CK(cudaMemset(*p, 0, e * 4));
        };
        A(&h, (size_t)n * kH);
        A(&x, (size_t)n * kH);
        A(&x2, (size_t)n * kH);
        A(&y, (size_t)n * kH);
        A(&r, (size_t)n * kValue);
        A(&u, (size_t)n * kOut);
        A(&m, (size_t)n * kQkv);
        A(&z, (size_t)n * kValue);
        A(&b, (size_t)n * 32);
        A(&a, (size_t)n * 32);
        A(&qg, (size_t)n * kQg);
        A(&kk, (size_t)n * kKv);
        A(&vv, (size_t)n * kKv);
        A(&Q, (size_t)n * kQHeads * kDim);
        A(&gate, (size_t)n * kOut);
        A(&O, (size_t)n * kQHeads * kDim);
        A(&rl, (size_t)n * kExperts);
        A(&G, (size_t)n * kInter);
        A(&U, (size_t)n * kInter);
        A(&HS, (size_t)n * kInter);
        A(&Sd, (size_t)n * kH);
        A(&zv, n);
        A(&logits, kVocab);
        A(&Kc, 10ull * kCells * kKv);
        A(&Vc, 10ull * kCells * kKv);
        A(&gstate, 30ull * gdn::kStateFloats);
        CK(cudaMalloc(&inv, 32 * 8));
        std::vector<double> host_inv(32);
        for (int i = 0; i < 32; ++i) host_inv[i] = std::pow(1e7, -(double)i / 32.0);
        CK(cudaMemcpy(inv, host_inv.data(), 32 * 8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&slots, sizeof(gdn::Slot)));
        CK(cudaMalloc(&rows, (size_t)n * 4));
    }
};

kern::ProdMatrix bf16m(const void* w, int M, int K) {
    return kern::ProdMatrix{kern::WFmt::bf16, M, K, kern::prod_chains(kern::WFmt::bf16, M, K), w, nullptr, 1.f};
}

kern::ProdMatrix nv4m(const void* w, const void* s, float s2, int M, int K) {
    return kern::ProdMatrix{kern::WFmt::nvfp4, M, K, kern::prod_chains(kern::WFmt::nvfp4, M, K), w, s, s2};
}

const void* need(const load::Weights& w, const std::string& name, uint64_t bytes) {
    const load::WeightRef* r = w.find(name);
    if (!r || !r->ptr) {
        std::printf("ERROR: tensor %s not loaded\n", name.c_str());
        std::exit(1);
    }
    if (bytes && r->info->bytes != bytes) {
        std::printf("ERROR: tensor %s has %llu bytes, expected %llu\n", name.c_str(),
                     (unsigned long long)r->info->bytes, (unsigned long long)bytes);
        std::exit(1);
    }
    return r->ptr;
}

void prod(const kern::ProdMatrix& mt, const float* x, float* y, int n, cudaStream_t s) {
    CK(kern::prod_rows(mt, kern::XFmt::f32, x, mt.K, y, mt.M, n, nullptr, s, false, nullptr));
}

}   // namespace
}   // namespace fp4::mc

int main(int argc, char** argv) {
    using namespace fp4;
    using namespace fp4::mc;
    std::string model_dir, expect_file;
    std::vector<int32_t> ids;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--model-dir" && more) model_dir = argv[++i];
        else if (a == "--expect" && more) expect_file = argv[++i];
        else if (a == "--ids" && more) {
            if (parse_ids(argv[++i], ids)) {
                std::printf("usage: minicpm_forward_tests.exe --model-dir DIR --ids 760,6511,314,9338,369 [--expect FILE]\n");
                return 2;
            }
        } else {
            std::printf("usage: minicpm_forward_tests.exe --model-dir DIR --ids 760,6511,314,9338,369 [--expect FILE]\n");
            return 2;
        }
    }
    if (model_dir.empty() || ids.empty()) {
        std::printf("usage: minicpm_forward_tests.exe --model-dir DIR --ids 760,6511,314,9338,369 [--expect FILE]\n");
        return 2;
    }

    // ---- load (no drafter)
    auto dev = gpu::start();
    if (!dev) {
        std::printf("ERROR: %s\n", dev.error().message.c_str());
        return 1;
    }
    load::LoadOptions lo;
    lo.main_dir = model_dir;
    lo.drafter_dir.clear();
    auto plan = load::make_plan(lo);
    if (!plan) {
        std::printf("ERROR: %s\n", plan.error().message.c_str());
        return 1;
    }
    if (plan->config.kind != model::Kind::minicpm) {
        std::printf("ERROR: %s is not a MiniCPM checkpoint\n", model_dir.c_str());
        return 1;
    }
    const model::TextConfig& c = plan->config;
    if (c.hidden != kH || c.layers != kLayers || c.vocab != kVocab || c.experts != kExperts ||
        c.experts_per_token != kTopK || c.moe_intermediate != kInter || c.shared_intermediate != kInter ||
        c.heads != kQHeads || c.kv_heads != kKvHeads || c.head_dim != kDim) {
        std::printf("ERROR: unexpected MiniCPM config sizes\n");
        return 1;
    }
    auto arena = gpu::Arena::create(plan->device_bytes());
    if (!arena) {
        std::printf("ERROR: %s\n", arena.error().message.c_str());
        return 1;
    }
    auto stream = gpu::Stream::create();
    if (!stream) {
        std::printf("ERROR: %s\n", stream.error().message.c_str());
        return 1;
    }
    auto wl = load::load(std::move(*plan), **arena, (*stream).get());
    if (!wl) {
        std::printf("ERROR: %s\n", wl.error().message.c_str());
        return 1;
    }
    const load::Weights& w = **wl;
    cudaStream_t s = stream->get();

    const int n = (int)ids.size();
    if (n + kDecode > kCells) {
        std::printf("ERROR: %d + %d rows exceed %d cells\n", n, kDecode, kCells);
        return 1;
    }
    Bufs d;
    d.alloc(n);

    int gi_of[kLayers], qi_of[kLayers], ng = 0, nq = 0;
    for (int l = 0; l < kLayers; ++l) {
        const bool gdn = w.plan().config.layer_kind[l] == model::LayerKind::gdn;
        gi_of[l] = gdn ? ng++ : -1;
        qi_of[l] = gdn ? -1 : nq++;
    }

    // K: the matrix's input width (2048 for the projections of the stream; 4096 for out_proj and o_proj).
    auto prod_dense = [&](int l, const char* tail, const float* x, float* y, int M, int nn, int K = kH) {
        char name[160];
        std::snprintf(name, sizeof name, "model.language_model.layers.%d.%s", l, tail);
        prod(bf16m(need(w, name, (uint64_t)M * K * 2), M, K), x, y, nn, s);
    };
    auto embed_ids = [&](const int32_t* idv, int nn) {
        const uint16_t* emb =
            static_cast<const uint16_t*>(need(w, "model.language_model.embed_tokens.weight", (uint64_t)kVocab * kH * 2));
        std::vector<float> h((size_t)nn * kH);
        for (int t = 0; t < nn; ++t) {
            if (idv[t] < 0 || idv[t] >= kVocab) {
                std::printf("ERROR: id %d out of range\n", idv[t]);
                std::exit(1);
            }
            const uint16_t* row = emb + (size_t)idv[t] * kH;
            for (int i = 0; i < kH; ++i) h[(size_t)t * kH + i] = bf16_to_f32(row[i]);
        }
        CK(cudaMemcpyAsync(d.h, h.data(), (size_t)nn * kH * 4, cudaMemcpyHostToDevice, s));
    };

    // One layer stack over nn rows at global positions [t0, t0+nn). capture: the last row's RMS per layer.
    auto run_layers = [&](int nn, int t0, bool capture, std::vector<double>& rms_out) {
        for (int l = 0; l < kLayers; ++l) {
            const std::string pre = "model.language_model.layers." + std::to_string(l) + ".";
            CK(rmsnorm(d.h, static_cast<const uint16_t*>(need(w, pre + "input_layernorm.weight", kH * 2)),
                        d.x, nn, kH, s));
            if (gi_of[l] >= 0) {
                prod_dense(l, "linear_attn.in_proj_qkv.weight", d.x, d.m, kQkv, nn);
                prod_dense(l, "linear_attn.in_proj_z.weight", d.x, d.z, kValue, nn);
                prod_dense(l, "linear_attn.in_proj_b.weight", d.x, d.b, 32, nn);
                prod_dense(l, "linear_attn.in_proj_a.weight", d.x, d.a, 32, nn);
                gdn::Layer L{};
                L.w = {static_cast<const uint16_t*>(need(w, pre + "linear_attn.conv1d.weight", 8192ull * 4 * 2)),
                       static_cast<const uint16_t*>(need(w, pre + "linear_attn.A_log", 64)),
                       static_cast<const uint16_t*>(need(w, pre + "linear_attn.dt_bias", 64)),
                       static_cast<const uint16_t*>(need(w, pre + "linear_attn.norm.weight", 256))};
                L.m = d.m;
                L.ld_m = kQkv;
                L.z = d.z;
                L.ld_z = kValue;
                L.b = d.b;
                L.ld_b = 32;
                L.a = d.a;
                L.ld_a = 32;
                L.state_base = d.gstate + (size_t)gi_of[l] * gdn::kStateFloats;
                L.state_stride = gdn::kStateFloats;
                L.stage = nullptr;
                L.qs = nullptr;
                L.out = d.r;
                L.ld_out = kValue;
                L.silu_gate = true;   // MiniCPM's gated output norm
                gdn::Slot slot{};
                slot.row0 = 0;
                slot.nrows = nn;
                slot.flags = gdn::kInPlace;
                CK(cudaMemcpyAsync(d.slots, &slot, sizeof slot, cudaMemcpyHostToDevice, s));
                L.slots = d.slots;
                L.max_slots = 1;
                CK(gdn::chunk(L, s, false));
                prod_dense(l, "linear_attn.out_proj.weight", d.r, d.y, kH, nn, kValue);
                CK(add(d.h, d.y, (size_t)nn * kH, s));
            } else {
                prod_dense(l, "self_attn.q_proj.weight", d.x, d.qg, kQg, nn);
                prod_dense(l, "self_attn.k_proj.weight", d.x, d.kk, kKv, nn);
                prod_dense(l, "self_attn.v_proj.weight", d.x, d.vv, kKv, nn);
                char nq_[160], nk_[160];
                std::snprintf(nq_, sizeof nq_, "model.language_model.layers.%d.self_attn.q_norm.weight", l);
                std::snprintf(nk_, sizeof nk_, "model.language_model.layers.%d.self_attn.k_norm.weight", l);
                CK(qk_norm_rope(d.qg, d.kk, d.vv, static_cast<const uint16_t*>(need(w, nq_, 512)),
                                static_cast<const uint16_t*>(need(w, nk_, 512)), d.inv, d.Q, d.gate,
                                d.Kc + (size_t)qi_of[l] * kCells * kKv, d.Vc + (size_t)qi_of[l] * kCells * kKv,
                                t0, nn, s));
                CK(attn(d.Q, d.Kc + (size_t)qi_of[l] * kCells * kKv, d.Vc + (size_t)qi_of[l] * kCells * kKv,
                         d.O, t0, nn, s));
                CK(gate_mul(d.O, d.gate, d.u, (size_t)nn * kOut, s));
                prod_dense(l, "self_attn.o_proj.weight", d.u, d.y, kH, nn, 16 * 256);
                CK(add(d.h, d.y, (size_t)nn * kH, s));
            }
            CK(rmsnorm(d.h, static_cast<const uint16_t*>(need(w, pre + "post_attention_layernorm.weight", kH * 2)),
                        d.x2, nn, kH, s));
            // MoE: router on the host (float64, as the reference), per-expert products on the device.
            prod_dense(l, "mlp.gate.weight", d.x2, d.rl, kExperts, nn);
            std::vector<float> lg((size_t)nn * kExperts);
            CK(cudaMemcpyAsync(lg.data(), d.rl, (size_t)nn * kExperts * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            CK(cudaMemsetAsync(d.y, 0, (size_t)nn * kH * 4, s));
            std::vector<std::vector<int>> by_ex(kExperts);
            std::vector<std::array<double, kTopK>> wts(nn);
            std::vector<std::array<int, kTopK>> ch(nn);
            for (int t = 0; t < nn; ++t) {
                const float* row = lg.data() + (size_t)t * kExperts;
                int order[kExperts];
                for (int e = 0; e < kExperts; ++e) order[e] = e;
                std::sort(order, order + kExperts,
                          [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
                double esum = 0;
                double ew[kTopK];
                for (int k = 0; k < kTopK; ++k) {
                    ew[k] = std::exp((double)row[order[k]] - row[order[0]]);
                    esum += ew[k];
                }
                for (int k = 0; k < kTopK; ++k) {
                    ch[t][k] = order[k];
                    wts[t][k] = ew[k] / esum;
                    by_ex[order[k]].push_back(t);
                }
            }
            std::vector<int> idx(nn);
            float* xg = d.r;   // reuse r ([nn][4096]) as the gather buffer (first nn*2048)
            float* hg = d.u;   // reuse u ([nn][4096]) as expert activations
            float* sg = d.m;   // reuse m ([nn][8192]) as expert outputs (first nn*2048)
            const load::ExpertLayer ex = w.experts(l);
            for (int e = 0; e < kExperts; ++e) {
                if (by_ex[e].empty()) continue;
                const int ne = (int)by_ex[e].size();
                for (int t = 0; t < ne; ++t) idx[t] = by_ex[e][t];
                CK(cudaMemcpyAsync(d.rows, idx.data(), (size_t)ne * 4, cudaMemcpyHostToDevice, s));
                CK(gather(xg, d.x2, d.rows, ne, kH, s));
                const float* s2h = ex.scale2_host.data() + (size_t)e * 3;
                prod(nv4m(ex.codes + (size_t)e * ex.code_stride, ex.scales + (size_t)e * ex.scale_stride, s2h[0],
                          kInter, kH),
                     xg, d.G, ne, s);
                prod(nv4m(ex.codes + (size_t)e * ex.code_stride + (uint64_t)kInter * kH / 2,
                          ex.scales + (size_t)e * ex.scale_stride + (uint64_t)kInter * kH / 16, s2h[1], kInter,
                          kH),
                     xg, d.U, ne, s);
                CK(silu_mul(d.G, d.U, hg, (size_t)ne * kInter, s));
                prod(nv4m(ex.codes + (size_t)e * ex.code_stride + ex.down_codes,
                          ex.scales + (size_t)e * ex.scale_stride + ex.down_scales, s2h[2], kH, kInter),
                     hg, sg, ne, s);
                for (int t = 0; t < ne; ++t) {
                    const int row = by_ex[e][t];
                    int kk = 0;
                    while (ch[row][kk] != e) ++kk;
                    CK(scatter_wadd(d.y, d.rows + t, sg + (size_t)t * kH, (float)wts[row][kk], 1, kH, s));
                }
            }
            // shared expert (NVFP4, its own global scales) with the scalar sigmoid gate on top.
            for (int p = 0; p < 2; ++p) {
                const load::SharedMatrix sm = w.shared(l, p);
                prod(nv4m(sm.codes, sm.scales, sm.scale2_host, kInter, kH), d.x2, p ? d.U : d.G, nn, s);
            }
            CK(silu_mul(d.G, d.U, d.HS, (size_t)nn * kInter, s));
            {
                const load::SharedMatrix sm = w.shared(l, 2);
                prod(nv4m(sm.codes, sm.scales, sm.scale2_host, kH, kInter), d.HS, d.Sd, nn, s);
            }
            prod_dense(l, "mlp.shared_expert_gate.weight", d.x2, d.zv, 1, nn);
            CK(scale_add(d.y, d.Sd, d.zv, nn, kH, s));
            CK(add(d.h, d.y, (size_t)nn * kH, s));
            if (capture) {
                std::vector<float> last(kH);
                CK(cudaMemcpyAsync(last.data(), d.h + (size_t)(nn - 1) * kH, kH * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                double ss = 0;
                for (float v : last) ss += (double)v * v;
                rms_out.push_back(std::sqrt(ss / kH));
            }
        }
    };

    auto head_of = [&](const float* hrow, std::vector<float>& out) {
        prod(bf16m(need(w, "lm_head.weight", (uint64_t)kVocab * kH * 2), kVocab, kH), hrow, d.logits, 1, s);
        out.resize(kVocab);
        CK(cudaMemcpyAsync(out.data(), d.logits, (uint64_t)kVocab * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    };

    // ---- prefill
    const auto t_start = std::chrono::steady_clock::now();
    embed_ids(ids.data(), n);
    std::vector<double> rms;
    run_layers(n, 0, true, rms);
    for (int l = 0; l < kLayers; ++l) std::printf("layer %2d rms %.6f\n", l, rms[l]);
    {
        CK(rmsnorm(d.h + (size_t)(n - 1) * kH,
                    static_cast<const uint16_t*>(need(w, "model.language_model.norm.weight", 4096)), d.x, 1,
                    kH, s));
        std::vector<float> lg;
        head_of(d.x, lg);
        std::vector<double> lp(kVocab);
        double mx = lg[0];
        for (int i = 1; i < kVocab; ++i) mx = std::max(mx, (double)lg[i]);
        double se = 0;
        for (int i = 0; i < kVocab; ++i) {
            lp[i] = std::exp((double)lg[i] - mx);
            se += lp[i];
        }
        const double lse = std::log(se);
        for (int i = 0; i < kVocab; ++i) lp[i] = (double)lg[i] - mx - lse;
        std::vector<int> top(kVocab);
        for (int i = 0; i < kVocab; ++i) top[i] = i;
        std::sort(top.begin(), top.end(),
                  [&](int a, int b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
        TokDecode tok = load_tok(model_dir);
        for (int k = 0; k < 10; ++k) {
            const int id = top[k];
            const std::string rep = tok.ok ? py_repr(tok.bytes[id]) : std::string("''");
            std::printf("%7d %12.5f %9.4f %s\n", id, lg[id], lp[id], rep.c_str());
        }
        // ---- greedy decode
        std::vector<int32_t> out;
        std::vector<double> noroot;
        for (int step = 0; step < kDecode; ++step) {
            const int32_t prev = out.empty() ? top[0] : out.back();
            embed_ids(&prev, 1);
            run_layers(1, n + step, false, noroot);
            CK(rmsnorm(d.h, static_cast<const uint16_t*>(need(w, "model.language_model.norm.weight", 4096)),
                        d.x, 1, kH, s));
            head_of(d.x, lg);
            int best = 0;
            for (int i = 1; i < kVocab; ++i)
                if (lg[i] > lg[best]) best = i;
            out.push_back(best);
        }
        std::printf("decode:");
        for (int32_t id : out) std::printf(" %d", id);
        std::printf("\n");
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("%.0f s for %d rows\n", secs, n);
        if (expect_file.empty()) {
            std::printf("RESULT UNCHECKED (no --expect file)\n");
            std::fflush(stdout);
            return 0;
        }
        // Compare against the reference expect file: every layer RMS within 1e-3 relative, top-1 id equal.
        std::FILE* f = std::fopen(expect_file.c_str(), "rb");
        if (!f) {
            std::printf("ERROR: cannot open --expect %s\nRESULT FAIL\n", expect_file.c_str());
            return 1;
        }
        std::string text;
        char buf[1 << 16];
        for (size_t m; (m = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, m);
        std::fclose(f);
        std::vector<double> exp_rms;
        std::vector<int> exp_top;
        for (size_t a = 0; a < text.size();) {
            size_t e = text.find('\n', a);
            if (e == std::string::npos) e = text.size();
            const std::string line = text.substr(a, e - a);
            a = e + 1;
            int li = -1;
            double rv = 0;
            if (std::sscanf(line.c_str(), "layer %d rms %lf", &li, &rv) == 2 && li == (int)exp_rms.size()) {
                exp_rms.push_back(rv);
                continue;
            }
            int id = -1;
            double x = 0, y = 0;
            if (std::sscanf(line.c_str(), "%d %lf %lf", &id, &x, &y) == 3 && id >= 0) exp_top.push_back(id);
        }
        bool ok = true;
        if ((int)exp_rms.size() != kLayers) {
            std::printf("expect: %zu layer lines, need %d\n", exp_rms.size(), kLayers);
            ok = false;
        } else {
            double worst = 0;
            int wlay = -1;
            for (int l = 0; l < kLayers; ++l) {
                const double rel = std::fabs(rms[l] - exp_rms[l]) / std::max(std::fabs(exp_rms[l]), 1e-300);
                if (rel > worst) worst = rel, wlay = l;
                if (rel > 1e-3) {
                    std::printf("layer %2d rms %.6f, expect %.6f (rel %.3e)\n", l, rms[l], exp_rms[l], rel);
                    ok = false;
                }
            }
            std::printf("rms: worst rel %.3e at layer %d (bound 1e-3)\n", worst, wlay);
        }
        if (exp_top.empty()) {
            std::printf("expect: no top-10 lines\n");
            ok = false;
        } else if (top[0] != exp_top[0]) {
            std::printf("top-1: gpu %d, expect %d\n", top[0], exp_top[0]);
            ok = false;
        } else {
            std::printf("top-1: %d matches\n", top[0]);
        }
        std::printf(ok ? "RESULT PASS\n" : "RESULT FAIL\n");
        std::fflush(stdout);
        return ok ? 0 : 1;
    }
}
