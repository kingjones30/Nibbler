// main.cpp - nibbler.exe, the server program: the real engine (src/engine, linked when that component is built), or with
// --fake the FakeEngine, which serves every route with deterministic replies at a chosen speed. Images and video: the
// GPU tower (src/vision, when built) before the engine, or the CPU fake tower with --fake; --no-vision leaves it out.
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

#include "src/model/paths.h"
#include "src/server/fake_engine.h"
#include "src/server/server.h"
#include "src/server/vision.h"
#ifdef FP4_WITH_VISION
#include "src/server/gpu_tower.h"
#endif
#include "src/text/tokenizer.h"

namespace {

HANDLE g_quit = nullptr;

BOOL WINAPI on_ctrl(DWORD) {
    SetEvent(g_quit);
    return TRUE;
}

// The folder of nibbler.exe: an installed server finds its models in <exe dir>\..\models.
std::filesystem::path exe_dir() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) return {};
    path.resize(n);
    return std::filesystem::path(path).parent_path();
}

void usage() {
    std::printf(
        "nibbler - the Nibbler server\n"
        "  --fake                 serve with the fake engine (no GPU); without it the real engine (src/engine)\n"
        "  --host ADDR            listen address (127.0.0.1; 0.0.0.0 for the LAN)\n"
        "  --port N               port (8086)\n"
        "  --alias NAME           model id (qwen4-35b-a3b-nibbler)\n"
        "  --models DIR           models folder: DIR\\qwen4-nvfp4, DIR\\dflash2, DIR\\w4\\dense-nvfp4.safetensors\n"
        "                         (default: the program's ..\\models if it exists, else this machine's own folders)\n"
        "  --model-dir DIR        checkpoint folder (overrides the one in --models; the fake engine reads the tokenizer)\n"
        "  --drafter-dir DIR      DFlash 2 drafter folder (overrides the one in --models)\n"
        "  --w4-file FILE         dense_w4 side file (overrides the one in --models; NIBBLER_W4_FILE overrides this)\n"
        "  --api-key KEY          require this key on every route but /health\n"
        "  --ctx N                context (524288)\n"
        "  --slots N              requests at once (8)\n"
        "  --kv-gib G             memory for the conversation cache in GiB (0: auto, 4..16 from the free GPU share)\n"
        "  --build-info TEXT      /props build_info (\"basalt-compatible nibbler 0.1\": llmtop reads /metrics then)\n"
        "  --late-system-as-user  system messages after the first become user turns (Basalt's choice)\n"
        "  --answer-room N        tokens of a thinking request's cap kept for the answer (-1 Basalt's rule, 0 off)\n"
        "  --thinking-loop N      this many equal tokens in a row end the thinking (256; 0 off)\n"
        "  --allowed-host NAME    without a key: a Host name to answer besides IPs and localhost (\"*\" any)\n"
        "  --trusted-origin URL   without a key: a web page origin allowed to POST (\"*\" any)\n"
        "  --no-vision            no images and video: no tower in memory, the KV pool as without vision\n"
        "  --image-max-pixels N   larger pictures are resized down to this many pixels (4194304 = 2048 x 2048,\n"
        "                         4096 rows, also the most; also sizes the tower's workspace)\n"
        "  --image-cache-mib N    the embedding cache of tower rows (512; 4 KiB per row)\n"
        "  --no-image-fetch       no downloads: http(s) image and video URLs are refused, and pictures a client's\n"
        "                         fetch tool read as text stay as sent (default: fetched, 20 MiB and 20 s at most)\n"
        "  --fake-think-control  fake: the engine ends the thinking itself (engine_api.h ThinkControl)\n"
        "  --fake-speed T       fake: tokens written per second per request (150)\n"
        "  --fake-read T          fake: prompt tokens read per second (6500)\n"
        "  --fake-round N         fake: tokens per round (4)\n"
        "  --fake-reply N         fake: tokens of the default answer (200)\n");
}

}  // namespace

int main(int argc, char** argv) {
    fp4::server::ServerConfig cfg;
    fp4::server::FakeOptions fo;
    fp4::model::ModelFlags mf;
    bool fake = false;
    double kv_gib = 0;   // --kv-gib: 0 = auto
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--fake") fake = true;
        else if (a == "--host" && has) cfg.address = next();
        else if (a == "--port" && has) cfg.port = static_cast<uint16_t>(std::atoi(next().c_str()));
        else if (a == "--alias" && has) cfg.model_id = next();
        else if (a == "--models" && has) mf.models = next();
        else if (a == "--model-dir" && has) mf.model_dir = next();
        else if (a == "--drafter-dir" && has) mf.drafter_dir = next();
        else if (a == "--w4-file" && has) mf.w4_file = next();
        else if (a == "--api-key" && has) cfg.api_key = next();
        else if (a == "--ctx" && has) fo.n_ctx = std::atoi(next().c_str());
        else if (a == "--slots" && has) fo.slots = std::atoi(next().c_str());
        else if (a == "--kv-gib" && has) kv_gib = std::atof(next().c_str());
        else if (a == "--build-info" && has) cfg.build_info = next();
        else if (a == "--late-system-as-user") cfg.late_system_as_user = true;
        else if (a == "--answer-room" && has) cfg.answer_room = std::atoi(next().c_str());
        else if (a == "--thinking-loop" && has) cfg.thinking_loop_tokens = std::atoi(next().c_str());
        else if (a == "--allowed-host" && has) cfg.allowed_hosts.push_back(next());
        else if (a == "--trusted-origin" && has) cfg.trusted_origins.push_back(next());
        else if (a == "--no-vision") cfg.vision.enabled = false;
        else if (a == "--image-max-pixels" && has) cfg.vision.image_max_pixels = std::atoll(next().c_str());
        else if (a == "--image-cache-mib" && has) cfg.vision.cache_mib = std::atoll(next().c_str());
        else if (a == "--no-image-fetch") cfg.vision.image_fetch = false;
        else if (a == "--fake-think-control") fo.think_control = true;
        else if (a == "--fake-speed" && has) fo.decode_tok_s = std::atof(next().c_str());
        else if (a == "--fake-read" && has) fo.prompt_tok_s = std::atof(next().c_str());
        else if (a == "--fake-round" && has) fo.tokens_per_round = std::atoi(next().c_str());
        else if (a == "--fake-reply" && has) fo.reply_tokens = std::atoi(next().c_str());
        else {
            usage();
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
#ifndef FP4_WITH_ENGINE
    if (!fake) {
        std::fprintf(stderr, "nibbler: built without src/engine; start with --fake\n");
        return 2;
    }
#endif

    // Where the model files are, and all there before anything big starts (the fake engine needs the tokenizer only).
    const fp4::model::ModelPaths mp = fp4::model::find_models(mf, exe_dir());
    std::printf("nibbler: model files: %s\n", fp4::model::describe_models(mp).c_str());
    std::fflush(stdout);
    // MiniCPM-V 4.7 text (docs/minicpm): detect from the checkpoint kind. Its drafter is DSpark
    // (docs/minicpm/05): used when --drafter-dir names it, or when the default DSpark folder is found.
    const bool minicpm = fp4::model::is_minicpm_model(mp.model_dir);
    std::string mc_drafter_dir;
    bool mc_dspark = false;
    if (minicpm) {
        mc_drafter_dir = !mf.drafter_dir.empty() ? mp.drafter_dir : mp.dspark_dir;
        std::error_code ec;
        mc_dspark = !mf.drafter_dir.empty() || std::filesystem::is_directory(mc_drafter_dir, ec);
        std::printf(mc_dspark ? "nibbler: MiniCPM-V 4.7 text model with the DSpark drafter (%s), text only\n"
                              : "nibbler: MiniCPM-V 4.7 text model: no drafter, text only\n",
                    mc_drafter_dir.c_str());
    }
    fp4::model::ModelPaths mpd = mp;
    if (minicpm) mpd.drafter_dir = mc_drafter_dir;
    if (const std::string missing = fp4::model::missing_model_file(mpd, !fake, minicpm ? mc_dspark : true, minicpm);
        !missing.empty()) {
        std::fprintf(stderr, "nibbler: %s", missing.c_str());
        return 1;
    }
    const std::string& model_dir = mp.model_dir;

    fp4::text::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::fprintf(stderr, "nibbler: tokenizer (%s): %s\n", model_dir.c_str(), err.c_str());
        return 1;
    }
    // 4,194,304 pixels = 16,384 patch rows, the largest call the tower's workspace is sized and measured for.
    if (cfg.vision.image_max_pixels < cfg.vision.image_min_pixels || cfg.vision.image_max_pixels > 4'194'304 ||
        cfg.vision.cache_mib < 16 || cfg.vision.cache_mib > 65536) {
        std::fprintf(stderr, "nibbler: --image-max-pixels must be %lld..4194304 and --image-cache-mib 16..65536\n",
                     static_cast<long long>(cfg.vision.image_min_pixels));
        return 2;
    }
    // The tower first: it must outlive the engine (a running request holds rows of its cache), and on the GPU it is
    // allocated before Engine::open so the automatic KV pool is sized from what is left (design 5 step 7).
    // Workspace: the largest picture (pixels / 256 patch rows) or a video frame group (768 rows = 3072 patches).
    if (minicpm && cfg.vision.enabled) {
        std::fprintf(stderr, "nibbler: the MiniCPM text model serves text only: restart with --no-vision\n");
        return 1;
    }
    const int64_t max_patch_rows = std::max<int64_t>(cfg.vision.image_max_pixels / 256, 4096);
    const int64_t cache_rows = cfg.vision.cache_mib * (1 << 20) / (fp4::server::kVisionWidth * 2);
    std::unique_ptr<fp4::server::TowerBackend> tower;
    if (cfg.vision.enabled) {
        if (fake) {
            tower = fp4::server::make_fake_tower(cache_rows, max_patch_rows);
        } else {
#ifdef FP4_WITH_VISION
            auto t = fp4::server::open_gpu_tower({model_dir, max_patch_rows, cache_rows});
            if (!t) {
                std::fprintf(stderr, "nibbler: the vision tower did not start: %s (start with --no-vision to serve text only)\n",
                             t.error().message.c_str());
                return 1;
            }
            tower = std::move(*t);
#else
            std::printf("nibbler: built without src/vision: images and video are off\n");
#endif
        }
        if (tower) std::printf("nibbler: vision: %s; pictures up to %lld pixels; http(s) URLs %s\n", tower->describe().c_str(),
                               static_cast<long long>(cfg.vision.image_max_pixels),
                               cfg.vision.image_fetch ? "fetched" : "refused (--no-image-fetch)");
    } else {
        std::printf("nibbler: vision off (--no-vision)\n");
    }
    std::unique_ptr<fp4::Engine> engine;
    if (fake) {
        cfg.model_path = model_dir + " (fake engine)";
        engine = std::make_unique<fp4::server::FakeEngine>(tok, fo);
    } else {
#ifdef FP4_WITH_ENGINE
        if (minicpm && fo.n_ctx == 524288) {
            fo.n_ctx = 32768;
            std::printf("nibbler: MiniCPM context %d (the model serves at most 32768)\n", fo.n_ctx);
        }
        if (minicpm && fo.n_ctx > 32768) {
            std::fprintf(stderr, "nibbler: the MiniCPM text model serves a context of at most 32768, not %d\n",
                         fo.n_ctx);
            return 1;
        }
        fp4::Settings es;
        es.model_dir = model_dir;
        es.drafter = minicpm ? mc_dspark : true;
        es.drafter_dir = minicpm ? mc_drafter_dir : mp.drafter_dir;
        es.w4_file = mp.w4_file;
        es.max_context = fo.n_ctx;
        es.slots = fo.slots;
        es.kv_gib = kv_gib;
        auto e = fp4::Engine::open(es);
        if (!e) {
            std::fprintf(stderr, "nibbler: the engine did not start: %s\n", e.error().message.c_str());
            return 1;
        }
        engine = std::move(*e);
        cfg.model_path = model_dir;
#endif
    }
    fp4::server::ApiServer server(cfg, *engine, tok, tower.get());
    if (!server.start()) {
        std::fprintf(stderr, "nibbler: %s\n", server.error());
        return 1;
    }
    if (fake)
        std::printf("nibbler: fake engine, %s on http://%s:%u, %d slots, context %d, %.0f tok/s, read %.0f tok/s\n",
                    cfg.model_id.c_str(), cfg.address.c_str(), server.port(), fo.slots, fo.n_ctx, fo.decode_tok_s,
                    fo.prompt_tok_s);
    else
        std::printf("nibbler: engine, %s on http://%s:%u, context %d\n", cfg.model_id.c_str(), cfg.address.c_str(),
                    server.port(), engine->status().n_ctx);
    std::fflush(stdout);
    g_quit = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    WaitForSingleObject(g_quit, INFINITE);
    std::printf("nibbler: stopping\n");
    server.stop(2000);
    return 0;
}
