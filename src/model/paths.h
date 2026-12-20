// paths.h - where the model files are: a models root (--models, or <exe dir>\..\models, the installed layout) or,
// without one, this machine's development folders. Header-only and standard library only, so nibbler.exe (also when
// it is built without the engine), nibbler-run.exe and the engine's defaults share it without linking a library.
#pragma once

#include <algorithm>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/model/devdirs.h"

namespace fp4::model {

// This machine's development folders (kDev*, NIBBLER_MODELS): src/model/devdirs.h.

// A models root: qwen4-nvfp4\ (the checkpoint), dflash2\ (the DFlash 2 drafter) and w4\dense-nvfp4.safetensors (our
// dense_w4 side file). The side file needs a folder of its own: the loader reads every *.safetensors of a folder.
inline constexpr const char* kRootModel = "qwen4-nvfp4";
inline constexpr const char* kRootDrafter = "dflash2";
inline constexpr const char* kRootW4Dir = "w4";
inline constexpr const char* kW4Name = "dense-nvfp4.safetensors";
inline constexpr int kShards = 11;   // model-00001-of-00011.safetensors .. model-00011-of-00011.safetensors

// What the command line gave (empty: not given).
struct ModelFlags {
    std::string models, model_dir, drafter_dir, w4_file;
};

struct ModelPaths {
    std::string model_dir, drafter_dir, w4_file;
    std::string dspark_dir;      // the DSpark drafter folder for MiniCPM (docs/minicpm/05)
    std::string root;            // the models root the other paths come from; empty: the development folders
    bool root_found = false;     // root is <exe dir>\..\models (no --models)
    std::string exe_root;        // <exe dir>\..\models, for the messages
    bool model_flag = false, drafter_flag = false, w4_flag = false;   // given by --model-dir / --drafter-dir / --w4-file
};

// --models root first, then <exe_dir>\..\models if it is a folder, then the development folders; --model-dir,
// --drafter-dir and --w4-file override single paths.
inline ModelPaths find_models(const ModelFlags& f, const std::filesystem::path& exe_dir) {
    namespace fs = std::filesystem;
    ModelPaths p;
    try {   // path::string() throws for a folder name the ANSI code page cannot hold: then no root is found
        const fs::path beside = (exe_dir / ".." / "models").lexically_normal();   // (windows.h defines `near`)
        p.exe_root = beside.string();
        std::error_code ec;
        if (!f.models.empty()) p.root = fs::path(f.models).make_preferred().string();
        else if (!exe_dir.empty() && fs::is_directory(beside, ec)) p.root = p.exe_root, p.root_found = true;
    } catch (const std::exception&) {
        p.root.clear(), p.root_found = false;
    }
    // A release build has no development folders: the models folder next to the program is expected even when it is
    // not there, so the start error names it.
    if (!kDevFolders && p.root.empty() && !p.exe_root.empty()) p.root = p.exe_root, p.root_found = true;
    const fs::path r(p.root);
    const bool dev = p.root.empty();
    p.model_flag = !f.model_dir.empty(), p.drafter_flag = !f.drafter_dir.empty(), p.w4_flag = !f.w4_file.empty();
    p.model_dir = p.model_flag ? f.model_dir : dev ? dev_model_dir() : (r / kRootModel).string();
    p.drafter_dir = p.drafter_flag ? f.drafter_dir : dev ? dev_drafter_dir() : (r / kRootDrafter).string();
    p.dspark_dir = dev ? dev_dspark_dir() : (r / "dspark").string();
    p.w4_file = p.w4_flag ? f.w4_file : dev ? dev_w4_file() : (r / kRootW4Dir / kW4Name).string();
    return p;
}

// One line for the start log: where the model files come from.
inline std::string describe_models(const ModelPaths& p) {
    const std::string dev = dev_from_env() ? std::format("NIBBLER_MODELS {}", std::getenv("NIBBLER_MODELS"))
                                           : std::string("this machine's development folders");
    std::string s = p.root.empty()  ? std::format("{} (no {})", dev, p.exe_root)
                    : p.root_found ? std::format("{} (next to the program)", p.root)
                                   : std::format("{} (--models)", p.root);
    if (p.model_flag) s += ", checkpoint " + p.model_dir + " (--model-dir)";
    if (p.drafter_flag) s += ", drafter " + p.drafter_dir + " (--drafter-dir)";
    if (p.w4_flag) s += ", side file " + p.w4_file + " (--w4-file)";
    return s;
}

// The checkpoint kind from its config.json: MiniCPM when architectures names
// MiniCPMV4_7ForConditionalGeneration (docs/minicpm), else Qwen4 (also when the file cannot be read: the file
// check then names config.json itself).
inline bool is_minicpm_model(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::ifstream f(fs::path(model_dir) / "config.json", std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str().find("MiniCPMV4_7ForConditionalGeneration") != std::string::npos;
}

// The shard files a safetensors index names (model.safetensors.index.json "weight_map" values ending in
// .safetensors), sorted and unique; empty when the index is missing or names none.
inline std::vector<std::string> index_shards(const std::string& dir) {
    namespace fs = std::filesystem;
    std::ifstream f(fs::path(dir) / "model.safetensors.index.json", std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = std::move(ss.str());
    const size_t wm = text.find("\"weight_map\"");
    if (wm == std::string::npos) return {};
    std::vector<std::string> out;
    size_t a = wm;
    while ((a = text.find('"', a)) != std::string::npos) {
        const size_t b = text.find('"', a + 1);
        if (b == std::string::npos) break;
        const size_t c = text.find(':', b + 1);
        if (c == std::string::npos) break;
        const size_t d = text.find('"', c + 1);
        if (d == std::string::npos) break;
        const size_t e = text.find('"', d + 1);
        if (e == std::string::npos) break;
        const std::string val = text.substr(d + 1, e - d - 1);
        if (val.size() > 12 && val.compare(val.size() - 12, 12, ".safetensors") == 0 &&
            std::find(out.begin(), out.end(), val) == out.end())
            out.push_back(val);
        a = e + 1;
    }
    std::sort(out.begin(), out.end());
    return out;
}

// The first file a start needs that is not there, as a message for the person starting the program ("" when all are
// there): the tokenizer files (Qwen4: tiktoken.model + tokenizer_config.json; MiniCPM: tokenizer.json +
// tokenizer_config.json); with weights also config.json and the shards (Qwen4: the 11 model-00001-of-00011 files;
// MiniCPM: model.safetensors.index.json and the shards it names), and with drafter the drafter's two files
// (MiniCPM serves without a drafter, so none). The dense_w4 side file is not checked: without it the engine runs,
// slower (core.cpp w4_open).
inline std::string missing_model_file(const ModelPaths& p, bool weights, bool drafter, bool minicpm = false) {
    namespace fs = std::filesystem;
    auto where = [&](bool flag, const char* flag_name) -> std::string {
        if (flag) return std::format("  The folder was given with {}.\n", flag_name);
        if (p.root_found) return std::format("  It belongs in the models folder next to the program, {}.\n", p.root);
        if (!p.root.empty()) return std::format("  It belongs in the models folder given with --models, {}.\n", p.root);
        return std::format("  There is no models folder next to the program ({}), so this machine's development folder "
                           "was tried.\n", p.exe_root);
    };
    const std::string installer =
        minicpm ? "  Run the Nibbler installer again to put the model files in place, or start the program with --models "
                  "<folder>, the folder that holds the MiniCPM checkpoint folder.\n"
                : "  Run the Nibbler installer again to put the model files in place, or start the program with --models "
                  "<folder>, the folder that holds qwen4-nvfp4\\, dflash2\\ and w4\\.\n";
    auto check = [&](const std::string& dir, std::string_view name, const char* what, const char* holds, bool flag,
                     const char* flag_name) -> std::string {
        std::error_code ec;
        const fs::path d = fs::path(dir).make_preferred();
        const bool no_dir = !fs::is_directory(d, ec);
        if (!no_dir && fs::is_regular_file(d / name, ec)) return {};
        std::string s = no_dir ? std::format("the {} folder is missing: {}\n", what, d.string())
                               : std::format("a model file is missing: {}\n", (d / name).string());
        s += std::format("  The {} folder {} must hold {}.\n", what, d.string(), holds);
        s += where(flag, flag_name);
        s += installer;
        return s;
    };
    static constexpr const char* kMainHolds = "config.json, tiktoken.model, tokenizer_config.json and the 11 files "
                                              "model-00001-of-00011.safetensors .. model-00011-of-00011.safetensors";
    static constexpr const char* kMainHoldsMc = "config.json, tokenizer.json, tokenizer_config.json, "
                                                "model.safetensors.index.json and the shard files it names";
    static constexpr const char* kDrafterHolds = "config.json and model.safetensors";
    const char* main_holds = minicpm ? kMainHoldsMc : kMainHolds;
    const char* tok_file = minicpm ? "tokenizer.json" : "tiktoken.model";
    for (const char* name : {tok_file, "tokenizer_config.json"})
        if (auto s = check(p.model_dir, name, "checkpoint", main_holds, p.model_flag, "--model-dir"); !s.empty()) return s;
    if (!weights) return {};
    if (auto s = check(p.model_dir, "config.json", "checkpoint", main_holds, p.model_flag, "--model-dir"); !s.empty())
        return s;
    if (minicpm) {
        // The shards the index names (docs/minicpm): every weight_map value must be present.
        const std::vector<std::string> shards = index_shards(p.model_dir);
        if (shards.empty()) {
            if (auto s = check(p.model_dir, "model.safetensors.index.json", "checkpoint", main_holds, p.model_flag,
                               "--model-dir");
                !s.empty())
                return s;
            // The index exists but names no shards: it, not a shard, is the problem.
            std::string s = std::format("a model file is unusable: {}\n",
                                        (fs::path(p.model_dir) / "model.safetensors.index.json").string());
            s += std::format("  The checkpoint folder {} must hold {}.\n", p.model_dir, main_holds);
            s += where(p.model_flag, "--model-dir");
            s += installer;
            return s;
        }
        for (const std::string& name : shards)
            if (auto s = check(p.model_dir, name, "checkpoint", main_holds, p.model_flag, "--model-dir"); !s.empty())
                return s;
        if (drafter)   // MiniCPM with its DSpark drafter (docs/minicpm/05)
            for (const char* name : {"config.json", "model.safetensors"})
                if (auto s = check(p.drafter_dir, name, "drafter", kDrafterHolds, p.drafter_flag, "--drafter-dir");
                    !s.empty())
                    return s;
        return {};
    }
    for (int k = 1; k <= kShards; ++k) {
        const std::string name = std::format("model-{:05}-of-{:05}.safetensors", k, kShards);
        if (auto s = check(p.model_dir, name, "checkpoint", main_holds, p.model_flag, "--model-dir"); !s.empty()) return s;
    }
    if (drafter)
        for (const char* name : {"config.json", "model.safetensors"})
            if (auto s = check(p.drafter_dir, name, "drafter", kDrafterHolds, p.drafter_flag, "--drafter-dir"); !s.empty())
                return s;
    return {};
}

}  // namespace fp4::model
