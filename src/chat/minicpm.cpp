// minicpm.cpp - the MiniCPM-V 4.7 text chat format, from the checkpoint's chat template (text-only, no tools,
// no vision): system/user/assistant turns with <think> blocks, ending with an open <think> generation prompt.
// Fills chat::Prompt the same way Encoder does (ids, segments, turns, effort), so the server path is shared.
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "src/chat/chat.h"

namespace fp4::chat {
namespace {

std::string_view trim(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

// The template's assistant split: reasoning is the text after the last <think> before the first </think>.
void split_reasoning(std::string_view content, std::string_view& reasoning, std::string_view& answer) {
    reasoning = {};
    answer = content;
    const size_t close = content.find("</think>");
    if (close == std::string_view::npos) return;
    const std::string_view head = content.substr(0, close);
    const size_t open = head.rfind("<think>");
    reasoning = trim(open == std::string_view::npos ? head : head.substr(open + 7));
    answer = trim(content.substr(close + 8));
}

bool parse_role(std::string_view s, Role& role) {
    if (s == "system") role = Role::system;
    else if (s == "user") role = Role::user;
    else if (s == "assistant") role = Role::assistant;
    else if (s == "tool") role = Role::tool;
    else return false;
    return true;
}

}   // namespace

bool encode_minicpm(const text::Tokenizer& tok, const json::Value& request, Prompt& out, std::string* error,
                    const EncodeOptions& options) {
    std::string dummy;
    if (error == nullptr) error = &dummy;
    out = Prompt{};
    const json::Value& messages = request["messages"];
    if (!messages.is_array() || messages.size() == 0) {
        *error = "messages: send a non-empty list of messages";
        return false;
    }
    // Text-only M2: no tools, no vision parts.
    if (const json::Value* tools = request.find("tools");
        tools && tools->is_array() && tools->size() > 0) {
        *error = "tools: tools are not served for this model";
        return false;
    }
    if (const json::Value* tc = request.find("tool_choice");
        tc && !tc->is_null() && tc->as_string() != "auto" && tc->as_string() != "none") {
        *error = "tool_choice: tools are not served for this model";
        return false;
    }
    // Effort: off-like values close the thinking, everything else thinks (the template default).
    Effort effort = Effort::high;
    auto effort_word = [&](const json::Value& v) {
        if (!v.is_string()) return false;
        const std::string_view w = v.as_string();
        if (w == "off" || w == "none" || w == "minimal") effort = Effort::off;
        return true;
    };
    if (const json::Value* r = request.find("reasoning_effort"); r && !r->is_null()) {
        if (!effort_word(*r)) {
            *error = "reasoning_effort: send a string";
            return false;
        }
    } else if (const json::Value& reasoning = request["reasoning"];
               reasoning.is_object() && !reasoning["effort"].is_null()) {
        if (!effort_word(reasoning["effort"])) {
            *error = "reasoning.effort: send a string";
            return false;
        }
    }
    out.effort = effort;
    out.tool_choice = ToolChoice::automatic;

    const TokenId im_start = tok.special_id("<|im_start|>");
    const TokenId im_end = tok.special_id("<|im_end|>");
    const TokenId think_open = tok.special_id("<think>");
    const TokenId think_close = tok.special_id("</think>");
    if (im_start < 0 || im_end < 0 || think_open < 0 || think_close < 0) {
        *error = "the tokenizer has no chat control tokens";
        return false;
    }
    auto special = [&](std::string_view text, int32_t message, Role role) {
        const uint32_t b = static_cast<uint32_t>(out.ids.size());
        tok.encode_with_special(text, out.ids);
        const uint32_t e = static_cast<uint32_t>(out.ids.size());
        out.segments.push_back(Segment{b, e, 0, 0, true});
        if (options.want_text) out.text.append(text);
        (void)message;
        (void)role;
    };
    auto text_seg = [&](std::string_view text, int32_t message, Role role) {
        const uint32_t b = static_cast<uint32_t>(out.ids.size());
        tok.encode(text, out.ids);
        const uint32_t e = static_cast<uint32_t>(out.ids.size());
        out.segments.push_back(Segment{b, e, 0, 0, false});
        if (options.want_text) out.text.append(text);
        (void)message;
        (void)role;
    };
    bool seen_system = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        const json::Value& m = messages[i];
        if (!m.is_object() || !m["role"].is_string()) {
            *error = "messages[" + std::to_string(i) + "]: send {role, content}";
            return false;
        }
        Role role;
        if (!parse_role(m["role"].as_string(), role) || role == Role::tool) {
            *error = "messages[" + std::to_string(i) + "]: role is system, user or assistant";
            return false;
        }
        if (!m["content"].is_string()) {
            *error = "messages[" + std::to_string(i) + "]: content is text (no image or video parts)";
            return false;
        }
        if (role == Role::system) {
            if (i != 0 || seen_system) {
                *error = "messages: one system message, first";
                return false;
            }
            seen_system = true;
        }
        const std::string_view content = trim(m["content"].as_string());
        const uint32_t t0 = static_cast<uint32_t>(out.ids.size());
        const int32_t mi = static_cast<int32_t>(i);
        if (role == Role::system) {
            special("<|im_start|>system\n", mi, role);
            text_seg(content, mi, role);
            special("<|im_end|>\n", mi, role);
        } else if (role == Role::user) {
            special("<|im_start|>user\n", mi, role);
            text_seg(content, mi, role);
            special("<|im_end|>\n", mi, role);
        } else {
            std::string_view reasoning, answer;
            split_reasoning(content, reasoning, answer);
            special("<|im_start|>assistant\n", mi, role);
            special("<think>\n", mi, role);
            text_seg(reasoning, mi, role);
            special("\n</think>\n\n", mi, role);
            text_seg(answer, mi, role);
            special("<|im_end|>\n", mi, role);
        }
        out.turns.push_back(Turn{mi, role, t0, static_cast<uint32_t>(out.ids.size())});
    }
    if (options.add_generation_prompt) {
        const uint32_t t0 = static_cast<uint32_t>(out.ids.size());
        special("<|im_start|>assistant\n", kGenerationPrompt, Role::assistant);
        if (effort == Effort::off) {
            special("<think>\n\n</think>\n\n", kGenerationPrompt, Role::assistant);
        } else {
            special("<think>\n", kGenerationPrompt, Role::assistant);
        }
        out.turns.push_back(Turn{kGenerationPrompt, Role::assistant, t0, static_cast<uint32_t>(out.ids.size())});
    }
    return true;
}

}   // namespace fp4::chat
