// Loading the Qwen4 vocabulary, the encode variants with and without special tokens, decoding and the UTF-8 stream.
// The pre-split scanner is split.h, the merging bpe.cpp.
#include "src/text/tokenizer.h"

#include <windows.h>
#include <intrin.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "src/json/json.h"
#include "src/text/hash.h"
#include "src/text/split.h"
#include "src/text/utf8.h"

namespace fp4::text {

namespace {

// tokenization_qwen4.py: 248044 base tokens + 276 special/reserved slots = the model's vocabulary.
constexpr TokenId kSpecialSlots = 276;
constexpr TokenId kExpectedVocab = 248320;

bool read_file(const std::string& path, std::vector<char>& out, std::string* error) {
    const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), static_cast<int>(path.size()), nullptr, 0);
    std::wstring wpath(static_cast<std::size_t>(wn > 0 ? wn : 0), L'\0');
    if (wn <= 0 || MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn) != wn) {
        *error = "bad path " + path;
        return false;
    }
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        *error = "cannot open " + path;
        return false;
    }
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(h, &size) && size.QuadPart >= 0 && size.QuadPart < (1ll << 30);
    if (ok) {
        out.resize(static_cast<std::size_t>(size.QuadPart));
        DWORD got = 0;
        ok = ReadFile(h, out.data(), static_cast<DWORD>(out.size()), &got, nullptr) && got == out.size();
    }
    CloseHandle(h);
    if (!ok) *error = "cannot read " + path;
    return ok;
}

struct Base64Table {
    std::int8_t v[256];
};
constexpr Base64Table make_base64() {
    Base64Table t{};
    for (int i = 0; i < 256; ++i) t.v[i] = -1;
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) t.v[static_cast<unsigned char>(a[i])] = static_cast<std::int8_t>(i);
    return t;
}
constexpr Base64Table kBase64 = make_base64();

// Just enough JSON to read tokenizer_config.json's "added_tokens_decoder": {"<id>": {"content": "<text>", ...}, ...}.
class JsonReader {
public:
    JsonReader(const char* p, const char* end) : p_(p), end_(end) {}

    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool eat(char c) {
        ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }
    bool peek(char c) {
        ws();
        return p_ < end_ && *p_ == c;
    }
    bool string(std::string& out) {
        out.clear();
        if (!eat('"')) return false;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return false;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) return false;
            const char e = *p_++;
            switch (e) {
                case '"': case '\\': case '/': out.push_back(e); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        std::uint32_t lo;
                        if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u') return false;
                        p_ += 2;
                        if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp < 0xE000) {
                        return false;
                    }
                    append_utf8(cp, out);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool skip(int depth) {
        if (depth > 64) return false;
        ws();
        if (p_ >= end_) return false;
        std::string tmp;
        switch (*p_) {
            case '"': return string(tmp);
            case '{':
                ++p_;
                if (eat('}')) return true;
                do {
                    if (!string(tmp) || !eat(':') || !skip(depth + 1)) return false;
                } while (eat(','));
                return eat('}');
            case '[':
                ++p_;
                if (eat(']')) return true;
                do {
                    if (!skip(depth + 1)) return false;
                } while (eat(','));
                return eat(']');
            default: {
                const char* s = p_;
                while (p_ < end_ && (std::strchr("+-.0123456789eEtruefalsn", *p_) != nullptr)) ++p_;
                return p_ > s;
            }
        }
    }

private:
    bool hex4(std::uint32_t& v) {
        if (end_ - p_ < 4) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    static void append_utf8(std::uint32_t cp, std::string& out) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | cp >> 6));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | cp >> 12));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        } else {
            out.push_back(static_cast<char>(0xF0 | cp >> 18));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        }
    }

    const char* p_;
    const char* end_;
};

// The names of the special tokens by id, from "added_tokens_decoder".
bool read_special_names(const std::vector<char>& file, std::vector<std::pair<long long, std::string>>& names,
                        std::string* error) {
    JsonReader r(file.data(), file.data() + file.size());
    std::string key, content;
    if (!r.eat('{')) return *error = "tokenizer_config.json: not a JSON object", false;
    bool found = false;
    if (!r.peek('}')) {
        do {
            if (!r.string(key) || !r.eat(':')) return *error = "tokenizer_config.json: bad JSON", false;
            if (key != "added_tokens_decoder") {
                if (!r.skip(1)) return *error = "tokenizer_config.json: bad JSON", false;
                continue;
            }
            found = true;
            if (!r.eat('{')) return *error = "tokenizer_config.json: added_tokens_decoder is not an object", false;
            if (r.eat('}')) continue;
            do {
                if (!r.string(key) || !r.eat(':') || !r.eat('{'))
                    return *error = "tokenizer_config.json: bad added_tokens_decoder entry", false;
                long long id = 0;
                if (key.empty() || key.size() > 9) return *error = "tokenizer_config.json: bad token id " + key, false;
                for (const char c : key) {
                    if (c < '0' || c > '9') return *error = "tokenizer_config.json: bad token id " + key, false;
                    id = id * 10 + (c - '0');
                }
                bool has_content = false;
                if (!r.peek('}')) {
                    do {
                        if (!r.string(key) || !r.eat(':')) return *error = "tokenizer_config.json: bad JSON", false;
                        if (key == "content") {
                            if (!r.string(content)) return *error = "tokenizer_config.json: content is not a string", false;
                            has_content = true;
                        } else if (!r.skip(2)) {
                            return *error = "tokenizer_config.json: bad JSON", false;
                        }
                    } while (r.eat(','));
                }
                if (!r.eat('}') || !has_content)
                    return *error = "tokenizer_config.json: added token " + std::to_string(id) + " without content", false;
                names.emplace_back(id, content);
            } while (r.eat(','));
            if (!r.eat('}')) return *error = "tokenizer_config.json: bad JSON", false;
        } while (r.eat(','));
    }
    if (!r.eat('}')) return *error = "tokenizer_config.json: bad JSON", false;
    if (!found) return *error = "tokenizer_config.json: no added_tokens_decoder", false;
    return true;
}

}  // namespace

bool file_exists(const std::string& path) {
    const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), static_cast<int>(path.size()),
                                       nullptr, 0);
    if (wn <= 0) return false;
    std::wstring wpath(static_cast<std::size_t>(wn), L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn) != wn)
        return false;
    const DWORD a = GetFileAttributesW(wpath.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

// MiniCPM's tokenizer.json (Qwen2 BPE: "model": {"type": "BPE", "vocab": {token: id}, "merges": [[a, b], ...]},
// "added_tokens": [{id, content}]). The merge ranks are the token ids minus 256 (verified below), so the rank-based
// merge of bpe.cpp applies unchanged; the pre-split pattern is the same one split.h implements.
namespace minicpm {

// ByteLevel mapping, both ways (same table as the reference tokenizer): byte -> unicode char.
struct ByteMap {
    int to_char[256];
    int to_byte[512];
    ByteMap() {
        int n = 0;
        auto add = [&](int b0, int b1) {
            for (int b = b0; b <= b1; ++b) to_char[n] = b, to_byte[b] = b, ++n;
        };
        for (int i = 0; i < 512; ++i) to_byte[i] = -1;
        add(33, 126);
        add(161, 172);
        add(174, 255);
        int o = 0;
        for (int b = 0; b < 256; ++b) {
            bool have = false;
            for (int i = 0; i < n; ++i)
                if (to_char[i] == b) {
                    have = true;
                    break;
                }
            if (!have) to_char[n] = b, to_byte[256 + o] = b, ++n, ++o;
        }
    }
};
inline const ByteMap kByteMap{};

// UTF-8 text of ByteLevel-mapped chars back to bytes. False on a char outside the mapping.
bool chars_to_bytes(std::string_view s, std::string& out) {
    out.clear();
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
        } else if ((a & 0xF8) == 0xF0 && i + 3 < s.size()) {
            c = ((a & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            i += 4;
        } else return false;
        if (c >= 512 || kByteMap.to_byte[c] < 0) return false;
        out.push_back(static_cast<char>(kByteMap.to_byte[c]));
    }
    return true;
}

}   // namespace minicpm

bool Tokenizer::load_tokenizer_json(const std::string& dir, std::string* error) {
    std::vector<char> file;
    if (!read_file(dir + "tokenizer.json", file, error)) return false;
    std::string text(file.data(), file.size());
    json::Document doc;
    json::ParseOptions po;
    po.max_nodes = 1u << 21;
    if (!doc.parse(text, po)) {
        *error = std::string("tokenizer.json: ") + json::message(doc.error().code);
        return false;
    }
    const json::Value& model = doc.root()["model"];
    if (!model.is_object() || model["type"].as_string() != "BPE" || !model["vocab"].is_object() ||
        !model["merges"].is_array()) {
        *error = "tokenizer.json: not a BPE model with vocab and merges";
        return false;
    }
    const json::Value& vocab = model["vocab"];
    const auto base = static_cast<TokenId>(vocab.size());
    if (base <= 256) {
        *error = "tokenizer.json: vocab has no merged tokens";
        return false;
    }
    // base tokens, in id order; the ids must be exactly 0 .. base-1
    std::vector<std::string> bytes(static_cast<size_t>(base));
    std::vector<char> seen(static_cast<size_t>(base), 0);
    for (const json::Member& m : vocab.members()) {
        if (!m.value.is_int64()) {
            *error = "tokenizer.json: vocab id is not an integer";
            return false;
        }
        const long long id = m.value.as_int64();
        if (id < 0 || id >= base || seen[static_cast<size_t>(id)]) {
            *error = "tokenizer.json: vocab ids are not 0 .. base-1";
            return false;
        }
        if (!minicpm::chars_to_bytes(m.key, bytes[static_cast<size_t>(id)])) {
            *error = "tokenizer.json: vocab token outside the ByteLevel mapping";
            return false;
        }
        seen[static_cast<size_t>(id)] = 1;
    }
    for (char c : seen)
        if (!c) {
            *error = "tokenizer.json: vocab ids are not 0 .. base-1";
            return false;
        }
    // blob and offsets, in id order
    std::vector<char> blob;
    std::vector<std::uint32_t> offset;
    offset.reserve(static_cast<size_t>(base) + 1);
    offset.push_back(0);
    std::size_t max_len = 0;
    for (const std::string& b : bytes) {
        if (b.size() > 255) {
            *error = "tokenizer.json: token too long";
            return false;
        }
        blob.insert(blob.end(), b.begin(), b.end());
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
        max_len = std::max(max_len, b.size());
    }
    // bytes -> rank table, as for tiktoken.model
    std::uint32_t size = 1;
    while (size < 2u * static_cast<std::uint32_t>(base)) size <<= 1;
    std::vector<Slot> slots(size, Slot{0, 0});
    const std::uint32_t mask = size - 1;
    for (TokenId id = 0; id < base; ++id) {
        const auto* b = reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]);
        const std::size_t n = offset[id + 1] - offset[id];
        const std::uint64_t h = detail::hash_bytes(b, n);
        for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & mask;; i = (i + 1) & mask) {
            Slot& s = slots[i];
            if (s.info == 0) {
                s = {static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(id) | static_cast<std::uint32_t>(n) << 24};
                break;
            }
        }
    }
    // bpe.cpp merges by rank = token id, so the merges must create tokens in increasing id order (then id order is
    // merge order): prove it, one lookup per merge. MiniCPM's vocabulary also holds tokens that no merge creates
    // (201 of them); the reference BPE can never produce those, so they are dropped from the merge table below.
    const auto merges = model["merges"].items();
    if (merges.size() > static_cast<size_t>(base) - 256) {
        *error = "tokenizer.json: more merges than merged tokens";
        return false;
    }
    std::vector<char> made(static_cast<size_t>(base), 0);
    for (TokenId id = 0; id < 256; ++id) made[static_cast<size_t>(id)] = 1;
    TokenId last = 255;
    for (size_t i = 0; i < merges.size(); ++i) {
        const auto parts = merges[i].items();
        if (parts.size() != 2 || !parts[0].is_string() || !parts[1].is_string()) {
            *error = "tokenizer.json: merge is not a pair of strings";
            return false;
        }
        std::string a, b;
        if (!minicpm::chars_to_bytes(parts[0].as_string(), a) || !minicpm::chars_to_bytes(parts[1].as_string(), b)) {
            *error = "tokenizer.json: merge outside the ByteLevel mapping";
            return false;
        }
        a += b;
        TokenId r = -1;
        const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(a.data()), a.size());
        for (std::uint32_t k = static_cast<std::uint32_t>(h >> 32) & mask;; k = (k + 1) & mask) {
            const Slot& s = slots[k];
            if (s.info == 0) break;
            if (s.tag == static_cast<std::uint32_t>(h) && (s.info >> 24) == a.size() &&
                std::memcmp(blob.data() + offset[s.info & 0xFFFFFF], a.data(), a.size()) == 0) {
                r = static_cast<TokenId>(s.info & 0xFFFFFF);
                break;
            }
        }
        if (r <= last) {
            *error = "tokenizer.json: merge order is not the token id order";
            return false;
        }
        last = r;
        made[static_cast<size_t>(r)] = 1;
    }
    if (merges.size() != static_cast<size_t>(base) - 256) {   // rebuild the table without the unreachable tokens
        std::fill(slots.begin(), slots.end(), Slot{0, 0});
        for (TokenId id = 0; id < base; ++id) {
            if (!made[static_cast<size_t>(id)]) continue;
            const auto* b = reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]);
            const std::size_t n = offset[id + 1] - offset[id];
            const std::uint64_t h = detail::hash_bytes(b, n);
            for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & mask;; i = (i + 1) & mask) {
                Slot& s = slots[i];
                if (s.info == 0) {
                    s = {static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(id) | static_cast<std::uint32_t>(n) << 24};
                    break;
                }
            }
        }
    }
    // special tokens from added_tokens, in id order; the ids must continue base .. vocab_size-1
    long long vmax = base - 1;
    for (const json::Value& a : doc.root()["added_tokens"].items()) {
        if (!a.is_object() || !a["id"].is_int64() || !a["content"].is_string()) {
            *error = "tokenizer.json: added token without id and content";
            return false;
        }
        vmax = std::max(vmax, a["id"].as_int64());
    }
    const auto vocab_size = static_cast<TokenId>(vmax + 1);
    const size_t n_special = static_cast<size_t>(vocab_size - base);
    std::vector<std::string> special(n_special);
    std::vector<char> sseen(n_special, 0);
    for (const json::Value& a : doc.root()["added_tokens"].items()) {
        const long long id = a["id"].as_int64();
        const std::string content(a["content"].as_string());
        if (id < base || id >= vocab_size || sseen[static_cast<size_t>(id - base)]) {
            *error = "tokenizer.json: added token ids are not base .. vocab-1";
            return false;
        }
        if (content.size() < 2 || content.size() > 64 || content.front() != '<' ||
            content.find('>') != content.size() - 1) {
            *error = "tokenizer.json: added token " + std::to_string(id) + " is not <...> with one '>'";
            return false;
        }
        special[static_cast<size_t>(id - base)] = content;
        sseen[static_cast<size_t>(id - base)] = 1;
    }
    for (char c : sseen)
        if (!c) {
            *error = "tokenizer.json: added token ids are not base .. vocab-1";
            return false;
        }
    std::vector<TokenId> special_slots(1024, -1);
    std::size_t smin = SIZE_MAX, smax = 0;
    for (size_t k = 0; k < n_special; ++k) {
        const std::string& name = special[k];
        smin = std::min(smin, name.size());
        smax = std::max(smax, name.size());
        blob.insert(blob.end(), name.begin(), name.end());
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
        const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
        for (std::size_t i = h & 1023;; i = (i + 1) & 1023) {
            if (special_slots[i] < 0) {
                special_slots[i] = base + static_cast<TokenId>(k);
                break;
            }
            const TokenId o = special_slots[i];
            if (std::string_view(blob.data() + offset[o], offset[o + 1] - offset[o]) == name) {
                *error = std::string("two special tokens are named ") + name;
                return false;
            }
        }
    }

    blob_ = std::move(blob);
    offset_ = std::move(offset);
    slots_ = std::move(slots);
    slot_mask_ = mask;
    special_slots_ = std::move(special_slots);
    base_tokens_ = base;
    vocab_size_ = vocab_size;
    max_len_ = max_len;
    special_min_ = smin;
    special_max_ = smax;
    minicpm_ = true;
    for (int b = 0; b < 256; ++b) {
        const auto byte = static_cast<std::uint8_t>(b);
        byte_rank_[b] = lookup(&byte, 1);
        if (byte_rank_[b] < 0) {
            *error = "tokenizer.json: byte is not a token";
            vocab_size_ = 0;
            return false;
        }
    }
    return true;
}

bool Tokenizer::load(std::string_view model_dir, std::string* error) {
    std::string dummy;
    if (error == nullptr) error = &dummy;
    std::string dir(model_dir);
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir.push_back('/');
    // No tiktoken.model: the MiniCPM layout with tokenizer.json (Qwen2 BPE) instead.
    if (!file_exists(dir + "tiktoken.model")) {
        if (file_exists(dir + "tokenizer.json")) return load_tokenizer_json(dir, error);
    }

    std::vector<char> file;
    if (!read_file(dir + "tiktoken.model", file, error)) return false;

    // tiktoken.model: one "base64(token bytes) rank" line per token; the ranks are 0, 1, 2, ... in order and are
    // the token ids. Lines end with \n or \r\n; empty lines are skipped (tiktoken's loader does both).
    std::vector<char> blob(file.size());  // the decoded bytes are fewer than the file's
    std::vector<std::uint32_t> offset;
    offset.reserve(kExpectedVocab + 1);
    offset.push_back(0);
    auto* out = reinterpret_cast<std::uint8_t*>(blob.data());
    std::uint32_t used = 0;
    std::size_t max_len = 0;
    const char* p = file.data();
    const char* const end = p + file.size();
    long long line = 0;
    while (p < end) {
        ++line;
        if (*p == '\n') {
            ++p;
            continue;
        }
        if (*p == '\r' && p + 1 < end && p[1] == '\n') {
            p += 2;
            continue;
        }
        // strict base64 (standard alphabet, '=' padding only in the last group of four), up to the space
        const std::uint32_t before = used;
        bool ok = true;
        for (;;) {
            if (end - p < 5) {  // four characters and at least the space after them
                ok = false;
                break;
            }
            const auto* q = reinterpret_cast<const unsigned char*>(p);
            const int a = kBase64.v[q[0]], b = kBase64.v[q[1]], c = kBase64.v[q[2]], d = kBase64.v[q[3]];
            p += 4;
            if ((a | b | c | d) >= 0) {
                out[used] = static_cast<std::uint8_t>(a << 2 | b >> 4);
                out[used + 1] = static_cast<std::uint8_t>((b & 15) << 4 | c >> 2);
                out[used + 2] = static_cast<std::uint8_t>((c & 3) << 6 | d);
                used += 3;
                if (*p == ' ') break;
                continue;
            }
            if (a < 0 || b < 0 || *p != ' ') ok = false;
            else if (q[2] == '=' && q[3] == '=') out[used++] = static_cast<std::uint8_t>(a << 2 | b >> 4);
            else if (c >= 0 && q[3] == '=') {
                out[used] = static_cast<std::uint8_t>(a << 2 | b >> 4);
                out[used + 1] = static_cast<std::uint8_t>((b & 15) << 4 | c >> 2);
                used += 2;
            } else ok = false;
            break;
        }
        if (!ok) {
            *error = "tiktoken.model line " + std::to_string(line) + ": not \"base64 rank\"";
            return false;
        }
        ++p;  // the space
        long long rank = 0;
        const char* digits = p;
        while (p < end && *p >= '0' && *p <= '9' && p - digits < 10) rank = rank * 10 + (*p++ - '0');
        const bool has_digits = p != digits;
        if (p < end && *p == '\r') ++p;
        if (!has_digits || (p < end && *p != '\n')) {
            *error = "tiktoken.model line " + std::to_string(line) + ": bad rank";
            return false;
        }
        if (p < end) ++p;
        const std::size_t len = used - before;
        if (rank != static_cast<long long>(offset.size()) - 1 || len > 255) {
            *error = "tiktoken.model line " + std::to_string(line) + ": rank out of order or token too long";
            return false;
        }
        if (len > max_len) max_len = len;
        offset.push_back(used);
    }
    blob.resize(used);
    const auto base = static_cast<TokenId>(offset.size() - 1);
    if (base + kSpecialSlots != kExpectedVocab) {
        *error = "tiktoken.model: " + std::to_string(base) + " tokens, expected " +
                 std::to_string(kExpectedVocab - kSpecialSlots);
        return false;
    }

    // bytes -> rank: open addressing at load factor below one half
    std::uint32_t size = 1;
    while (size < 2u * static_cast<std::uint32_t>(base)) size <<= 1;
    std::vector<Slot> slots(size, Slot{0, 0});
    const std::uint32_t mask = size - 1;
    // hashes first, then the inserts with the slot of a later token prefetched: the table is larger than the caches
    std::vector<std::uint64_t> hashes(static_cast<std::size_t>(base));
    for (TokenId id = 0; id < base; ++id)
        hashes[id] = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]),
                                        offset[id + 1] - offset[id]);
    constexpr TokenId kAhead = 16;
    for (TokenId id = 0; id < base; ++id) {
        if (id + kAhead < base) __prefetch(&slots[static_cast<std::uint32_t>(hashes[id + kAhead] >> 32) & mask]);
        const auto* b = reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]);
        const std::size_t n = offset[id + 1] - offset[id];
        const std::uint64_t h = hashes[id];
        const auto tag = static_cast<std::uint32_t>(h);
        for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & mask;; i = (i + 1) & mask) {
            Slot& s = slots[i];
            if (s.info == 0) {
                s = {tag, static_cast<std::uint32_t>(id) | static_cast<std::uint32_t>(n) << 24};
                break;
            }
            if (s.tag == tag && (s.info >> 24) == n &&
                std::memcmp(blob.data() + offset[s.info & 0xFFFFFF], b, n) == 0) {
                *error = "tiktoken.model: token " + std::to_string(id) + " repeats token " +
                         std::to_string(s.info & 0xFFFFFF);
                return false;
            }
        }
    }

    // special tokens: the names tokenizer_config.json gives, <|reserved_token_ID|> for the others
    if (!read_file(dir + "tokenizer_config.json", file, error)) return false;
    std::vector<std::pair<long long, std::string>> names;
    if (!read_special_names(file, names, error)) return false;
    std::vector<std::string> special(kSpecialSlots);
    for (auto& [id, name] : names) {
        if (id < base || id >= kExpectedVocab) {
            *error = "tokenizer_config.json: added token " + std::to_string(id) + " outside the special range";
            return false;
        }
        special[static_cast<std::size_t>(id - base)] = std::move(name);
    }
    std::vector<TokenId> special_slots(1024, -1);
    std::size_t smin = SIZE_MAX, smax = 0;
    for (TokenId k = 0; k < kSpecialSlots; ++k) {
        std::string& name = special[static_cast<std::size_t>(k)];
        if (name.empty()) name = "<|reserved_token_" + std::to_string(base + k) + "|>";
        // encode_with_special finds a special token from its '<' to the first '>' after it, so every name must be
        // '<' ... '>' with no other '>' in it (true for all 276).
        if (name.size() < 2 || name.size() > 64 || name.front() != '<' || name.find('>') != name.size() - 1) {
            *error = "special token " + std::to_string(base + k) + " is not <...> with one '>'";
            return false;
        }
        smin = std::min(smin, name.size());
        smax = std::max(smax, name.size());
        blob.insert(blob.end(), name.begin(), name.end());
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
        const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
        for (std::size_t i = h & 1023;; i = (i + 1) & 1023) {
            if (special_slots[i] < 0) {
                special_slots[i] = base + k;
                break;
            }
            const TokenId o = special_slots[i];
            if (std::string_view(blob.data() + offset[o], offset[o + 1] - offset[o]) == name) {
                *error = "two special tokens are named " + name;
                return false;
            }
        }
    }

    blob_ = std::move(blob);
    offset_ = std::move(offset);
    slots_ = std::move(slots);
    slot_mask_ = mask;
    special_slots_ = std::move(special_slots);
    base_tokens_ = base;
    vocab_size_ = kExpectedVocab;
    max_len_ = max_len;
    special_min_ = smin;
    special_max_ = smax;
    for (int b = 0; b < 256; ++b) {
        const auto byte = static_cast<std::uint8_t>(b);
        byte_rank_[b] = lookup(&byte, 1);
        if (byte_rank_[b] < 0) {
            *error = "tiktoken.model: byte " + std::to_string(b) + " is not a token";
            vocab_size_ = 0;
            return false;
        }
    }
    return true;
}

TokenId Tokenizer::special_id(std::string_view name) const {
    if (special_slots_.empty() || name.size() < special_min_ || name.size() > special_max_) return -1;
    const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
    for (std::size_t i = h & 1023;; i = (i + 1) & 1023) {
        const TokenId id = special_slots_[i];
        if (id < 0) return -1;
        if (token_bytes(id) == name) return id;
    }
}

void Tokenizer::encode(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_valid(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_valid(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_with_special(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_specials(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    // the replacement touches only bytes >= 0x80, so it cannot make or break the (ASCII) text of a special token
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_specials(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t seg = 0, i = 0;
    while (i < n) {
        const void* lt = std::memchr(s + i, '<', n - i);
        if (lt == nullptr) break;
        i = static_cast<std::size_t>(static_cast<const std::uint8_t*>(lt) - s);
        const std::size_t limit = std::min(n, i + special_max_);
        const void* gt = i + 1 < limit ? std::memchr(s + i + 1, '>', limit - i - 1) : nullptr;
        if (gt != nullptr) {
            const std::size_t j = static_cast<std::size_t>(static_cast<const std::uint8_t*>(gt) - s) + 1;
            const TokenId id = special_id({reinterpret_cast<const char*>(s + i), j - i});
            if (id >= 0) {
                encode_valid(s + seg, i - seg, out);
                out.push_back(id);
                seg = i = j;
                continue;
            }
        }
        ++i;
    }
    encode_valid(s + seg, n - seg, out);
}

bool Tokenizer::decode(std::span<const TokenId> ids, std::string& out) const {
    bool ok = true;
    for (const TokenId id : ids) {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) {
            ok = false;
            continue;
        }
        out.append(blob_.data() + offset_[id], offset_[id + 1] - offset_[id]);
    }
    return ok;
}

void Utf8Stream::push_bytes(std::string_view bytes, std::string& out) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const std::size_t n = bytes.size();
    std::size_t i = 0;
    // finish the held-back character first: the held bytes are a valid start, so the sequence covers all of them
    while (pending_len_ > 0 && i < n) {
        std::uint8_t tmp[4];
        std::memcpy(tmp, pending_, pending_len_);
        const std::size_t take = std::min<std::size_t>(4 - pending_len_, n - i);
        std::memcpy(tmp + pending_len_, s + i, take);
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(tmp, pending_len_ + take, &len);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_ + pending_len_, s + i, take);
            pending_len_ += take;
            return;
        }
        if (k == detail::Seq::kChar) out.append(reinterpret_cast<const char*>(tmp), len);
        else out.append("\xEF\xBF\xBD", 3);
        i += len - pending_len_;
        pending_len_ = 0;
    }
    std::size_t run = i;  // start of bytes that are valid so far and not yet appended
    while (i < n) {
        if (s[i] < 0x80) {
            ++i;
            continue;
        }
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(s + i, n - i, &len);
        if (k == detail::Seq::kChar) {
            i += len;
            continue;
        }
        out.append(bytes.data() + run, i - run);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_, s + i, n - i);
            pending_len_ = n - i;
            return;
        }
        out.append("\xEF\xBF\xBD", 3);
        i += len;
        run = i;
    }
    out.append(bytes.data() + run, n - run);
}

void Utf8Stream::finish(std::string& out) {
    if (pending_len_ > 0) out.append("\xEF\xBF\xBD", 3);
    pending_len_ = 0;
}

}  // namespace fp4::text
