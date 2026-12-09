#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace sig_extract {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18) & 63]);
        out.push_back(kTbl[(v >> 12) & 63]);
        out.push_back(kTbl[(v >> 6) & 63]);
        out.push_back(kTbl[v & 63]);
        i += 3;
    }
    if (i < len) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(kTbl[(v >> 18) & 63]);
        out.push_back(kTbl[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kTbl[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

// Lightweight flat JSON object parser sufficient for API request payloads
// Supports string, number, bool, null, and flat string-array values.
struct JsonObject {
    std::map<std::string, std::string> strings;
    std::map<std::string, double> numbers;
    std::map<std::string, bool> bools;
    std::map<std::string, std::vector<std::string>> string_arrays;

    std::string get_string(const std::string& k, const std::string& def = "") const {
        auto it = strings.find(k);
        return (it != strings.end()) ? it->second : def;
    }
    double get_number(const std::string& k, double def = 0.0) const {
        auto it = numbers.find(k);
        if (it != numbers.end()) return it->second;
        auto sit = strings.find(k);
        if (sit != strings.end() && !sit->second.empty()) {
            char* endp = nullptr;
            double v = std::strtod(sit->second.c_str(), &endp);
            if (endp && endp != sit->second.c_str()) return v;
        }
        return def;
    }
    int get_int(const std::string& k, int def = 0) const {
        return static_cast<int>(std::llround(get_number(k, static_cast<double>(def))));
    }
    bool get_bool(const std::string& k, bool def = false) const {
        auto it = bools.find(k);
        if (it != bools.end()) return it->second;
        auto nit = numbers.find(k);
        if (nit != numbers.end()) return nit->second != 0.0;
        return def;
    }
};

inline bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 <= s.size()) {
                        unsigned int code = 0;
                        std::sscanf(s.substr(pos, 4).c_str(), "%x", &code);
                        if (code < 0x80) out.push_back(static_cast<char>(code));
                        pos += 4;
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline void skip_json_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
}

inline bool parse_json_object(const std::string& s, JsonObject& obj) {
    obj = JsonObject{};
    size_t pos = 0;
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') return false;
    ++pos;

    while (pos < s.size()) {
        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return true;
        }
        std::string key;
        if (!parse_json_string(s, pos, key)) return false;
        skip_json_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') return false;
        ++pos;
        skip_json_ws(s, pos);
        if (pos >= s.size()) return false;

        char c = s[pos];
        if (c == '"') {
            std::string val;
            if (!parse_json_string(s, pos, val)) return false;
            obj.strings[key] = std::move(val);
        } else if (c == '[') {
            ++pos;
            std::vector<std::string> arr;
            skip_json_ws(s, pos);
            while (pos < s.size() && s[pos] != ']') {
                skip_json_ws(s, pos);
                if (s[pos] == '"') {
                    std::string item;
                    if (!parse_json_string(s, pos, item)) return false;
                    arr.push_back(std::move(item));
                } else {
                    // Skip non-string element until ',' or ']'
                    while (pos < s.size() && s[pos] != ',' && s[pos] != ']') ++pos;
                }
                skip_json_ws(s, pos);
                if (pos < s.size() && s[pos] == ',') ++pos;
            }
            if (pos >= s.size() || s[pos] != ']') return false;
            ++pos;
            obj.string_arrays[key] = std::move(arr);
        } else if (s.compare(pos, 4, "true") == 0) {
            obj.bools[key] = true;
            pos += 4;
        } else if (s.compare(pos, 5, "false") == 0) {
            obj.bools[key] = false;
            pos += 5;
        } else if (s.compare(pos, 4, "null") == 0) {
            pos += 4;
        } else if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const char* start = s.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            obj.numbers[key] = v;
            pos = static_cast<size_t>(endp - s.c_str());
        } else if (c == '{') {
            // Skip nested object safely
            int depth = 0;
            bool in_str = false;
            while (pos < s.size()) {
                char ch = s[pos++];
                if (in_str) {
                    if (ch == '\\' && pos < s.size()) ++pos;
                    else if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == '{') ++depth;
                    else if (ch == '}') {
                        if (--depth == 0) break;
                    }
                }
            }
        } else {
            return false;
        }

        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
        } else if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return true;
        }
    }
    return false;
}

} // namespace sig_extract
