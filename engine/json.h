// JSON for the server: a plain recursive parser (requests are small), string escaping for replies, and the two
// pieces the Qwen4 chat protocol needs to be exact: a strict validity test with Python's json.loads rules, and a
// serializer that writes what Python's json.dumps(value, ensure_ascii=False) writes after json.loads.
#pragma once
#include "tok.h"
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

struct JVal {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false; double n = 0; std::string s; std::vector<JVal> a; std::vector<std::pair<std::string, JVal>> o;   // a number keeps its text in s
    const JVal *get(const char *k) const { const JVal *r = nullptr; for (const auto &kv : o) if (kv.first == k) r = &kv.second; return r; }   // a repeated key: the last one counts
    bool has(const char *k) const { for (const auto &kv : o) if (kv.first == k) return true; return false; }
};
struct JParse {
    const char *p, *e; bool ok = true;
    bool strict_stop = false, strict_strings = false; // optional strict strings in the top-level stop value
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool lit(const char *w) { const size_t n = strlen(w); if ((size_t)(e - p) >= n && !memcmp(p, w, n)) { p += n; return true; } return false; }
    unsigned hex4() {
        unsigned v = 0;
        for (int i = 0; i < 4; ++i) {
            if (p >= e) { ok = false; return 0; }
            const char c = *p++;
            if (strict_strings && !isxdigit((unsigned char)c)) { ok = false; return 0; }
            v = v << 4 | (unsigned)(c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
        }
        return v;
    }
    std::string str() {
        std::string o; ++p;
        while (p < e && *p != '"') {
            if (*p != '\\') {
                const char *a = p;
                while (p < e && *p != '"' && *p != '\\') ++p;
                if (strict_strings) for (const char *q = a; q < p; ++q) if ((unsigned char)*q < 0x20) ok = false;
                o.append(a, p - a);
                continue;
            }
            if (++p >= e) break;
            const char c = *p++;
            if (c == 'n') o += '\n'; else if (c == 't') o += '\t'; else if (c == 'r') o += '\r'; else if (c == 'b') o += '\b'; else if (c == 'f') o += '\f';
            else if (c == 'u') {
                unsigned cp = hex4();
                if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                    p += 2;
                    const unsigned lo = hex4();
                    if (strict_strings && (lo < 0xDC00 || lo > 0xDFFF)) ok = false;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if (strict_strings && cp >= 0xD800 && cp <= 0xDFFF) ok = false;
                Tok::utf8_put(cp, o);
            } else {
                if (strict_strings && (c == '\0' || !strchr("\"\\/", c))) ok = false;
                o += c;
            }
        }
        if (p >= e) ok = false; else ++p;
        return o;
    }
    JVal val(int depth = 0) {
        JVal v; ws();
        if (p >= e || depth > 32) { ok = false; return v; }
        if (*p == '"') { v.t = JVal::Str; v.s = str(); }
        else if (*p == '{') {
            v.t = JVal::Obj; ++p; ws();
            if (p < e && *p == '}') { ++p; return v; }
            while (ok) {
                ws(); if (p >= e || *p != '"') { ok = false; break; }
                std::string k = str(); ws(); if (p >= e || *p++ != ':') { ok = false; break; }
                if (strict_stop && depth == 0 && k == "stop") {
                    strict_strings = true;
                    JVal stopped = val(depth + 1);
                    strict_strings = false;
                    v.o.emplace_back(std::move(k), std::move(stopped));
                } else v.o.emplace_back(std::move(k), val(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            v.t = JVal::Arr; ++p; ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.a.push_back(val(depth + 1)); ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
            }
        } else if (lit("true")) { v.t = JVal::Bool; v.b = true; }
        else if (lit("false")) { v.t = JVal::Bool; }
        else if (lit("null")) {}
        else if (lit("NaN")) { v.t = JVal::Num; v.n = NAN; v.s = "NaN"; }
        else if (lit("Infinity")) { v.t = JVal::Num; v.n = INFINITY; v.s = "Infinity"; }
        else if (lit("-Infinity")) { v.t = JVal::Num; v.n = -INFINITY; v.s = "-Infinity"; }
        else { char *q; v.t = JVal::Num; v.n = strtod(p, &q); if (q == p || q > e) ok = false; else { v.s.assign(p, (const char *)q); p = q; } }
        return v;
    }
};
static void jesc(const std::string &s, std::string &o) {
    static const char *hx = "0123456789abcdef";
    for (const unsigned char c : s) {
        if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\"; else if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else if (c == '\t') o += "\\t";
        else if (c < 0x20) { o += "\\u00"; o += hx[c >> 4]; o += hx[c & 15]; } else o += (char)c;
    }
}

// Whether [p, e) is one JSON value by the rules of Python's json.loads: the RFC grammar, plus NaN, Infinity and
// -Infinity, white space around it, and no raw control characters in strings.
struct JStrict {
    const char *p, *e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool lit(const char *w) { const size_t n = strlen(w); if ((size_t)(e - p) >= n && !memcmp(p, w, n)) { p += n; return true; } return false; }
    bool str() {
        ++p;
        while (p < e && *p != '"') {
            const unsigned char c = (unsigned char)*p++;
            if (c < 0x20) return false;
            if (c != '\\') continue;
            if (p >= e) return false;
            const char k = *p++;
            if (k == 'u') { for (int i = 0; i < 4; ++i) { if (p >= e || !isxdigit((unsigned char)*p)) return false; ++p; } }
            else if (!strchr("\"\\/bfnrt", k)) return false;
        }
        if (p >= e) return false;
        ++p; return true;
    }
    bool num() {
        if (p < e && *p == '-') ++p;
        if (p >= e || !isdigit((unsigned char)*p)) return false;
        if (*p == '0') ++p; else while (p < e && isdigit((unsigned char)*p)) ++p;
        if (p + 1 < e && *p == '.' && isdigit((unsigned char)p[1])) { ++p; while (p < e && isdigit((unsigned char)*p)) ++p; }
        if (p < e && (*p == 'e' || *p == 'E')) {
            const char *q = p + 1; if (q < e && (*q == '+' || *q == '-')) ++q;
            if (q < e && isdigit((unsigned char)*q)) { while (q < e && isdigit((unsigned char)*q)) ++q; p = q; }
        }
        return true;
    }
    bool val(int depth = 0) {
        ws(); if (p >= e || depth > 512) return false;
        if (*p == '"') return str();
        if (*p == '{') {
            ++p; ws(); if (p < e && *p == '}') { ++p; return true; }
            for (;;) {
                ws(); if (p >= e || *p != '"' || !str()) return false;
                ws(); if (p >= e || *p++ != ':') return false;
                if (!val(depth + 1)) return false;
                ws(); if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            ++p; ws(); if (p < e && *p == ']') { ++p; return true; }
            for (;;) {
                if (!val(depth + 1)) return false;
                ws(); if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (lit("true") || lit("false") || lit("null") || lit("NaN") || lit("Infinity") || lit("-Infinity")) return true;
        return num();
    }
    static bool whole(const std::string &s) { JStrict j{s.data(), s.data() + s.size()}; if (!j.val()) return false; j.ws(); return j.p == j.e; }
};

// json.dumps(value, ensure_ascii=False) of a value that json.loads produced: ", " and ": " between items, integers
// as written, other numbers as repr(float) writes them, strings with only the quote, the backslash and control
// characters escaped, and a repeated key once, at its first place with its last value.
static void py_float(double v, std::string &o) {
    if (std::isnan(v)) { o += "NaN"; return; }
    if (std::isinf(v)) { o += v < 0 ? "-Infinity" : "Infinity"; return; }
    char buf[64]; const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);   // shortest digits that round-trip
    std::string sci(buf, r.ptr), digits; size_t i = 0; bool neg = false;
    if (sci[i] == '-') { neg = true; ++i; }
    for (; i < sci.size() && sci[i] != 'e'; ++i) if (sci[i] != '.') digits += sci[i];
    const int ex = atoi(sci.c_str() + i + 1);
    if (neg) o += '-';
    if (ex >= -4 && ex < 16) {
        if (ex < 0) { o += "0."; o.append((size_t)(-ex - 1), '0'); o += digits; }
        else {
            for (int k = 0; k <= ex; ++k) o += k < (int)digits.size() ? digits[k] : '0';
            o += '.';
            if ((int)digits.size() > ex + 1) o.append(digits, (size_t)ex + 1, std::string::npos); else o += '0';
        }
    } else {
        o += digits[0];
        if (digits.size() > 1) { o += '.'; o.append(digits, 1, std::string::npos); }
        char t[16]; snprintf(t, sizeof t, "e%c%02d", ex < 0 ? '-' : '+', abs(ex)); o += t;
    }
}
static void py_str(const std::string &s, std::string &o) {
    static const char *hx = "0123456789abcdef";
    o += '"';
    for (const unsigned char c : s) {
        if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\"; else if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else if (c == '\t') o += "\\t";
        else if (c == '\b') o += "\\b"; else if (c == '\f') o += "\\f";
        else if (c < 0x20) { o += "\\u00"; o += hx[c >> 4]; o += hx[c & 15]; } else o += (char)c;
    }
    o += '"';
}
static void py_dumps(const JVal &v, std::string &o) {
    switch (v.t) {
    case JVal::Null: o += "null"; break;
    case JVal::Bool: o += v.b ? "true" : "false"; break;
    case JVal::Str: py_str(v.s, o); break;
    case JVal::Num:
        if (v.s.find_first_of(".eEIN") == std::string::npos) {            // an integer: its digits, without a negative zero
            size_t i = v.s[0] == '-' ? 1 : 0; const bool zero = v.s.find_first_not_of('0', i) == std::string::npos;
            o += zero ? "0" : v.s;
        } else py_float(v.n, o);
        break;
    case JVal::Arr:
        o += '[';
        for (size_t i = 0; i < v.a.size(); ++i) { if (i) o += ", "; py_dumps(v.a[i], o); }
        o += ']'; break;
    case JVal::Obj: {
        o += '{'; bool first = true;
        for (size_t i = 0; i < v.o.size(); ++i) {
            bool seen = false; for (size_t k = 0; k < i; ++k) if (v.o[k].first == v.o[i].first) { seen = true; break; }
            if (seen) continue;
            if (!first) o += ", "; first = false;
            py_str(v.o[i].first, o); o += ": "; py_dumps(*v.get(v.o[i].first.c_str()), o);
        }
        o += '}'; break; }
    }
}
