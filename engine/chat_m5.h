// The Mistral 5 Nano chat protocol (tokenizer version v15, Tekken): OpenAI-style messages and tools to token ids, and
// generated ids back to reasoning, content and tool calls. It follows the model's own library (mistral_common:
// ChatCompletionRequest.from_openai, InstructRequestNormalizerV15, MistralRequestValidatorV15 in its default mode,
// InstructTokenizerV15) step by step: a control token goes in by its id, every piece of data is encoded on its own
// and can never become a control token. Checked against that library by tools/check_chat_m5.py.
//
//   <s> [SYSTEM_PROMPT]..[/SYSTEM_PROMPT]  [AVAILABLE_TOOLS][{..}, ..][/AVAILABLE_TOOLS] [MODEL_SETTINGS]{..}[/MODEL_SETTINGS]
//   [INST]..[/INST]  [THINK]..[/THINK] text [TOOL_CALLS]name[ARGS]{..} </s>  [TOOL_RESULTS]..[/TOOL_RESULTS]
//
// The tool list and the model settings stand before the first user message, wherever that is, and nowhere when
// there is none. Images and audio are refused for now.
//
// Three known differences from the library, all in input that is malformed or extreme:
//   - a schema whose "pattern" (or a patternProperties key) is not a valid regular expression is accepted here and
//     refused there: the patterns are not compiled;
//   - tool-call arguments given as a JSON string nested deeper than 32 levels are refused here (the depth limit of
//     json.h) and accepted there;
//   - a high surrogate escape followed by a \u escape that is no low surrogate ("\ud800\u0041") is combined by
//     json.h, so its ids differ; a lone surrogate otherwise becomes U+FFFD in both.
#pragma once
#include "chat_q4.h"                                         // SegIds: the ids of a long segment are kept
#include <chrono>

struct ChatM5 {
    Tok &tok; std::vector<int> ids; std::string err, rendered; bool keep_text = false; SegIds *kept = nullptr;   // rendered: the text with the control tokens' names, kept for tests
    size_t prefix_at = 0;                                    // where the reply that the model continues begins in ids (their end when there is none)
    double tokms = 0;                                        // what the tokenizer took of encode, in ms
    int BOS, EOS, INST, INST_E, TOOLS, TOOLS_E, RESULTS, RESULTS_E, CALLS, SYS, SYS_E, ARGS, THINK, THINK_E, SET, SET_E;
    explicit ChatM5(Tok &t) : tok(t) {
        BOS = t.special_id("<s>"); EOS = t.special_id("</s>"); INST = t.special_id("[INST]"); INST_E = t.special_id("[/INST]");
        TOOLS = t.special_id("[AVAILABLE_TOOLS]"); TOOLS_E = t.special_id("[/AVAILABLE_TOOLS]"); RESULTS = t.special_id("[TOOL_RESULTS]"); RESULTS_E = t.special_id("[/TOOL_RESULTS]");
        CALLS = t.special_id("[TOOL_CALLS]"); SYS = t.special_id("[SYSTEM_PROMPT]"); SYS_E = t.special_id("[/SYSTEM_PROMPT]"); ARGS = t.special_id("[ARGS]");
        THINK = t.special_id("[THINK]"); THINK_E = t.special_id("[/THINK]"); SET = t.special_id("[MODEL_SETTINGS]"); SET_E = t.special_id("[/MODEL_SETTINGS]");
    }
    bool has_tokens() const { for (const int v : {BOS, EOS, INST, INST_E, TOOLS, TOOLS_E, RESULTS, RESULTS_E, CALLS, SYS, SYS_E, ARGS, THINK, THINK_E, SET, SET_E}) if (v < 0) return false; return true; }

    void ctl(int id) { ids.push_back(id); if (keep_text) tok.bytes(id, rendered); }
    // A surrogate on its own (JSON can write one as an escape) is no character: the library encodes U+FFFD in its place.
    static bool lone(const std::string &s, std::string &o) {
        size_t from = 0;
        for (size_t i = s.find('\xED'); i != std::string::npos && i + 2 < s.size(); i = s.find('\xED', i + 1))
            if ((unsigned char)s[i + 1] >= 0xA0) { o.append(s, from, i - from); o += "\xEF\xBF\xBD"; from = i + 3; i += 2; }
        if (!from) return false;
        o.append(s, from, std::string::npos); return true;
    }
    void dt(const std::string &given) {
        std::string fixed; const std::string &s = lone(given, fixed) ? fixed : given;
        if (s.empty()) return; if (keep_text) rendered += s;
        const auto t0 = std::chrono::steady_clock::now(); std::vector<int> room;
        const std::vector<int> &v = kept ? kept->of(tok, s, false, room) : (room = tok.encode(s, false));
        tokms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ids.insert(ids.end(), v.begin(), v.end());
    }
    bool fail(const std::string &m) { if (err.empty()) err = m; return false; }

    // ---- the request as the library reads it ------------------------------------------------------------------------
    enum Role { System, User, Assistant, Tool };
    bool allow_images = false;
    struct Part { bool think = false, closed = true; std::string text; bool image = false; };
    struct CallIn { std::string id, name, args; };                             // args: the JSON text that goes into the prompt
    struct Msg { Role role = User; int kind = 0; std::string text; std::vector<Part> parts; std::vector<CallIn> calls; bool prefix = false; std::string call_id; };   // kind: 0 no content, 1 a string, 2 parts

    // What a boolean field takes: true and false, 0 and 1, and the words for them (pydantic's lax mode).
    static bool lax_bool(const JVal &v, bool &b) {
        if (v.t == JVal::Bool) { b = v.b; return true; }
        if (v.t == JVal::Num) { b = v.n == 1; return v.n == 0 || v.n == 1; }
        if (v.t != JVal::Str) return false;
        std::string s = v.s; for (char &c : s) if (c >= 'A' && c <= 'Z') c += 32;
        for (const char *w : {"1", "on", "t", "true", "y", "yes"}) if (s == w) { b = true; return true; }
        for (const char *w : {"0", "off", "f", "false", "n", "no"}) if (s == w) { b = false; return true; }
        return false;
    }
    // Python's truth and equality of two JSON values (the reasoning fields are tested with them).
    static bool truthy(const JVal &v) { return v.t == JVal::Bool ? v.b : v.t == JVal::Num ? v.n != 0 : v.t == JVal::Str ? !v.s.empty() : v.t == JVal::Arr ? !v.a.empty() : v.t == JVal::Obj ? !v.o.empty() : false; }
    static bool py_eq(const JVal &a, const JVal &b) {
        const bool na = a.t == JVal::Bool || a.t == JVal::Num, nb = b.t == JVal::Bool || b.t == JVal::Num;
        if (na || nb) return na && nb && (a.t == JVal::Bool ? (double)a.b : a.n) == (b.t == JVal::Bool ? (double)b.b : b.n);
        if (a.t != b.t) return false;
        if (a.t == JVal::Str) return a.s == b.s;
        if (a.t == JVal::Arr) { if (a.a.size() != b.a.size()) return false; for (size_t i = 0; i < a.a.size(); ++i) if (!py_eq(a.a[i], b.a[i])) return false; return true; }
        if (a.t == JVal::Obj) {
            for (const auto &kv : a.o) { const JVal *x = b.get(kv.first.c_str()); if (!x || !py_eq(*a.get(kv.first.c_str()), *x)) return false; }
            for (const auto &kv : b.o) if (!a.has(kv.first.c_str())) return false;
        }
        return true;
    }
    // ^[a-zA-Z0-9_-]{1,64}$ as Python's re.match reads it: one line end may follow.
    static bool fn_name(const std::string &s) {
        size_t n = s.size(); if (n && s[n - 1] == '\n') --n;
        if (n < 1 || n > 64) return false;
        for (size_t i = 0; i < n; ++i) { const char c = s[i]; if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) return false; }
        return true;
    }
    // Whether Python's json.loads takes the text: the grammar of JStrict, and no integer of more than 4300 digits.
    static bool py_json(const std::string &s) {
        if (!JStrict::whole(s)) return false;
        bool in = false;
        for (size_t i = 0; i < s.size(); ++i) {
            if (in) { if (s[i] == '\\') ++i; else if (s[i] == '"') in = false; continue; }
            if (s[i] == '"') { in = true; continue; }
            if (s[i] < '0' || s[i] > '9') continue;
            size_t k = i; while (k < s.size() && s[k] >= '0' && s[k] <= '9') ++k;
            if (k - i > 4300 && !(k < s.size() && (s[k] == '.' || s[k] == 'e' || s[k] == 'E'))) return false;
            while (k < s.size() && strchr("0123456789.eE+-", s[k])) ++k;
            i = k - 1;
        }
        return true;
    }
    // A tool call's arguments given as text: json.dumps(json.loads(text)), and text that is not JSON as a JSON string.
    bool args_text(const std::string &s, std::string &o) {
        if (s.empty()) { o = "{}"; return true; }
        if (!py_json(s)) { py_str(s, o); return true; }
        JParse jp{s.data(), s.data() + s.size()}; const JVal v = jp.val();
        if (!jp.ok) return fail("tool call arguments are nested too deep");
        py_dumps(v, o); return true;
    }

    // A SCHEMA MUST BE A DRAFT 7 JSON SCHEMA: the meta-schema's rules for every keyword it names. Whether a pattern is a
    // regular expression is not looked at.
    static bool integer0(const JVal &v) { return v.t == JVal::Num && (v.s.find_first_of(".eEIN") == std::string::npos || (std::isfinite(v.n) && v.n == floor(v.n))) && !(v.n < 0); }
    static bool strings(const JVal &v) {
        if (v.t != JVal::Arr) return false;
        for (size_t i = 0; i < v.a.size(); ++i) { if (v.a[i].t != JVal::Str) return false; for (size_t k = 0; k < i; ++k) if (v.a[k].s == v.a[i].s) return false; }
        return true;
    }
    static bool simple_type(const JVal &v) { if (v.t != JVal::Str) return false; for (const char *w : {"array", "boolean", "integer", "null", "number", "object", "string"}) if (v.s == w) return true; return false; }
    static bool schemas(const JVal &v) { if (v.t != JVal::Arr || v.a.empty()) return false; for (const JVal &x : v.a) if (!schema(x)) return false; return true; }
    static bool schema(const JVal &s) {
        if (s.t == JVal::Bool) return true;
        if (s.t != JVal::Obj) return false;
        auto is = [](const std::string &k, std::initializer_list<const char *> l) { for (const char *w : l) if (k == w) return true; return false; };
        for (const auto &kv : s.o) {
            const std::string &k = kv.first; const JVal &v = *s.get(k.c_str());
            if (is(k, {"$id", "$schema", "$ref", "$comment", "title", "description", "pattern", "format", "contentMediaType", "contentEncoding"})) { if (v.t != JVal::Str) return false; }
            else if (is(k, {"readOnly", "uniqueItems"})) { if (v.t != JVal::Bool) return false; }
            else if (is(k, {"examples", "enum"})) { if (v.t != JVal::Arr) return false; }
            else if (k == "multipleOf") { if (v.t != JVal::Num || v.n <= 0) return false; }
            else if (is(k, {"maximum", "exclusiveMaximum", "minimum", "exclusiveMinimum"})) { if (v.t != JVal::Num) return false; }
            else if (is(k, {"maxLength", "minLength", "maxItems", "minItems", "maxProperties", "minProperties"})) { if (!integer0(v)) return false; }
            else if (is(k, {"additionalItems", "contains", "additionalProperties", "propertyNames", "if", "then", "else", "not"})) { if (!schema(v)) return false; }
            else if (k == "items") { if (!schema(v) && !schemas(v)) return false; }
            else if (is(k, {"allOf", "anyOf", "oneOf"})) { if (!schemas(v)) return false; }
            else if (k == "required") { if (!strings(v)) return false; }
            else if (is(k, {"definitions", "properties", "patternProperties"})) { if (v.t != JVal::Obj) return false; for (const auto &p : v.o) if (!schema(*v.get(p.first.c_str()))) return false; }
            else if (k == "dependencies") { if (v.t != JVal::Obj) return false; for (const auto &p : v.o) { const JVal &d = *v.get(p.first.c_str()); if (!schema(d) && !strings(d)) return false; } }
            else if (k == "type") {
                if (v.t == JVal::Arr) { if (v.a.empty()) return false; for (size_t i = 0; i < v.a.size(); ++i) { if (!simple_type(v.a[i])) return false; for (size_t j = 0; j < i; ++j) if (v.a[j].s == v.a[i].s) return false; } }
                else if (!simple_type(v)) return false;
            }
        }
        return true;
    }

    // A content field. Only an assistant may leave it out, and only an assistant may think.
    bool content(const JVal *c, Msg &m) {
        if (!c || c->t == JVal::Null) { m.kind = 0; return m.role == Assistant || fail("a message's content must be a string or a list of parts"); }
        if (c->t == JVal::Str) { m.kind = 1; m.text = c->s; return true; }
        if (c->t != JVal::Arr) return fail("a message's content must be a string or a list of parts");
        m.kind = 2;
        for (const JVal &p : c->a) {
            if (p.t != JVal::Obj) return fail("a content part must be an object");
            const JVal *ty = p.get("type"); if (!ty || ty->t != JVal::Str) return fail("a content part needs a type");
            Part part;
            if (ty->s == "text") { const JVal *x = p.get("text"); if (!x || x->t != JVal::Str) return fail("a text part needs a string"); part.text = x->s; }
            else if (ty->s == "thinking") {
                if (m.role != Assistant) return fail("a thinking part can only stand in an assistant message");
                const JVal *x = p.get("thinking"); if (!x || x->t != JVal::Str) return fail("a thinking part needs a string");
                part.think = true; part.text = x->s;
                if (p.has("closed") && !lax_bool(*p.get("closed"), part.closed)) return fail("a thinking part's closed must be true or false");
            }
            else if (ty->s == "image_url" && allow_images && m.role == User) part.image = true;
            else if (ty->s == "image" || ty->s == "image_url" || ty->s == "input_audio" || ty->s == "audio_url") return fail("images and audio are not supported yet");
            else return fail("unsupported content part type: " + ty->s);
            m.parts.push_back(part);
        }
        return true;
    }
    bool call_in(const JVal &tc, CallIn &c) {
        if (tc.t != JVal::Obj) return fail("a tool call must be an object");
        const JVal *id = tc.get("id"), *ty = tc.get("type"), *fn = tc.get("function");
        if (tc.has("type") && (ty->t != JVal::Str || ty->s != "function")) return fail("a tool call's type must be function");
        if (!id || id->t != JVal::Str || id->s.empty() || id->s == "null") return fail("a tool call needs an id: a string that is not empty and not null");
        if (!fn || fn->t != JVal::Obj) return fail("a tool call needs a function");
        const JVal *name = fn->get("name"), *args = fn->get("arguments");
        if (!name || name->t != JVal::Str) return fail("a tool call's name must be a string");
        if (!fn_name(name->s)) return fail("a function name must be 1 to 64 of a-z, A-Z, 0-9, _ and -");
        if (!fn->has("arguments")) return fail("a tool call needs arguments");
        c.id = id->s; c.name = name->s;
        if (args->t == JVal::Null) c.args = "{}";
        else if (args->t == JVal::Obj) py_dumps(*args, c.args);
        else if (args->t == JVal::Str) return args_text(args->s, c.args);
        else return fail("a tool call's arguments must be an object or a string");
        return true;
    }
    bool message(const JVal &j, Msg &m) {
        if (j.t != JVal::Obj) return fail("every message must be an object");
        const JVal *r = j.get("role"); const std::string role = r && r->t == JVal::Str ? r->s : "";
        if (role == "user") m.role = User; else if (role == "assistant") m.role = Assistant; else if (role == "tool") m.role = Tool; else if (role == "system" || role == "developer") m.role = System;
        else return fail("unsupported message role: " + role);
        if (!content(j.get("content"), m)) return false;
        if (m.role == Tool) {
            const JVal *id = j.get("tool_call_id"), *name = j.get("name");
            if (!id || id->t != JVal::Str || id->s.empty() || id->s == "null") return fail("a tool message needs a tool_call_id: a string that is not empty and not null");
            if (name && name->t != JVal::Null && (name->t != JVal::Str || !fn_name(name->s))) return fail("a function name must be 1 to 64 of a-z, A-Z, 0-9, _ and -");
            m.call_id = id->s;
        }
        if (m.role != Assistant) return true;
        const JVal *tc = j.get("tool_calls");
        if (tc && tc->t != JVal::Null) {
            if (tc->t != JVal::Arr) return fail("tool_calls must be a list");
            for (const JVal &c : tc->a) { m.calls.emplace_back(); if (!call_in(c, m.calls.back())) return false; }
        }
        // reasoning_content and reasoning are one field under two names; an empty one is none, and it becomes the first part.
        const JVal *rc = j.get("reasoning_content"), *rs = j.get("reasoning");
        if (rc && rc->t == JVal::Null) rc = nullptr; if (rs && rs->t == JVal::Null) rs = nullptr;
        if (rc && rs && !py_eq(*rc, *rs)) return fail("reasoning_content and reasoning must be equal");
        const JVal *th = rs ? rs : rc;
        if (!th || !truthy(*th)) return true;
        if (th->t != JVal::Str) return fail("reasoning must be a string");
        for (const Part &p : m.parts) if (p.think) return fail("a message cannot have both thinking parts and a reasoning field");
        Part first; first.think = true; first.text = th->s;
        if (m.kind == 1) { Part t; t.text = m.text; m.parts.push_back(t); m.text.clear(); }
        m.kind = 2; m.parts.insert(m.parts.begin(), first);
        return true;
    }
    // The tool list as the text between its two control tokens; empty when there are no tools.
    bool tools_text(const JVal *tools, std::string &o) {
        if (!tools || tools->t == JVal::Null) return true;
        if (tools->t == JVal::Obj && tools->o.empty()) return true;           // the library takes an empty object for no tools
        if (tools->t != JVal::Arr) return fail("tools must be a list");
        for (const JVal &t : tools->a) {
            if (t.t != JVal::Obj) return fail("a tool must be an object");
            const JVal *ty = t.get("type"), *fn = t.get("function");
            if (t.has("type") && (ty->t != JVal::Str || ty->s != "function")) return fail("a tool's type must be function");
            if (!fn || fn->t != JVal::Obj) return fail("a tool needs a function");
            const JVal *name = fn->get("name"), *desc = fn->get("description"), *par = fn->get("parameters"), *strict = fn->get("strict");
            if (!name || name->t != JVal::Str) return fail("a function's name must be a string");
            if (desc && desc->t != JVal::Null && desc->t != JVal::Str) return fail("a function's description must be a string");
            if (par && par->t != JVal::Null && par->t != JVal::Obj) return fail("a function's parameters must be an object");
            bool b; if (strict && strict->t != JVal::Null && !lax_bool(*strict, b)) return fail("a function's strict must be true or false");
            if (par && par->t == JVal::Obj && !schema(*par)) return fail("a function's parameters must be a valid Draft 7 JSON Schema");
            if (!fn_name(name->s)) return fail("a function name must be 1 to 64 of a-z, A-Z, 0-9, _ and -");
            o += o.empty() ? "[" : ", "; o += "{\"type\": \"function\", \"function\": {\"name\": "; py_str(name->s, o);
            o += ", \"description\": "; py_str(desc && desc->t == JVal::Str ? desc->s : std::string(), o);
            o += ", \"parameters\": "; if (par && par->t == JVal::Obj) py_dumps(*par, o); else o += "{}";
            o += "}}";
        }
        if (!o.empty()) o += "]";
        return true;
    }
    // The model settings as the text between their two control tokens: the setting names in order.
    bool settings_text(const JVal *effort, const JVal *format, std::string &o, std::string &effort_out) {
        effort_out = "high";
        if (effort && effort->t != JVal::Null) {
            if (effort->t != JVal::Str || (effort->s != "low" && effort->s != "high" && effort->s != "max")) return fail("reasoning_effort must be one of low, high, max");
            effort_out = effort->s;
        }
        o = "{";
        if (format && format->t != JVal::Null) {
            if (format->t != JVal::Obj) return fail("response_format must be an object");
            const JVal *ty = format->get("type"), *js = format->get("json_schema"), *sc = nullptr;
            const std::string type = !format->has("type") ? "text" : ty->t == JVal::Str ? ty->s : "";
            if (type != "text" && type != "json_object" && type != "json_schema") return fail("response_format's type must be one of text, json_object, json_schema");
            if (js && js->t != JVal::Null) {
                if (js->t != JVal::Obj) return fail("response_format's json_schema must be an object");
                const JVal *name = js->get("name"), *desc = js->get("description"), *strict = js->get("strict");
                sc = js->has("schema") ? js->get("schema") : js->get("custom_schema");
                if (!name || name->t != JVal::Str) return fail("a json_schema needs a name");
                if (desc && desc->t != JVal::Null && desc->t != JVal::Str) return fail("a json_schema's description must be a string");
                bool b; if (strict && strict->t != JVal::Null && !lax_bool(*strict, b)) return fail("a json_schema's strict must be true or false");
                if (!sc || sc->t != JVal::Obj || !schema(*sc)) return fail("a json_schema's schema must be a valid Draft 7 JSON Schema");
            } else if (type == "json_schema") return fail("response_format json_schema needs a schema");
            if (type == "json_schema") { o += "\"json_schema\": "; py_dumps(*sc, o); o += ", "; }
            else if (type == "json_object") o += "\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}, ";
        }
        o += "\"reasoning_effort\": \"" + effort_out + "\"}";
        return true;
    }

    // CONSECUTIVE MESSAGES OF ONE ROLE BECOME ONE. Their texts are joined by an empty line, the text parts of one message
    // by nothing, and an empty text is dropped; a thinking part stays a part, and with one the content is a list of parts.
    static void merge(const Msg *const *g, size_t n, Msg &o) {
        std::vector<Part> all; std::string cur;
        for (size_t i = 0; i < n; ++i) {
            const Msg &m = *g[i]; bool sep = !cur.empty();
            if (m.kind == 1) { if (m.text.empty()) continue; if (sep) cur += "\n\n"; cur += m.text; }
            else if (m.kind == 2) for (const Part &p : m.parts) {
                if (p.think || p.image) { if (!cur.empty()) { Part t; t.text.swap(cur); all.push_back(std::move(t)); } all.push_back(p); continue; }
                if (p.text.empty()) continue;
                if (!cur.empty() && sep) cur += "\n\n";
                cur += p.text; sep = false;
            }
        }
        if (all.empty()) { o.kind = 1; o.text = cur; return; }
        if (!cur.empty()) { Part t; t.text.swap(cur); all.push_back(std::move(t)); }
        o.kind = 2; o.parts.swap(all);
    }

    // messages (+ tools, settings) -> ids. effort_out is the reasoning effort in force ("high" when none is given).
    // continue_final: the last message is an assistant's and the model goes on writing it (prefix_at is where it begins);
    // a null pointer when the request does not have the field, which the library does not take as null.
    bool encode(const JVal &messages, const JVal *tools, const JVal *reasoning_effort, const JVal *response_format, const JVal *continue_final, std::string &effort_out) {
        ids.clear(); err.clear(); rendered.clear(); prefix_at = 0;
        if (!has_tokens()) return fail("the tokenizer lacks a control token of this protocol");
        if (messages.t != JVal::Arr) return fail("messages must be a list");
        std::vector<Msg> in(messages.a.size());
        for (size_t i = 0; i < in.size(); ++i) if (!message(messages.a[i], in[i])) return false;
        bool go_on = false;
        if (continue_final && !lax_bool(*continue_final, go_on)) return fail("continue_final_message must be true or false");
        if (go_on) { if (in.empty() || in.back().role != Assistant) return fail("continue_final_message needs an assistant message last"); in.back().prefix = true; }
        std::string tools_json, settings;
        if (!tools_text(tools, tools_json) || !settings_text(reasoning_effort, response_format, settings, effort_out)) return false;

        // One message a run of a role; system and tool messages stay apart, and tool results take the order of their calls.
        std::vector<Msg> a; std::vector<std::string> latest;                 // latest: the call ids since the last run of tool results
        for (size_t i = 0; i < in.size();) {
            size_t e = i; while (e < in.size() && in[e].role == in[i].role) ++e;
            std::vector<const Msg *> g; for (size_t k = i; k < e; ++k) g.push_back(&in[k]);
            const Role role = in[i].role;
            if (role == System || role == Tool) {
                const size_t from = a.size();
                for (const Msg *m : g) { a.emplace_back(); a.back().role = role; a.back().call_id = m->call_id; merge(&m, 1, a.back()); }
                if (role == Tool) {
                    struct Key { long long call, last; Msg m; }; std::vector<Key> keys;
                    for (size_t k = from; k < a.size(); ++k) {
                        Key key{(long long)1 << 60, 0, a[k]};
                        for (size_t q = 0; q < latest.size(); ++q) if (latest[q] == a[k].call_id) key.call = (long long)q;
                        for (size_t q = from; q < a.size(); ++q) if (a[q].call_id == a[k].call_id) key.last = (long long)q;
                        keys.push_back(std::move(key));
                    }
                    std::stable_sort(keys.begin(), keys.end(), [](const Key &x, const Key &y) { return x.call != y.call ? x.call < y.call : x.last < y.last; });
                    for (size_t k = 0; k < keys.size(); ++k) a[from + k] = std::move(keys[k].m);
                    latest.clear();
                }
            } else {
                a.emplace_back(); Msg &o = a.back(); o.role = role; merge(g.data(), g.size(), o);
                for (const Msg *m : g) { o.calls.insert(o.calls.end(), m->calls.begin(), m->calls.end()); o.prefix = o.prefix || m->prefix; }
                for (const CallIn &c : o.calls) latest.push_back(c.id);
            }
            i = e;
        }

        // What the validator refuses: the order of the roles, the last message, calls and results that do not pair, an empty assistant.
        if (a.empty()) return fail("a conversation must have at least one message");
        if (a.size() == 1 ? a[0].role != User && a[0].role != System : a[0].role == Tool) return fail("a conversation must start with a user or a system message");
        if (a.size() > 1 && a.back().role == Assistant && !a.back().prefix) return fail("the last message must be a user's, a tool's or a system's, or an assistant's to continue");
        for (size_t i = 1; i < a.size(); ++i) {
            const Role p = a[i - 1].role, c = a[i].role;
            if (c == Tool && p != Assistant && p != Tool) return fail("a tool message must come right after the assistant message with its call, or after another tool message");
            if (c == System && (p == Assistant || p == Tool)) return fail("a system message cannot follow an assistant or a tool message");
        }
        std::vector<std::string> expected, seen;
        auto in_list = [](const std::vector<std::string> &l, const std::string &s) { return std::find(l.begin(), l.end(), s) != l.end(); };
        for (const Msg &m : a) {
            if (m.role == Tool) {
                if (in_list(seen, m.call_id)) return fail("two tool results with one tool call id");
                if (!in_list(expected, m.call_id)) return fail("a tool result whose tool call id no call has");
                seen.push_back(m.call_id);
            } else if (m.role == Assistant) {
                if (expected.size() != seen.size()) return fail("not as many tool results as tool calls");
                expected.clear(); seen.clear();
                for (const CallIn &c : m.calls) { if (in_list(expected, c.id)) return fail("two tool calls with one id in an assistant message"); expected.push_back(c.id); }
                if (m.kind == 1 && m.text.empty() && m.calls.empty()) return fail("an assistant message must have content or tool calls");
            }
        }

        size_t first_user = a.size(); for (size_t i = a.size(); i-- > 0;) if (a[i].role == User) first_user = i;
        ctl(BOS); prefix_at = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const Msg &m = a[i];
            if (m.role == System) { ctl(SYS); dt(m.text); ctl(SYS_E); }
            else if (m.role == Tool) { ctl(RESULTS); dt(m.text); ctl(RESULTS_E); }
            else if (m.role == User) {
                if (i == first_user) { if (!tools_json.empty()) { ctl(TOOLS); dt(tools_json); ctl(TOOLS_E); } ctl(SET); dt(settings); ctl(SET_E); }
                ctl(INST);
                if (m.kind == 2) { for (const Part &p : m.parts) { if (p.image) ctl(10); else dt(p.text); } }
                else dt(m.text);
                ctl(INST_E);
            } else {
                if (m.prefix) prefix_at = ids.size();
                if (m.kind == 1) { size_t n = m.text.size(); if (m.prefix) while (n && m.text[n - 1] == ' ') --n; dt(m.text.substr(0, n)); }   // only the spaces at the end of what is continued go
                else for (const Part &p : m.parts) { if (!p.think) { dt(p.text); continue; } ctl(THINK); dt(p.text); if (p.closed) ctl(THINK_E); }
                for (const CallIn &c : m.calls) { ctl(CALLS); dt(c.name); ctl(ARGS); dt(c.args); }
                if (!m.prefix) ctl(EOS);
            }
        }
        if (!prefix_at) prefix_at = ids.size();
        return true;
    }

    // ---- the reply: ids after the prompt -> reasoning, content, tool calls -------------------------------------------
    struct Chunk { bool think = false, closed = false; std::string text; };
    struct Call { std::string name, arguments; bool object = true; };          // arguments: a JSON object as text; object false: the model wrote a JSON string, and this is what it holds
    struct Reply {
        std::vector<Chunk> chunks; std::vector<Call> calls;                    // the content as it stood: thinking and text in turn
        bool has_reasoning = false, finished = false; std::string reasoning, content;   // the thinking parts with a line end between them, the text parts as one; finished: the reply ended itself
    };

    // Bytes to text as Python's bytes.decode("utf-8", errors="replace") writes it. With more to come (last false) an
    // unfinished character at the end stays in s.
    static void utf8(std::string &s, std::string &o, bool last) {
        size_t i = 0; const size_t n = s.size();
        while (i < n) {
            const unsigned char c = s[i];
            if (c < 0x80) { o += (char)c; ++i; continue; }
            const int len = c >= 0xC2 && c <= 0xDF ? 2 : c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
            int k = 1; bool cut = false;
            for (; k < len; ++k) {
                if (i + k >= n) { cut = true; break; }
                const unsigned char d = s[i + k]; unsigned lo = 0x80, hi = 0xBF;
                if (k == 1) { if (c == 0xE0) lo = 0xA0; else if (c == 0xED) hi = 0x9F; else if (c == 0xF0) lo = 0x90; else if (c == 0xF4) hi = 0x8F; }
                if (d < lo || d > hi) break;
            }
            if (len && k == len) { o.append(s, i, len); i += len; continue; }
            if (cut && !last) break;
            o += "\xEF\xBF\xBD"; i += k;
        }
        s.erase(0, i);
    }
    // The text of ids [a, b): control tokens are left out, and the bytes between two of them are decoded on their own.
    std::string text(const std::vector<int> &v, size_t a, size_t b) const {
        std::string o, run;
        for (size_t i = a; i < b; ++i) { if (tok.is_special(v[i])) utf8(run, o, true); else tok.bytes(v[i], run); }
        utf8(run, o, true); return o;
    }
    // The arguments of a call as the model wrote them -> a Call; false when they are not a JSON object (or a JSON string, or null).
    bool arguments(const std::string &raw, Call &c) {
        if (!py_json(raw)) return false;
        JParse jp{raw.data(), raw.data() + raw.size()}; const JVal v = jp.val();
        if (!jp.ok) { size_t i = raw.find_first_not_of(" \t\r\n"); if (i == std::string::npos || raw[i] != '{') return false; c.arguments = raw; return true; }   // deeper than the reader goes: as written
        if (v.t == JVal::Str) { c.object = false; c.arguments = v.s; return true; }
        if (v.t == JVal::Null) { c.arguments = "{}"; return true; }           // the library reads null as no arguments
        if (v.t != JVal::Obj) return false;
        py_dumps(v, c.arguments); return true;
    }

    // prefix: the ids of the reply that the prompt ended with (ids from prefix_at on), gen: what the model wrote.
    // False with err set when the reply is not well formed; what could be read is in r all the same.
    bool parse(const std::vector<int> &prefix, const std::vector<int> &gen, Reply &r) {
        std::vector<int> v(prefix); v.insert(v.end(), gen.begin(), gen.end());
        const auto end = std::find(v.begin(), v.end(), EOS); r.finished = end != v.end(); v.erase(end, v.end());
        const size_t first = std::find(v.begin(), v.end(), CALLS) - v.begin(); bool broken = false;
        size_t a = 0; bool in = false;
        auto close = [&](size_t b, bool closed) {
            if (b == a) return;
            Chunk c; c.think = in; c.closed = closed; c.text = text(v, a, b); r.chunks.push_back(std::move(c)); a = b;
        };
        for (size_t i = 0; i < first; ++i) {
            if (v[i] == THINK) { if (in) { fail("a think block inside a think block"); broken = true; continue; } close(i, false); in = true; }
            else if (v[i] == THINK_E) { if (!in) { fail("the end of a think block without its start"); broken = true; continue; } close(i + 1, true); in = false; }
        }
        close(first, false);
        for (const Chunk &c : r.chunks) {
            if (!c.think) { r.content += c.text; continue; }
            if (r.has_reasoning) r.reasoning += "\n"; r.has_reasoning = true; r.reasoning += c.text;
        }
        for (size_t p = first; p < v.size();) {
            const size_t q = std::find(v.begin() + p + 1, v.end(), CALLS) - v.begin();
            const size_t g = std::find(v.begin() + p + 1, v.begin() + q, ARGS) - v.begin();
            Call c;
            if (g == q || std::find(v.begin() + g + 1, v.begin() + q, ARGS) != v.begin() + q) { fail("a tool call needs its arguments once"); broken = true; }
            else { c.name = text(v, p + 1, g); if (arguments(text(v, g + 1, q), c)) r.calls.push_back(std::move(c)); else { fail("a tool call's arguments are not a JSON object"); broken = true; } }   // the others are read all the same
            p = q;
        }
        return !broken;
    }

    // THE REPLY AS IT IS WRITTEN. One id in, the pieces it gives out: thinking and content as they grow, a call's name
    // when its arguments begin, and the arguments as the model writes them (they are JSON already; whether they are a
    // whole object is known at the end, and parse says it). The pieces of a kind together are what parse gives, the
    // arguments as the same JSON value in the model's own spelling (null where parse gives {}).
    struct Stream {
        enum Kind { Content, Reasoning, Name, Arguments };
        struct Piece { Kind kind; int call; std::string text; };               // call: which [TOOL_CALLS] of the reply, from 0 (one without arguments gives no piece); -1 outside of one
        const ChatM5 &c; int state = 0, call = -1, thinks = 0; std::string held, name; bool finished = false, broken = false;   // state: 0 content, 1 thinking, 2 a call's name, 3 its arguments, 4 a call that is broken
        explicit Stream(const ChatM5 &chat) : c(chat) {}
        void out(std::vector<Piece> &o, bool last) {
            std::string t; utf8(held, t, last); if (t.empty()) return;
            if (state == 2) { name += t; return; }
            if (state == 4) return;
            o.push_back(Piece{state == 0 ? Content : state == 1 ? Reasoning : Arguments, state == 3 ? call : -1, std::move(t)});
        }
        void push(int id, std::vector<Piece> &o) {
            if (finished) return;
            if (!c.tok.is_special(id)) { c.tok.bytes(id, held); out(o, false); return; }
            out(o, true);
            if (id == c.EOS) { end(o); finished = true; }
            else if (id == c.CALLS) { end(o); ++call; state = 2; name.clear(); }
            else if (id == c.ARGS) { if (state == 2) { o.push_back(Piece{Name, call, name}); state = 3; } else if (state == 3) { state = 4; broken = true; } }
            else if (id == c.THINK) { if (state == 0) { state = 1; if (thinks++) o.push_back(Piece{Reasoning, -1, "\n"}); } else if (state == 1) broken = true; }
            else if (id == c.THINK_E) { if (state == 1) state = 0; else if (state == 0) broken = true; }
        }
        void end(std::vector<Piece> &o) { out(o, true); if (state == 2) broken = true; }   // also when the reply was cut: a name without arguments is no call
    };
};
