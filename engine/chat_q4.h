// The Qwen4 chat protocol: OpenAI-style messages and tools to token ids, and generated ids back to reasoning,
// content and tool calls. It follows the model's own encoder (encoding_qwen4.py in the model repository) segment by
// segment: scaffolding is encoded with control tokens recognized, message data without, and each segment on its
// own, so the ids are the ones the model was trained on and data can never become a control token.
// Checked against that encoder by tools/check_chat.py.
#pragma once
#include "json.h"

// THE IDS OF A LONG SEGMENT ARE KEPT. A conversation comes back whole with every message, and each of its segments is encoded
// on its own, so the same text has the same ids wherever it stands. The whole text is compared. Used by one thread.
struct SegIds {
    struct Kept { std::string text; bool special; std::vector<int> ids; long long used; };
    std::vector<Kept> all; size_t bytes = 0; long long now = 0; static constexpr size_t LEAST = 1024, MOST = 64u << 20;
    const std::vector<int> &of(Tok &tok, const std::string &s, bool special, std::vector<int> &room) {
        if (s.size() < LEAST || s.size() > MOST / 4) return room = tok.encode(s, special);
        if (const std::vector<int> *v = find(s, special)) return *v;
        return keep(std::string(s), special, tok.encode(s, special));
    }
    const std::vector<int> *find(const std::string &s, bool special) {
        for (Kept &k : all) if (k.special == special && k.text.size() == s.size() && !memcmp(k.text.data(), s.data(), s.size())) { k.used = ++now; return &k.ids; }
        return nullptr;
    }
    const std::vector<int> &keep(std::string &&s, bool special, std::vector<int> &&ids) {
        all.push_back(Kept{std::move(s), special, std::move(ids), ++now}); bytes += cost(all.back());
        while (bytes > MOST && all.size() > 1) {               // the one not asked for the longest goes; the newest is never that one
            size_t o = 0; for (size_t i = 1; i < all.size(); ++i) if (all[i].used < all[o].used) o = i;
            bytes -= cost(all[o]); all.erase(all.begin() + o);
        }
        return all.back().ids;
    }
    static size_t cost(const Kept &k) { return k.text.size() + k.ids.size() * 4; }
};

struct ChatQ4 {
    Tok &tok; std::vector<int> ids; std::string err, rendered; bool keep_text = false; SegIds *kept = nullptr;   // rendered: the segments' text, kept for tests
    explicit ChatQ4(Tok &t) : tok(t) {}

    void sp(const std::string &s) { if (s.empty()) return; if (keep_text) rendered += s; add(s, true); }
    void dt(const std::string &s) { if (s.empty()) return; if (keep_text) rendered += s; add(s, false); }
    double tokms = 0;                                        // what the tokenizer took of encode, in ms
    void add(const std::string &s, bool special) {
        const auto t0 = std::chrono::steady_clock::now(); std::vector<int> room; const std::vector<int> *v = nullptr;
        if (wait && s.size() >= 256) { if (kept && s.size() >= SegIds::LEAST) v = kept->find(s, special); if (!v) late.push_back(Late{s, special, ids.size()}); }
        else v = kept ? &kept->of(tok, s, special, room) : &(room = tok.encode(s, special));
        tokms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); if (v) ids.insert(ids.end(), v->begin(), v->end());
    }
    // SEGMENTS FROM 256 BYTES WAIT FOR EACH OTHER while a request is encoded: those that are not kept are noted with their place in ids, and
    // settle() encodes them together, on many threads when they are long enough together (Tok::encode_all), and puts every one in its place.
    struct Late { std::string text; bool special; size_t at; }; std::vector<Late> late; bool wait = false;
    void settle() {
        wait = false; if (late.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<Tok::Text> t(late.size()); for (size_t i = 0; i < t.size(); ++i) { t[i].s = late[i].text.data(); t[i].n = late[i].text.size(); t[i].special = late[i].special; }
        if (!tok.encode_all(t)) for (size_t i = 0; i < t.size(); ++i) t[i].ids = tok.encode(late[i].text, late[i].special);
        size_t n = ids.size(), from = 0; for (const Tok::Text &x : t) n += x.ids.size();
        std::vector<int> o; o.reserve(n);
        for (size_t i = 0; i < t.size(); ++i) { o.insert(o.end(), ids.begin() + from, ids.begin() + late[i].at); from = late[i].at; o.insert(o.end(), t[i].ids.begin(), t[i].ids.end()); }
        o.insert(o.end(), ids.begin() + from, ids.end()); ids.swap(o);
        if (kept) for (size_t i = 0; i < t.size(); ++i) if (late[i].text.size() >= SegIds::LEAST && late[i].text.size() <= SegIds::MOST / 4 && !kept->find(late[i].text, late[i].special)) kept->keep(std::move(late[i].text), late[i].special, std::move(t[i].ids));
        late.clear(); tokms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    bool fail(const std::string &m) { if (err.empty()) err = m; return false; }

    struct Seg { std::string text; bool special; };
    static std::string as_text(const JVal &v) { if (v.t == JVal::Str) return v.s; std::string o; py_dumps(v, o); return o; }

    // Python's str.strip(): the characters str.isspace() accepts.
    static bool py_space(uint32_t c) {
        return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
    }
    static std::string strip(const std::string &s, bool left, bool right) {
        std::vector<uint32_t> t; Tok::utf8_decode(s.data(), s.size(), t);
        size_t a = 0, b = t.size();
        if (left) while (a < b && py_space(t[a])) ++a;
        if (right) while (b > a && py_space(t[b - 1])) --b;
        if (a == 0 && b == t.size()) return s;
        std::string o; for (size_t i = a; i < b; ++i) Tok::utf8_put(t[i], o);
        return o;
    }

    // A content field as segments: text parts are data, media parts are placeholders between control tokens.
    bool content(const JVal *c, std::vector<Seg> &out) {
        if (!c || c->t == JVal::Null) return true;
        if (c->t == JVal::Str) { if (!c->s.empty()) out.push_back({c->s, false}); return true; }
        if (c->t != JVal::Arr) { out.push_back({as_text(*c), false}); return true; }
        for (const JVal &part : c->a) {
            if (part.t == JVal::Str) { if (!part.s.empty()) out.push_back({part.s, false}); continue; }
            if (part.t != JVal::Obj) return fail("a content part must be a string or an object");
            const JVal *ty = part.get("type"); const std::string type = ty && ty->t == JVal::Str ? ty->s : "";
            if (type == "text") { const JVal *x = part.get("text"); if (x && x->t == JVal::Str && !x->s.empty()) out.push_back({x->s, false}); else if (x && x->t != JVal::Str && x->t != JVal::Null) return fail("a text part needs a string"); }
            else if (type == "image" || type == "image_url") out.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true});
            else if (type == "video" || type == "video_url") out.push_back({"<|vision_start|><|video_pad|><|vision_end|>", true});
            else if (type == "audio" || type == "audio_url") out.push_back({"<|audio_start|><|audio_pad|><|audio_end|>", true});
            else return fail("unsupported content part type: " + type);
        }
        return true;
    }
    void put(const std::vector<Seg> &v) { for (const Seg &s : v) s.special ? sp(s.text) : dt(s.text); }

    static std::string reasoning_text(const JVal *r) {
        if (!r || r->t == JVal::Null) return "";
        if (r->t == JVal::Str) return r->s;
        if (r->t != JVal::Arr) return as_text(*r);
        std::string o;
        for (const JVal &part : r->a) {
            if (part.t == JVal::Str) { o += part.s; continue; }
            const JVal *ty = part.t == JVal::Obj ? part.get("type") : nullptr;
            if (part.t == JVal::Obj && (!ty || ty->t == JVal::Null || (ty->t == JVal::Str && ty->s == "text"))) { const JVal *x = part.get("text"); if (x && x->t == JVal::Str) o += x->s; else if (x) o += as_text(*x); }
            else o += as_text(part);
        }
        return o;
    }

    // A tool call's arguments as ordered (name, value) pairs: an object, a JSON string of one, or a list of objects.
    bool arguments(const JVal *a, JVal &hold, std::vector<std::pair<std::string, const JVal *>> &pairs) {
        if (!a || a->t == JVal::Null) return true;
        if (a->t == JVal::Str) {
            const std::string s = strip(a->s, true, true);
            if (s.empty()) return true;
            if (!JStrict::whole(s)) return fail("tool arguments not valid JSON");
            JParse jp{s.data(), s.data() + s.size()}; hold = jp.val(); a = &hold;
        }
        auto items = [&](const JVal &o) {
            for (size_t i = 0; i < o.o.size(); ++i) {
                bool seen = false; for (size_t k = 0; k < i; ++k) if (o.o[k].first == o.o[i].first) { seen = true; break; }
                if (!seen) pairs.emplace_back(o.o[i].first, o.get(o.o[i].first.c_str()));
            }
        };
        if (a->t == JVal::Obj) { items(*a); return true; }
        if (a->t == JVal::Arr) { for (const JVal &it : a->a) { if (it.t != JVal::Obj) return fail("list argument element must be an object"); items(it); } return true; }
        return fail("unsupported arguments type");
    }
    bool tool_call(const JVal &tc) {
        if (tc.t != JVal::Obj) return fail("a tool call must be an object");
        const JVal *fn = tc.get("function"); const JVal *name, *args;
        if (fn && fn->t == JVal::Obj) { name = fn->get("name"); args = fn->get("arguments"); } else { name = tc.get("name"); args = tc.get("arguments"); }
        if (name && name->t != JVal::Str) return fail("a tool call's name must be a string");
        JVal hold; std::vector<std::pair<std::string, const JVal *>> pairs;
        if (!arguments(args, hold, pairs)) return false;
        // Everything between the two control tokens is one data segment, so its ids are those of the rendered text.
        std::string body = "<function=" + (name ? name->s : std::string()) + ">\n";
        for (const auto &kv : pairs) body += "<parameter=" + kv.first + ">\n" + as_text(*kv.second) + "\n</parameter>\n";
        body += "</function>\n";
        sp("<tool_call>\n"); dt(body); sp("</tool_call>");
        return true;
    }
    bool tools_block(const JVal &tools) {
        sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const JVal &t : tools.a) {
            if (t.t != JVal::Obj) return fail("unsupported tool spec");
            const JVal *ty = t.get("type"); std::string s;
            if (ty && ty->t == JVal::Str && ty->s == "function" && t.has("function")) py_dumps(t, s);
            else { s = "{\"type\": \"function\", \"function\": "; py_dumps(t.has("function") ? *t.get("function") : t, s); s += "}"; }
            dt(s); sp("\n");
        }
        sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        sp("<tool_call>\n"); dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"); sp("</tool_call>");
        return true;
    }

    // The id text Python's str() gives a tool call id (ids are strings in practice).
    static std::string id_text(const JVal &v) {
        if (v.t == JVal::Str) return v.s;
        if (v.t == JVal::Bool) return v.b ? "True" : "False";
        std::string o; py_dumps(v, o); return o;
    }
    static const std::string &role_of(const JVal &m) { static const std::string none; const JVal *r = m.get("role"); return r && r->t == JVal::Str ? r->s : none; }

    // One assistant turn of the history. The server writes a reply it has just given with it too, as the next request will.
    bool turn(std::vector<Seg> &c, const std::string &reasoning, const JVal *calls) {
        sp("<|im_start|>assistant\n");
        // The outer white space of the content is dropped, up to the first media part from either end.
        for (Seg &s : c) { if (s.text.empty()) continue; if (s.special) break; s.text = strip(s.text, true, false); if (!s.text.empty()) break; }
        for (size_t k = c.size(); k-- > 0;) { Seg &s = c[k]; if (s.text.empty()) continue; if (s.special) break; s.text = strip(s.text, false, true); if (!s.text.empty()) break; }
        sp("<think>"); dt(strip(reasoning, true, true)); sp("</think>");
        put(c);
        if (calls && calls->t == JVal::Arr) for (const JVal &call : calls->a) if (!tool_call(call)) return false;
        sp("<|im_end|>"); sp("\n");
        return true;
    }

    // messages (+ tools, thinking controls) -> ids, ending with the generation prefix. effort_out is the effective
    // reasoning effort: with "off" the prefix closes the think block and the reply starts as content.
    bool encode(const JVal &messages, const JVal *tools, const JVal *enable_thinking, const JVal *reasoning_effort, const JVal *preserve_thinking, std::string &effort_out) {
        ids.clear(); err.clear(); rendered.clear(); late.clear(); wait = tok.threads() > 1;
        if (messages.t != JVal::Arr) return fail("messages must be an array");
        int think = -1;                                                       // -1 unset
        if (enable_thinking && enable_thinking->t != JVal::Null) { if (enable_thinking->t != JVal::Bool) return fail("enable_thinking must be true, false or null"); think = enable_thinking->b; }
        std::string effort;
        if (reasoning_effort && reasoning_effort->t != JVal::Null) {
            if (reasoning_effort->t != JVal::Str || (reasoning_effort->s != "xhigh" && reasoning_effort->s != "high" && reasoning_effort->s != "low" && reasoning_effort->s != "off"))
                return fail("reasoning_effort must be one of xhigh, high, low, off");
            effort = reasoning_effort->s;
        }
        if (think == 0) { if (!effort.empty() && effort != "off") return fail("conflicting thinking settings: enable_thinking is false and reasoning_effort is not off"); effort = "off"; }
        else if (think == 1 && effort == "off") return fail("conflicting thinking settings: enable_thinking is true and reasoning_effort is off");
        else if (effort.empty()) effort = "high";
        effort_out = effort;
        bool keep = true;
        if (preserve_thinking && preserve_thinking->t != JVal::Null) { if (preserve_thinking->t != JVal::Bool) return fail("preserve_thinking must be true, false or null"); keep = preserve_thinking->b; }
        const bool have_tools = tools && tools->t == JVal::Arr && !tools->a.empty();
        if (tools && tools->t != JVal::Null && tools->t != JVal::Arr) return fail("tools must be an array");

        // The message view: roles checked, tool results put in the order of the calls they answer.
        const size_t n = messages.a.size();
        std::vector<std::string> role(n);
        int last_user = -1;
        for (size_t i = 0; i < n; ++i) {
            if (messages.a[i].t != JVal::Obj) return fail("every message must be an object");
            role[i] = role_of(messages.a[i]); if (role[i] == "developer") role[i] = "system";
            if (role[i] != "system" && role[i] != "user" && role[i] != "assistant" && role[i] != "tool") return fail("unsupported message role: " + role[i]);
            if (role[i] == "user") last_user = (int)i;
        }
        std::vector<size_t> order; order.reserve(n);
        std::vector<std::pair<std::string, int>> calls;                       // call id -> 1-based position, of the last assistant turn
        for (size_t i = 0; i < n;) {
            if (role[i] == "assistant") {
                calls.clear();
                const JVal *tc = messages.a[i].get("tool_calls");
                if (tc && tc->t == JVal::Arr) for (size_t k = 0; k < tc->a.size(); ++k) {
                    const JVal *id = tc->a[k].t == JVal::Obj ? tc->a[k].get("id") : nullptr;
                    if (!id || id->t == JVal::Null) continue;
                    const std::string key = id_text(*id); bool dup = false;
                    for (const auto &c : calls) if (c.first == key) { dup = true; break; }
                    if (!dup) calls.emplace_back(key, (int)k + 1);
                }
                order.push_back(i++); continue;
            }
            if (role[i] != "tool") { order.push_back(i++); continue; }
            std::vector<std::pair<int, size_t>> run; bool unresolved = false;
            for (; i < n && role[i] == "tool"; ++i) {
                const JVal &tm = messages.a[i];
                const JVal *cid = tm.has("tool_call_id") ? tm.get("tool_call_id") : tm.get("id");
                int pos = 0;
                if (cid && cid->t != JVal::Null) { const std::string key = id_text(*cid); for (const auto &c : calls) if (c.first == key) { pos = c.second; break; } }
                if (!pos) unresolved = true;
                run.emplace_back(pos, i);
            }
            if (!unresolved) std::stable_sort(run.begin(), run.end(), [](const std::pair<int, size_t> &a, const std::pair<int, size_t> &b) { return a.first < b.first; });
            for (const auto &r : run) order.push_back(r.second);
        }

        // The reasoning-effort line is a system turn of its own, first; the tool list is part of it.
        sp("<|im_start|>system\n"); dt("Reasoning effort is set to " + effort + ".");
        if (have_tools) { sp("\n\n"); if (!tools_block(*tools)) return false; }
        sp("<|im_end|>\n");

        for (const size_t i : order) {
            const JVal &m = messages.a[i];
            std::vector<Seg> c;
            if (!content(m.get("content"), c)) return false;
            if (role[i] == "system") { sp("<|im_start|>system\n"); put(c); sp("<|im_end|>\n"); }
            else if (role[i] == "user") { sp("<|im_start|>user\n"); put(c); sp("<|im_end|>\n"); }
            else if (role[i] == "tool") { sp("<|im_start|>tool\n"); put(c); sp("\n<|im_end|>\n"); }
            else {
                const JVal *r = m.has("reasoning_content") ? m.get("reasoning_content") : m.get("reasoning");
                if (!turn(c, !keep && (int)i < last_user ? std::string() : reasoning_text(r), m.get("tool_calls"))) return false;
            }
        }
        sp("<|im_start|>assistant\n"); sp("<think>");
        if (effort == "off") sp("</think>");
        settle();
        return true;
    }

    // ---- the reply: ids after the generation prefix -> reasoning, content, tool calls ------------------------------
    struct Call { std::string name, arguments; };                              // arguments: a JSON object as text
    struct Reply { bool has_reasoning = false; std::string reasoning, content; std::vector<Call> calls; };

    static bool starts(const std::string &s, size_t at, const char *w) { const size_t n = strlen(w); return at + n <= s.size() && !memcmp(s.data() + at, w, n); }
    static bool nl(const std::string &s, size_t at, size_t &len) { if (starts(s, at, "\n")) { len = 1; return true; } if (starts(s, at, "\r\n")) { len = 2; return true; } return false; }

    // THE TYPES OF A CALL'S ARGUMENTS. The markup carries text only. The tool's own schema says what each one is: a string
    // parameter holding 12345 or true is that text, and a boolean written True is a boolean. Without a schema for it
    // (no tools given, a name they do not have, more than one type) a value that is JSON keeps its type.
    const JVal *tools = nullptr;                               // the request's tools, for parse(); may be null
    static const JVal *param(const JVal *tools, const std::string &fn, const std::string &key) {
        if (!tools || tools->t != JVal::Arr) return nullptr;
        for (const JVal &t : tools->a) {
            const JVal *f = t.t == JVal::Obj ? t.get("function") : nullptr; if (!f) f = &t; if (f->t != JVal::Obj) continue;
            const JVal *n = f->get("name"); if (!n || n->t != JVal::Str || n->s != fn) continue;
            const JVal *p = f->get("parameters"); p = p && p->t == JVal::Obj ? p->get("properties") : nullptr;
            return p && p->t == JVal::Obj ? p->get(key.c_str()) : nullptr;
        }
        return nullptr;
    }
    // The one type a schema allows beside null, or "" when it allows several or does not say.
    static std::string one_type(const JVal *s, bool &null) {
        if (!s || s->t != JVal::Obj) return "";
        std::string got; bool many = false;
        auto add = [&](const std::string &x) { if (x == "null") null = true; else if (got.empty()) got = x; else if (got != x) many = true; };
        if (const JVal *y = s->get("type")) {
            if (y->t == JVal::Str) add(y->s); else if (y->t == JVal::Arr) { for (const JVal &v : y->a) if (v.t == JVal::Str) add(v.s); }
        } else for (const char *k : {"anyOf", "oneOf"}) if (const JVal *l = s->get(k)) if (l->t == JVal::Arr) for (const JVal &v : l->a) { const std::string x = one_type(&v, null); if (x.empty()) { bool n = false; const JVal *vt = v.t == JVal::Obj ? v.get("type") : nullptr; if (vt && vt->t == JVal::Str && vt->s == "null") n = true; if (!n) many = true; } else add(x); }
        return many ? "" : got;
    }
    // True, False and None outside of strings as JSON writes them: the model writes a list or an object now and then as Python does.
    static std::string py_words(const std::string &s) {
        std::string o; bool in = false;
        for (size_t i = 0; i < s.size();) {
            if (in) { if (s[i] == '\\' && i + 1 < s.size()) o += s[i++]; else if (s[i] == '"') in = false; o += s[i++]; continue; }
            if (starts(s, i, "True")) { o += "true"; i += 4; } else if (starts(s, i, "False")) { o += "false"; i += 5; } else if (starts(s, i, "None")) { o += "null"; i += 4; }
            else { in = s[i] == '"'; o += s[i++]; }
        }
        return o;
    }
    static void put_value(const std::string &given, const JVal *schema, std::string &o) {
        bool null = false; const std::string ty = one_type(schema, null), b = strip(given, true, true);
        std::string v = given; if ((ty == "array" || ty == "object") && !JStrict::whole(v)) { const std::string w = py_words(v); if (JStrict::whole(w)) v = w; }
        if (null && (b == "null" || b == "None")) { o += "null"; return; }
        if (ty == "string") { py_str(v, o); return; }
        if (ty == "boolean" && (b == "True" || b == "true" || b == "False" || b == "false")) { o += b[0] == 'T' || b[0] == 't' ? "true" : "false"; return; }
        if (JStrict::whole(v)) {
            JParse jp{v.data(), v.data() + v.size()}; const JVal j = jp.val();
            if (jp.ok) {
                if (ty == "integer" && j.t == JVal::Num && fabs(j.n) < 9e15 && j.n == floor(j.n)) { o += std::to_string((long long)j.n); return; }   // 5.0 is 5
                py_dumps(j, o); return;
            }
        }
        py_str(v, o);
    }

    // The body of one tool call (the text between <tool_call> and </tool_call>) -> name and arguments.
    static bool parse_call(const std::string &t, Call &c, const JVal *tools = nullptr) {
        size_t l = 0, p = 0;
        if (!nl(t, 0, l)) return false; p = l;
        if (!starts(t, p, "<function=")) return false; p += 10;
        size_t name_end = std::string::npos, body = 0;
        for (size_t i = p; i < t.size(); ++i) if (t[i] == '>' && nl(t, i + 1, l)) { name_end = i; body = i + 1 + l; break; }
        if (name_end == std::string::npos) return false;
        size_t tail;                                                           // </function> and a line end close the text
        if (t.size() >= 12 && starts(t, t.size() - 12, "</function>\n")) tail = t.size() - 12;
        else if (t.size() >= 13 && starts(t, t.size() - 13, "</function>\r\n")) tail = t.size() - 13;
        else return false;
        if (tail < body) return false;
        c.name = t.substr(p, name_end - p);
        const std::string b = t.substr(body, tail - body);
        std::vector<std::pair<std::string, std::string>> args;
        for (size_t i = 0; i < b.size();) {
            size_t s = std::string::npos, sl = 0;
            for (size_t k = i; k < b.size(); ++k) {
                size_t x = 0;
                if (k == 0 && starts(b, 0, "<parameter=")) { s = 0; sl = 0; break; }
                if (nl(b, k, x) && starts(b, k + x, "<parameter=")) { s = k; sl = x; break; }
            }
            if (s == std::string::npos) break;
            const size_t ks = s + sl + 11;
            size_t ke = std::string::npos, vs = 0, ve = std::string::npos, after = 0;
            for (size_t k = ks; k < b.size() && ve == std::string::npos; ++k) {
                size_t x = 0;
                if (b[k] != '>' || !nl(b, k + 1, x)) continue;
                for (size_t q = k + 1 + x; q < b.size(); ++q) {               // the value ends before the first line end that </parameter> follows
                    size_t y = 0;
                    if (nl(b, q, y) && starts(b, q + y, "</parameter>")) { ke = k; vs = k + 1 + x; ve = q; after = q + y + 12; break; }
                }
            }
            if (ve == std::string::npos) { i = s + sl + 1; if (s == 0 && sl == 0) i = 1; continue; }
            const std::string key = b.substr(ks, ke - ks), val = b.substr(vs, ve - vs);
            bool set = false; for (auto &a : args) if (a.first == key) { a.second = val; set = true; break; }
            if (!set) args.emplace_back(key, val);
            i = after;
        }
        c.arguments = "{";
        for (size_t i = 0; i < args.size(); ++i) {
            if (i) c.arguments += ", ";
            py_str(args[i].first, c.arguments); c.arguments += ": ";
            put_value(args[i].second, param(tools, c.name, args[i].first), c.arguments);
        }
        c.arguments += "}";
        return true;
    }
    // A TOOL CALL AS IT IS WRITTEN. The body comes in pieces; out go the function's name as soon as its line is whole, and
    // the arguments' JSON text, whose pieces together are what parse_call gives for the whole body. A string goes out while
    // it grows, any other value when it has ended, since its type is known only then. What has been sent cannot be taken
    // back: a call that turns out broken stays unfinished with the client.
    struct CallStream {
        const JVal *tools = nullptr; std::string buf, name, key; size_t at = 0, sent = 0; int state = 0, count = 0; const JVal *schema = nullptr; bool whole = false;   // state: 0 the name, 1 between parameters, 2 in a value, 3 in a string sent as it grows
        static std::string inner(const std::string &s) { std::string o; py_str(s, o); return o.substr(1, o.size() - 2); }
        // Where the value ends: a line end and </parameter>. Not there yet: npos, and safe is how far it certainly goes on.
        size_t value_end(size_t from, size_t &after, size_t &safe) const {
            for (size_t q = from; q < buf.size(); ++q) {
                if (buf[q] != '\n' && buf[q] != '\r') continue;
                size_t l = 0; if (nl(buf, q, l) && starts(buf, q + l, "</parameter>")) { after = q + l + 12; return q; }
                for (const char *w : {"\n</parameter>", "\r\n</parameter>"}) { const size_t n = buf.size() - q; if (n < strlen(w) && !buf.compare(q, n, w, n)) { safe = q; return std::string::npos; } }
            }
            safe = buf.size(); size_t b = safe;                  // not in the middle of a character
            while (b > from && safe - b < 3 && ((unsigned char)buf[b - 1] & 0xC0) == 0x80) --b;
            if (b > from && (unsigned char)buf[b - 1] >= 0xC0) { const unsigned char u = buf[b - 1]; if (safe - b + 1 < (size_t)(u >= 0xF0 ? 4 : u >= 0xE0 ? 3 : 2)) safe = b - 1; }
            return std::string::npos;
        }
        bool push(const std::string &piece, std::string &args) {     // true: the name is known from this piece on
            buf += piece; bool named = false; size_t l = 0;
            for (;;) {
                if (state == 0) {
                    if (!nl(buf, 0, l) || !starts(buf, l, "<function=")) return named;
                    size_t i = l + 10, x = 0; while (i < buf.size() && !(buf[i] == '>' && nl(buf, i + 1, x))) ++i;
                    if (i >= buf.size()) return named;
                    name = buf.substr(l + 10, i - l - 10); at = i + 1 + x; state = 1; named = true; args += "{";
                    sent = at;                                   // the body's start: the one place a parameter may stand without a line end before it
                } else if (state == 1) {
                    size_t k = at, s = std::string::npos;
                    for (; k < buf.size(); ++k) { size_t x = 0; if (k == sent && starts(buf, k, "<parameter=")) { s = k + 11; break; } if (nl(buf, k, x) && starts(buf, k + x, "<parameter=")) { s = k + x + 11; break; } }
                    if (s == std::string::npos) return named;
                    size_t e = s, x = 0; while (e < buf.size() && !(buf[e] == '>' && nl(buf, e + 1, x))) ++e;
                    if (e >= buf.size()) return named;
                    key = buf.substr(s, e - s); at = e + 1 + x; sent = std::string::npos; schema = param(tools, name, key);
                    bool null = false; state = one_type(schema, null) == "string" && !null ? 3 : 2;
                    if (state == 3) { open(args); args += '"'; }
                } else {
                    size_t after = 0, safe = at; const size_t e = value_end(at, after, safe);
                    if (e == std::string::npos) { if (state == 3 && safe > at) { args += inner(buf.substr(at, safe - at)); at = safe; } return named; }
                    if (state == 3) args += inner(buf.substr(at, e - at)) + "\""; else { open(args); put_value(buf.substr(at, e - at), schema, args); }
                    at = after; state = 1;
                }
            }
        }
        void open(std::string &args) { if (count++) args += ", "; py_str(key, args); args += ": "; }
        bool end(std::string &args) {                                // </tool_call>: whether it was a whole call
            const size_t n = buf.size();
            whole = state == 1 && ((n >= 12 && starts(buf, n - 12, "</function>\n")) || (n >= 13 && starts(buf, n - 13, "</function>\r\n")));
            if (whole) args += "}";
            return whole;
        }
    };

    // prefilled: the ids of the think prefix the prompt ended with (<think>, or <think></think>).
    bool parse(const std::vector<int> &prefix, const std::vector<int> &gen, Reply &r) {
        const int TO = tok.encode("<think>")[0], TC = tok.encode("</think>")[0], CO = tok.encode("<tool_call>")[0], CC = tok.encode("</tool_call>")[0], END = tok.encode("<|im_end|>")[0];
        std::vector<int> v(prefix); v.insert(v.end(), gen.begin(), gen.end());
        const auto end = std::find(v.begin(), v.end(), END); v.erase(end, v.end());
        auto text = [&](size_t a, size_t b) { std::string o; for (size_t i = a; i < b; ++i) tok.bytes(v[i], o); return o; };
        size_t at = 0;
        if (!v.empty() && v[0] == TO) {
            const size_t c = std::find(v.begin() + 1, v.end(), TC) - v.begin();
            if (c == v.size()) return fail("incomplete assistant block: the think block is not closed");
            r.has_reasoning = true; r.reasoning = text(1, c); at = c + 1;
        }
        size_t first = std::find(v.begin() + at, v.end(), CO) - v.begin();
        r.content = text(at, first); bool broken = false;
        for (size_t p = first; p < v.size();) {
            const size_t c = std::find(v.begin() + p + 1, v.end(), CC) - v.begin();
            if (c == v.size()) return fail("incomplete assistant block: a tool call is not closed");
            // The model writes <tool_call> twice in a row now and then: the call begins at the last one that nothing has begun after.
            for (size_t q; (q = std::find(v.begin() + p + 1, v.begin() + c, CO) - v.begin()) < c;) { CallStream h; std::string a; if (h.push(text(p + 1, q), a)) break; p = q; }
            Call call; if (parse_call(text(p + 1, c), call, tools)) r.calls.push_back(call); else { fail("invalid tool-call function/parameter markup"); broken = true; }   // the others are read all the same
            p = std::find(v.begin() + c + 1, v.end(), CO) - v.begin();
        }
        return !broken;
    }
};
