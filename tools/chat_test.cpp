// Test driver for engine/chat_q4.h: chat_test <tok.bin> <in> <out>. One JSON object per line in, one per line out.
//   {"op": "encode", "messages": [...], "tools": [...], "enable_thinking": ..., "reasoning_effort": ..., "preserve_thinking": ...}
//       -> {"ids": [...], "text": "...", "effort": "..."} or {"error": "..."}
//   {"op": "parse", "prefix": [ids], "gen": [ids], "tools": [...] (optional: their schemas type the arguments)}
//   {"op": "call", "text": "...", "tools": [...]}   the text between <tool_call> and </tool_call> -> {"name": "...", "arguments": {...}} or null
//       -> {"reasoning": "..." or null, "content": "...", "calls": [{"name": "...", "arguments": {...}}]} or {"error": "..."}
#include "../engine/chat_q4.h"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    Tok t; if (!t.load(argv[1])) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    std::ifstream in(argv[2], std::ios::binary); std::ofstream out(argv[3], std::ios::binary);
    std::string line; ChatQ4 chat(t); chat.keep_text = true;
    while (std::getline(in, line)) {
        JParse jp{line.data(), line.data() + line.size()}; const JVal j = jp.val();
        std::string o;
        if (!jp.ok || !j.get("op")) { out << "{\"error\": \"bad test line\"}\n"; continue; }
        if (j.get("op")->s == "encode") {
            std::string effort;
            if (!chat.encode(*j.get("messages"), j.get("tools"), j.get("enable_thinking"), j.get("reasoning_effort"), j.get("preserve_thinking"), effort)) { o = "{\"error\": \""; jesc(chat.err, o); o += "\"}"; }
            else {
                o = "{\"ids\": ["; for (size_t i = 0; i < chat.ids.size(); ++i) { if (i) o += ","; o += std::to_string(chat.ids[i]); }
                o += "], \"text\": \""; jesc(chat.rendered, o); o += "\", \"effort\": \"" + effort + "\"}";
            }
        } else if (j.get("op")->s == "reply") {            // {"op": "reply", "text": "...", "tools": [...]}: the calls a reply yields, also when one of them is broken
            ChatQ4::Reply r; chat.err.clear(); chat.tools = j.get("tools"); chat.parse({}, t.encode(j.get("text")->s, true), r);
            o = "["; for (size_t i = 0; i < r.calls.size(); ++i) { if (i) o += ", "; o += r.calls[i].arguments; } o += "]";
        } else if (j.get("op")->s == "stream") {           // {"op": "stream", "pieces": ["..."], "tools": [...]}: the same call in pieces -> as "call", and how many pieces of arguments went out
            ChatQ4::CallStream c; c.tools = j.get("tools"); std::string a; int n = 0, names = 0;
            for (const JVal &v : j.get("pieces")->a) { const size_t z = a.size(); names += c.push(v.s, a); n += a.size() > z; }
            if (!c.end(a) || names != 1) o = "null"; else { o = "{\"name\": \""; jesc(c.name, o); o += "\", \"arguments\": " + a + ", \"pieces\": " + std::to_string(n) + "}"; }
        } else if (j.get("op")->s == "call") {
            ChatQ4::Call c; if (!ChatQ4::parse_call(j.get("text")->s, c, j.get("tools"))) o = "null";
            else { o = "{\"name\": \""; jesc(c.name, o); o += "\", \"arguments\": " + c.arguments + "}"; }
        } else {
            std::vector<int> prefix, gen; for (const JVal &v : j.get("prefix")->a) prefix.push_back((int)v.n); for (const JVal &v : j.get("gen")->a) gen.push_back((int)v.n);
            ChatQ4::Reply r; chat.err.clear(); chat.tools = j.get("tools");
            if (!chat.parse(prefix, gen, r)) { o = "{\"error\": \""; jesc(chat.err, o); o += "\"}"; }
            else {
                o = "{\"reasoning\": "; if (r.has_reasoning) { o += '"'; jesc(r.reasoning, o); o += '"'; } else o += "null";
                o += ", \"content\": \""; jesc(r.content, o); o += "\", \"calls\": [";
                for (size_t i = 0; i < r.calls.size(); ++i) { if (i) o += ", "; o += "{\"name\": \""; jesc(r.calls[i].name, o); o += "\", \"arguments\": " + r.calls[i].arguments + "}"; }
                o += "]}";
            }
        }
        out << o << "\n";
    }
    return 0;
}
