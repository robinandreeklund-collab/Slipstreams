// Test driver for engine/chat_m5.h: chat_m5_test <tok.bin> <in> <out>. One JSON object per line in, one per line out.
//   {"op": "encode", "messages": [...], "tools": [...], "reasoning_effort": ..., "response_format": ..., "continue_final_message": ...}
//       -> {"ids": [...], "text": "...", "effort": "...", "prefix_at": n} or {"error": "..."}
//   {"op": "parse", "prefix": [ids], "gen": [ids]}
//       -> {"chunks": [{"think": bool, "closed": bool, "text": "..."}], "reasoning": "..." or null, "content": "...",
//           "calls": [{"name": "...", "arguments": "...", "object": bool}], "finished": bool} and "error": "..." when the reply is not well formed
//   {"op": "stream", "gen": [ids]}   the same reply one id at a time
//       -> {"reasoning": "...", "content": "...", "calls": [{"name": "...", "arguments": "..."}], "finished": bool, "broken": bool, "pieces": n}
#include "../engine/chat_m5.h"
#include <fstream>
#include <iostream>
static void str(const std::string &s, std::string &o) { o += '"'; jesc(s, o); o += '"'; }
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    Tok t; if (!t.load(argv[1])) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    std::ifstream in(argv[2], std::ios::binary); std::ofstream out(argv[3], std::ios::binary);
    std::string line; ChatM5 chat(t); chat.keep_text = true;
    while (std::getline(in, line)) {
        JParse jp{line.data(), line.data() + line.size()}; const JVal j = jp.val();
        std::string o;
        if (!jp.ok || !j.get("op")) { out << "{\"error\": \"bad test line\"}\n"; continue; }
        const std::string op = j.get("op")->s;
        if (op == "encode") {
            std::string effort;
            if (!j.get("messages") || !chat.encode(*j.get("messages"), j.get("tools"), j.get("reasoning_effort"), j.get("response_format"), j.get("continue_final_message"), effort)) { o = "{\"error\": "; str(chat.err.empty() ? "no messages" : chat.err, o); o += "}"; }
            else {
                o = "{\"ids\": ["; for (size_t i = 0; i < chat.ids.size(); ++i) { if (i) o += ","; o += std::to_string(chat.ids[i]); }
                o += "], \"text\": "; str(chat.rendered, o); o += ", \"effort\": \"" + effort + "\", \"prefix_at\": " + std::to_string(chat.prefix_at) + "}";
            }
        } else if (op == "stream") {
            ChatM5::Stream s(chat); std::vector<ChatM5::Stream::Piece> p; std::string reasoning, content; std::vector<std::pair<std::string, std::string>> calls; std::vector<int> at;
            for (const JVal &v : j.get("gen")->a) s.push((int)v.n, p);
            s.end(p);
            for (const auto &x : p) {
                if (x.kind == ChatM5::Stream::Content) content += x.text; else if (x.kind == ChatM5::Stream::Reasoning) reasoning += x.text;
                else if (x.kind == ChatM5::Stream::Name) { calls.emplace_back(x.text, ""); at.push_back(x.call); }
                else for (size_t i = 0; i < at.size(); ++i) if (at[i] == x.call) calls[i].second += x.text;
            }
            o = "{\"reasoning\": "; str(reasoning, o); o += ", \"content\": "; str(content, o); o += ", \"calls\": [";
            for (size_t i = 0; i < calls.size(); ++i) { if (i) o += ", "; o += "{\"name\": "; str(calls[i].first, o); o += ", \"arguments\": "; str(calls[i].second, o); o += "}"; }
            o += std::string("], \"finished\": ") + (s.finished ? "true" : "false") + ", \"broken\": " + (s.broken ? "true" : "false") + ", \"pieces\": " + std::to_string(p.size()) + "}";
        } else {
            std::vector<int> prefix, gen; if (j.get("prefix")) for (const JVal &v : j.get("prefix")->a) prefix.push_back((int)v.n); for (const JVal &v : j.get("gen")->a) gen.push_back((int)v.n);
            ChatM5::Reply r; chat.err.clear(); const bool ok = chat.parse(prefix, gen, r);
            o = "{\"chunks\": [";
            for (size_t i = 0; i < r.chunks.size(); ++i) { if (i) o += ", "; o += std::string("{\"think\": ") + (r.chunks[i].think ? "true" : "false") + ", \"closed\": " + (r.chunks[i].closed ? "true" : "false") + ", \"text\": "; str(r.chunks[i].text, o); o += "}"; }
            o += "], \"reasoning\": "; if (r.has_reasoning) str(r.reasoning, o); else o += "null";
            o += ", \"content\": "; str(r.content, o); o += ", \"calls\": [";
            for (size_t i = 0; i < r.calls.size(); ++i) { if (i) o += ", "; o += "{\"name\": "; str(r.calls[i].name, o); o += ", \"arguments\": "; str(r.calls[i].arguments, o); o += std::string(", \"object\": ") + (r.calls[i].object ? "true" : "false") + "}"; }
            o += std::string("], \"finished\": ") + (r.finished ? "true" : "false");
            if (!ok) { o += ", \"error\": "; str(chat.err, o); }
            o += "}";
        }
        out << o << "\n";
    }
    return 0;
}
