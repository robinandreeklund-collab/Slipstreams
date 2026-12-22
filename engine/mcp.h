// The worker owns MCP I/O. Model jobs stay on the normal engine queue.
#pragma once
#include "mcp_http.h"
#include <thread>
#include <set>
#include <stdexcept>

namespace slip_mcp {
using std::string;
struct Error { int code; const char *reason; };
inline void require(bool ok, const char *msg = "Invalid MCP response") {
    if (!ok) throw Error{502, msg};
}
inline const JVal &field(const JVal &v, const char *key, JVal::T type) {
    auto x = v.get(key);
    require(x && x->t == type);
    return *x;
}
inline void validate(const JVal &v) {
    require(v.t != JVal::Num || std::isfinite(v.n));
    std::set<string> keys;
    for (auto &kv : v.o) {
        require(kv.first.find('\0') == string::npos && keys.insert(kv.first).second);
        validate(kv.second);
    }
    for (auto &x : v.a) validate(x);
}
inline JVal parse_json(const string &s) {
    JParse parser{s.data(), s.data() + s.size()};
    auto v = parser.val();
    require(parser.ok && v.t == JVal::Obj && JStrict::whole(s));
    validate(v);
    return v;
}
inline string dump(const JVal &v) { string out; py_dumps(v, out); return out; }
inline string quote(const string &s) { string out; py_str(s, out); return out; }

struct Config {
    int port = 0;
    string name, token;
    void load(int own) {
        const char *p = getenv("ENGINE_MCP_PORT"), *t = getenv("ENGINE_MCP_TOKEN"), *n = getenv("ENGINE_MCP_TOOL");
        if (!p && !t && !n) return;
        char *end = nullptr;
        long value = p ? strtol(p, &end, 10) : 0;
        if (value < 1 || value > 65535 || value == own || value == 1234 || *end ||
            !t || strlen(t) < 32 || strlen(t) > 256 || !n || !*n || strlen(n) > 60 ||
            strspn(n, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != strlen(n)) {
            fprintf(stderr, "MCP disabled: invalid port, tool name or token (32-256 bytes required)\n");
            return;
        }
        port = (int)value; token = t; name = n;
        fprintf(stderr, "MCP enabled for %s on 127.0.0.1:%d/mcp\n", n, port);
    }
    bool authorized(const string &headers) const {
        bool seen = false;
        for (size_t i = headers.find("\r\n") + 2; i < headers.size();) {
            size_t end = headers.find("\r\n", i);
            if (end == string::npos || headers[i] == ' ' || headers[i] == '\t') return false;
            if (!_strnicmp(headers.data()+i, "origin:", 7)) return false;
            if (!_strnicmp(headers.data()+i, "authorization:", 14)) {
                if (seen || headers.substr(i+14, end-i-14) != " Bearer " + token) return false;
                seen = true;
            }
            i = end+2;
        }
        return seen;
    }
};

// One worker, two model jobs at most. Only the network thread touches Conn and tokenizes.
struct Loop {
    std::mutex mx;
    std::condition_variable cv;
    bool cancelled = false;
    string answer;
    void stop() { std::lock_guard<std::mutex> g(mx); cancelled = true; cv.notify_one(); }
    void deliver(string bytes) { std::lock_guard<std::mutex> g(mx); answer = std::move(bytes); cv.notify_one(); }
    void active() {
        std::lock_guard<std::mutex> g(mx);
        require(!cancelled, "MCP request cancelled");
    }
    string wait() {
        std::unique_lock<std::mutex> g(mx);
        cv.wait(g, [&]{ return cancelled || !answer.empty(); });
        require(!cancelled, "MCP request cancelled");
        string result; result.swap(answer);
        return result;
    }
    static JVal rpc(Http &http, int id, const char *method, const string &params) {
        string msg = "{\"jsonrpc\":\"2.0\",\"method\":" + quote(method) + ",\"params\":" + params;
        if (id) msg += ",\"id\":" + std::to_string(id);
        auto raw = http.post(msg + "}", id);
        if (!id) return {};
        auto env = parse_json(raw);
        require(field(env,"jsonrpc",JVal::Str).s == "2.0" && field(env,"id",JVal::Num).s == std::to_string(id)
                && !env.has("error") && !env.has("method"), "MCP request failed");
        return field(env, "result", JVal::Obj);
    }
    static JVal discover(Http &http, const string &name) {
        auto hello = rpc(http, 1, "initialize",
            R"({"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"Slipstream","version":"1"}})");
        require(field(hello,"protocolVersion",JVal::Str).s == "2025-06-18", "Unsupported MCP version");
        field(field(hello,"capabilities",JVal::Obj),"tools",JVal::Obj);
        rpc(http, 0, "notifications/initialized", "{}");
        string params = "{}";
        for (int page=0; page<8; ++page) {
            auto list = rpc(http, 2+page, "tools/list", params);
            for (auto &tool : field(list,"tools",JVal::Arr).a) {
                if (field(tool,"name",JVal::Str).s != name) continue;
                auto &schema = field(tool,"inputSchema",JVal::Obj);
                require(field(schema,"type",JVal::Str).s == "object");
                auto desc = tool.get("description");
                return parse_json("{\"type\":\"function\",\"function\":{\"name\":" + quote("mcp_"+name) +
                    ",\"description\":" + quote(desc && desc->t==JVal::Str ? desc->s : "") +
                    ",\"parameters\":" + dump(schema) + "}}");
            }
            if (!list.has("nextCursor")) break;
            params = "{\"cursor\":" + quote(field(list,"nextCursor",JVal::Str).s) + "}";
        }
        throw Error{502,"Configured MCP tool unavailable"};
    }
    static string text(const JVal &result) {
        if (auto err = result.get("isError")) require(err->t==JVal::Bool && !err->b,"MCP tool reported failure");
        string out;
        if (auto parts = result.get("content")) for (auto &p : parts->a) {
            if (field(p,"type",JVal::Str).s != "text") continue;
            if (!out.empty()) out += "\n";
            out += field(p,"text",JVal::Str).s;
        }
        if (out.empty() && result.has("structuredContent")) out = dump(field(result,"structuredContent",JVal::Obj));
        require(!out.empty() && out.size() <= 65536,"Missing or oversized MCP result");
        return out;
    }
    string run(const Config &cfg, const string &body, const std::function<void(string)> &submit) {
        JVal req;
        try {
            req = parse_json(body);
            require(field(req,"mcp_tool",JVal::Str).s == cfg.name && !field(req,"messages",JVal::Arr).a.empty());
            if (req.has("stream")) require(!field(req,"stream",JVal::Bool).b);
            for (auto key : {"tools","tool_choice","continue_final_message","mcp_url","functions"}) require(!req.has(key));
        } catch (const Error &) { throw Error{400,"Expected messages and configured mcp_tool without streaming or client tools"}; }
        active();
        Http http(cfg.port);
        JVal tools; tools.t=JVal::Arr;
        tools.a.push_back(discover(http,cfg.name));
        req.o.emplace_back("tools", std::move(tools));
        for (int round=0; round<2; ++round) {
            active();
            string prompt = dump(req);
            require(prompt.size() <= (8u<<20),"MCP prompt too large");
            submit(std::move(prompt));
            auto wire = wait();
            auto split = wire.find("\r\n\r\n");
            require(split != string::npos && wire.compare(0,12,"HTTP/1.1 200")==0,"Model request failed");
            auto response = parse_json(wire.substr(split+4));
            auto &choices = field(response,"choices",JVal::Arr).a;
            require(choices.size()==1);
            auto &msg = field(choices[0],"message",JVal::Obj);
            auto why = field(choices[0],"finish_reason",JVal::Str).s;
            if (!msg.has("tool_calls")) {
                require(why != "tool_calls");
                response.o.emplace_back("mcp",parse_json("{\"calls\":"+std::to_string(round)+",\"tool\":"+quote(cfg.name)+"}"));
                return dump(response);
            }
            auto &calls = field(msg,"tool_calls",JVal::Arr).a;
            require(!round && why=="tool_calls" && calls.size()==1,"Repeated, partial or multiple MCP calls refused");
            auto &fn = field(calls[0],"function",JVal::Obj);
            auto id = field(calls[0],"id",JVal::Str).s;
            require(!id.empty() && field(calls[0],"type",JVal::Str).s=="function" &&
                    field(fn,"name",JVal::Str).s=="mcp_"+cfg.name,"Unexpected MCP tool");
            auto args = parse_json(field(fn,"arguments",JVal::Str).s);
            active();
            auto result = rpc(http,10,"tools/call","{\"name\":"+quote(cfg.name)+",\"arguments\":"+dump(args)+"}");
            for (auto &kv : req.o) if (kv.first=="messages") {
                kv.second.a.push_back(msg);
                kv.second.a.push_back(parse_json("{\"role\":\"tool\",\"tool_call_id\":"+quote(id)+
                    ",\"name\":"+quote("mcp_"+cfg.name)+",\"content\":"+quote(text(result))+"}"));
            }
        }
        throw Error{502,"MCP loop exhausted"};
    }
};
}
