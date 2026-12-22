// The worker owns MCP I/O. Model jobs stay on the normal engine queue.
#pragma once
#include "mcp_http.h"
#include "mcp_stdio.h"
#include <future>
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

struct Server {
    string id, name;
    int port = 0;
    std::vector<string> argv;
    bool busy = false;  // protected by Config::mx
};
struct Session {
    std::unique_ptr<Http> http;
    std::unique_ptr<Stdio> child;
    explicit Session(const Server &s) {
        if (s.port) http.reset(new Http(s.port));
        else child.reset(new Stdio(s.argv));
    }
    string post(const string &body, int id) {
        return http ? http->post(body,id) : child->post(body,id);
    }
};
struct Config {
    std::vector<Server> servers;
    string token;
    std::mutex mx;
    static bool valid(const string &s, size_t maxlen) {
        return !s.empty() && s.size() <= maxlen &&
            strspn(s.c_str(),"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==s.size();
    }
    static int port_number(const string &s, int own) {
        require(!s.empty() && s.size()<=5 && strspn(s.c_str(),"0123456789")==s.size());
        int v = atoi(s.c_str());
        require(v>0 && v<=65535 && v!=own && v!=1234);
        return v;
    }
    void load(int own) {
        const char *p=getenv("ENGINE_MCP_PORT"), *t=getenv("ENGINE_MCP_TOKEN"), *n=getenv("ENGINE_MCP_TOOL");
        const wchar_t *list = _wgetenv(L"ENGINE_MCP_SERVERS");
        if (!p && !t && !n && !list) return;
        try {
            require(t && strlen(t)>=32 && strlen(t)<=256);
            token=t;
            if (!list) {
                require(p && n && valid(n,60));
                servers.push_back({"default",n,port_number(p,own),{}});
            } else {
                require(!p && !n);
                int bytes = WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,list,-1,nullptr,0,nullptr,nullptr);
                require(bytes>1 && bytes<=65536);
                string json(bytes,'\0');
                require(WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,list,-1,json.data(),bytes,nullptr,nullptr)==bytes);
                json.pop_back();
                auto root=parse_json("{\"servers\":"+json+"}");
                auto &entries=field(root,"servers",JVal::Arr).a;
                require(root.o.size()==1 && !entries.empty() && entries.size()<=8);
                std::set<string> ids;
                for (auto &entry : entries) {
                    Server s;
                    s.id=field(entry,"id",JVal::Str).s;
                    s.name=field(entry,"tool",JVal::Str).s;
                    require(valid(s.id,24) && ids.insert(s.id).second && valid(s.name,60));
                    require(entry.o.size()==3 && entry.has("port")!=entry.has("argv"));
                    if (entry.has("port")) s.port=port_number(field(entry,"port",JVal::Num).s,own);
                    else {
                        for (auto &arg : field(entry,"argv",JVal::Arr).a) {
                            require(arg.t==JVal::Str && arg.s.find('\0')==string::npos);
                            s.argv.push_back(arg.s);
                        }
                        require(!s.argv.empty() && s.argv.size()<=64);
                        auto &exe=s.argv.front();
                        require(exe.size()>7 && isalpha((unsigned char)exe[0]) && exe[1]==':' &&
                            (exe[2]=='\\' || exe[2]=='/') && !_stricmp(exe.c_str()+exe.size()-4,".exe"));
                    }
                    servers.push_back(std::move(s));
                }
            }
            fprintf(stderr,"MCP enabled for %zu local server(s)\n",servers.size());
        } catch (...) {
            servers.clear(); token.clear();
            fprintf(stderr,"MCP disabled: invalid or conflicting server configuration\n");
        }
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


// Resolve the whole allowlist before starting any process. Reserve all or none.
struct Routes {
    Config &cfg;
    struct Route {
        Server *server;
        string alias;
        std::unique_ptr<Session> session;
    };
    std::vector<Route> all;
    bool acquired = false;
    explicit Routes(Config &c) : cfg(c) {}
    void select(const JVal &req) {
        auto add = [&](const string &id, const string &tool, bool qualified) {
            for (auto &s : cfg.servers) if (s.id==id && s.name==tool) {
                string alias = qualified ? "mcp_"+id+"__"+tool : "mcp_"+tool;
                require(alias.size()<=64);
                for (auto &r : all) require(r.server!=&s && r.alias!=alias);
                all.push_back({&s,alias,nullptr});
                return;
            }
            throw Error{400,"Unknown MCP server or tool"};
        };
        if (req.has("mcp_servers")) {
            require(!req.has("mcp_server") && !req.has("mcp_tool"));
            auto &list=field(req,"mcp_servers",JVal::Arr).a;
            require(!list.empty() && list.size()<=cfg.servers.size());
            for (auto &item : list) {
                require(item.o.size()==2);
                add(field(item,"server",JVal::Str).s,field(item,"tool",JVal::Str).s,true);
            }
        } else {
            require(req.has("mcp_server") || cfg.servers.size()==1);
            add(req.has("mcp_server") ? field(req,"mcp_server",JVal::Str).s : cfg.servers.front().id,
                field(req,"mcp_tool",JVal::Str).s,false);
        }
    }
    void acquire() {
        std::lock_guard<std::mutex> g(cfg.mx);
        for (auto &r : all) if (r.server->busy) throw Error{429,"Selected MCP server is busy"};
        for (auto &r : all) r.server->busy=true;
        acquired=true;
    }
    ~Routes() {
        if (!acquired) return;
        for (auto &r : all) r.session.reset();
        std::lock_guard<std::mutex> g(cfg.mx);
        for (auto &r : all) r.server->busy=false;
    }
};

// One coordinator per request. Only the network thread touches Conn and tokenizes.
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
    static JVal rpc(Session &http, int id, const char *method, const string &params) {
        string msg = "{\"jsonrpc\":\"2.0\",\"method\":" + quote(method) + ",\"params\":" + params;
        if (id) msg += ",\"id\":" + std::to_string(id);
        auto raw = http.post(msg + "}", id);
        if (!id) return {};
        auto env = parse_json(raw);
        require(field(env,"jsonrpc",JVal::Str).s == "2.0" && field(env,"id",JVal::Num).s == std::to_string(id)
                && !env.has("error") && !env.has("method"), "MCP request failed");
        return field(env, "result", JVal::Obj);
    }
    static JVal discover(Session &http, const string &name, const string &alias) {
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
                return parse_json("{\"type\":\"function\",\"function\":{\"name\":" + quote(alias) +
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
    struct Invocation {
        Routes::Route *route;
        string id, params;
        JVal result;
    };
    // Validate the entire turn before dispatch. Independent servers can overlap,
    // but no two calls share a transport concurrently. Preserve model order.
    void execute(Routes &routes, const std::vector<JVal> &calls, const JVal &msg,
                 JVal &req, JVal &trace, int round, std::set<string> &seen) {
        std::vector<Invocation> batch;
        for (auto &call : calls) {
            auto &fn = field(call,"function",JVal::Obj);
            auto &id = field(call,"id",JVal::Str).s;
            auto &alias = field(fn,"name",JVal::Str).s;
            Routes::Route *chosen = nullptr;
            for (auto &r : routes.all) if (alias==r.alias) chosen=&r;
            require(chosen && !id.empty() && id!="null" && seen.insert(id).second &&
                    field(call,"type",JVal::Str).s=="function","Invalid MCP call or duplicate ID");
            auto args = parse_json(field(fn,"arguments",JVal::Str).s);
            auto params = "{\"name\":"+quote(chosen->server->name)+",\"arguments\":"+dump(args)+"}";
            require(params.size() < 1048448,"MCP arguments too large");
            batch.push_back({chosen,id,std::move(params),{}});
        }
        const int base = 10 + (int)trace.a.size();
        std::vector<std::future<void>> workers;
        for (auto &route : routes.all) {
            if (std::none_of(batch.begin(),batch.end(),[&](const Invocation &x){return x.route==&route;})) continue;
            workers.push_back(std::async(calls.size()==1 || routes.all.size()==1 ? std::launch::deferred : std::launch::async,
                [this,&batch,r=&route,base] {
                    for (size_t i=0; i<batch.size(); ++i) {
                        auto &call=batch[i];
                        if (call.route!=r) continue;
                        active();
                        auto result=rpc(*r->session,base+(int)i,"tools/call",call.params);
                        call.result=parse_json("{\"role\":\"tool\",\"tool_call_id\":"+quote(call.id)+
                            ",\"name\":"+quote(r->alias)+",\"content\":"+quote(text(result))+"}");
                    }
                }));
        }
        for (auto &f : workers) f.get();
        for (auto &kv : req.o) if (kv.first=="messages") {
            kv.second.a.push_back(msg);
            for (auto &call : batch) {
                kv.second.a.push_back(std::move(call.result));
                auto &server=*call.route->server;
                trace.a.push_back(parse_json("{\"id\":"+quote(call.id)+",\"round\":"+std::to_string(round)+
                    ",\"server\":"+quote(server.id)+",\"tool\":"+quote(server.name)+"}"));
            }
        }
    }
    string run(Config &cfg, const string &body, const std::function<void(string)> &submit) {
        Routes routes(cfg);
        size_t limit = 1;
        JVal req;
        try {
            req = parse_json(body);
            require(!field(req,"messages",JVal::Arr).a.empty());
            routes.select(req);
            if (req.has("mcp_max_calls")) {
                auto &value=field(req,"mcp_max_calls",JVal::Num).s;
                require(value.size()==1 && value[0]>='1' && value[0]<='8');
                limit=(size_t)(value[0]-'0');
            }
            if (req.has("stream")) require(!field(req,"stream",JVal::Bool).b);
            for (auto key : {"tools","tool_choice","continue_final_message","mcp_url","functions","argv","command","port","mcp_argv"}) require(!req.has(key));
        } catch (const Error &) { throw Error{400,"Invalid MCP server, tool, call limit (1-8) or completion parameters"}; }
        active();
        routes.acquire();
        JVal tools; tools.t=JVal::Arr;
        std::vector<std::future<JVal>> pending;
        for (auto &route : routes.all) {
            pending.push_back(std::async(routes.all.size()==1 ? std::launch::deferred : std::launch::async,
                [this,r=&route] {
                    active();
                    r->session.reset(new Session(*r->server));
                    return discover(*r->session,r->server->name,r->alias);
                }));
        }
        for (auto &f : pending) tools.a.push_back(f.get());
        JVal trace; trace.t=JVal::Arr;
        std::set<string> seen;
        req.o.emplace_back("tools", std::move(tools));
        for (int round=1; round<=(int)limit+1; ++round) {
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
                string meta = "{\"calls\":"+std::to_string(trace.a.size())+",\"trace\":"+dump(trace);
                if (trace.a.size()==1) {
                    auto &entry=trace.a.front();
                    meta += ",\"server\":"+quote(field(entry,"server",JVal::Str).s)+
                            ",\"tool\":"+quote(field(entry,"tool",JVal::Str).s);
                }
                response.o.emplace_back("mcp",parse_json(meta+"}"));
                return dump(response);
            }
            auto &calls = field(msg,"tool_calls",JVal::Arr).a;
            require(why=="tool_calls" && !calls.empty(),"Incomplete MCP turn");
            require(calls.size()<=limit-trace.a.size(),"MCP call limit exceeded");
            execute(routes,calls,msg,req,trace,round,seen);
        }
        throw Error{502,"MCP loop exhausted"};
    }
};
}
