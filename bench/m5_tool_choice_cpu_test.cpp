#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#include "../engine/chat_m5.h"
#include "../engine/m5_context_limit.h"
#include <cassert>
struct Samp { float temp, top_p; int top_k; unsigned seed; };
#include "../engine/net.h"

using clk = std::chrono::steady_clock;
double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
#include "m5_tool_choice_cpu.h"

const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"lookup"}},{"type":"function","function":{"name":"record"}}])";
const std::string user = R"({"messages":[{"role":"user","content":"Välj ett verktyg."}],"temperature":0,"seed":421,"max_tokens":128,"stream_options":{"include_usage":true})";

Net::Conn submit(Net &net, const std::string &open, const std::string &fields, bool managed = false) {
    Net::Conn conn;
    conn.gen = 23;
    if (managed) conn.mcp = std::make_shared<slip_mcp::Loop>(); // transport-origin stub: no network or external tool
    net.post_job(conn, 0, open + fields + "}", true);
    return conn;
}

void rejected(Net &net, const std::string &open, const std::string &fields, const char *why) {
    const auto n = net.sh.jobs.size();
    const auto conn = submit(net, open, fields);
    assert(!conn.job && !conn.busy && net.sh.jobs.size() == n);
    assert(conn.out.find("HTTP/1.1 400 Bad Request") == 0 &&
           conn.out.find("invalid_request_error") != std::string::npos && conn.out.find(why) != std::string::npos);
}

std::vector<int> words(Tok &tok, const std::string &text) { return tok.encode(text, false); }

void add(std::vector<int> &ids, Tok &tok, const std::string &text) {
    const auto more = words(tok, text);
    ids.insert(ids.end(), more.begin(), more.end());
}

std::string run(CpuServer &sv, const std::shared_ptr<Job> &job, const std::vector<int> &tokens,
         int used, int tools_allowed, const char *finish) {
    CpuServer::Turn turn(sv.tok, job);
    sv.wire.clear();
    sv.ncalls = 0;
    for (int id : tokens) if (!sv.emit_token(turn, id)) break;
    sv.end_turn(turn);
    assert(turn.r.produced == used && static_cast<int>(turn.r.ids.size()) == used);
    assert(std::equal(turn.r.ids.begin(), turn.r.ids.end(), tokens.begin()));
    assert(sv.wire.find(std::string("\"finish_reason\":\"") + finish + "\"") != std::string::npos);
    assert(sv.wire.find("\"completion_tokens\":" + std::to_string(used)) != std::string::npos);
    assert(sv.ncalls == tools_allowed);

    if (tools_allowed) {
        assert(sv.wire.find("\"tool_calls\"") != std::string::npos &&
               sv.wire.find("\"id\":\"call_1\"") != std::string::npos &&
               sv.wire.find("\"id\":\"call_2\"") != std::string::npos);
    } else {
        assert(sv.wire.find("\"tool_calls\"") == std::string::npos &&
               sv.wire.find("\"name\":\"lookup\"") == std::string::npos &&
               sv.wire.find("Göteborg") == std::string::npos);
    }
    assert((sv.wire.find("data: [DONE]") != std::string::npos) == job->stream);
    return turn.r.acc[1];
}

int main(int argc, char **argv) {
    assert(argc == 2);
    Tok tok;
    assert(tok.load(argv[1]));
    Shared shared;
    Net net(shared, tok, 512);
    net.vocab = tok.n_ids();
    net.text_stop = true;
    CpuServer sv(tok);
    install(net, sv);
    ChatM5 chat(tok);

    const auto omitted = submit(net, user, tools);
    const auto auto_ = submit(net, user, tools + R"(,"tool_choice":"auto","parallel_tool_calls":true)");
    const auto nulls = submit(net, user, tools + R"(,"tool_choice":null,"parallel_tool_calls":null)");
    const auto none = submit(net, user, tools + R"(,"tool_choice":"none")");
    const auto none_without_declaration = submit(net, user, R"(,"tool_choice":"none")");
    const auto with_no_tools = submit(net, user, "");
    for (const auto *conn : {&omitted, &auto_, &nulls, &none, &none_without_declaration, &with_no_tools})
        assert(conn->job && conn->busy);

    assert(!omitted.job->m5_suppress_tools && !auto_.job->m5_suppress_tools && !nulls.job->m5_suppress_tools);
    assert(omitted.job->prompt == auto_.job->prompt && omitted.job->prompt == nulls.job->prompt &&
           omitted.job->tools.a.size() == 2 && auto_.job->tools.a.size() == 2);
    assert(none.job->m5_suppress_tools && none_without_declaration.job->m5_suppress_tools && none.job->tools.t == JVal::Null);
    assert(none.job->prompt == with_no_tools.job->prompt && none.job->prompt == none_without_declaration.job->prompt &&
           std::find(none.job->prompt.begin(), none.job->prompt.end(), chat.TOOLS) == none.job->prompt.end());

    for (const auto *fields : {
             R"(,"tool_choice":"required")",
             R"(,"tool_choice":{"type":"function","function":{"name":"lookup"}})",
             R"(,"tool_choice":{"type":"function","function":{"name":"undeclared"}})"})
        rejected(net, user, tools + fields, "required or named tool_choice");
    rejected(net, user, tools + R"(,"tool_choice":"other")", "tool_choice must be auto or none");
    rejected(net, user, tools + R"(,"tool_choice":1)", "tool_choice must be auto or none");
    rejected(net, user, tools + R"(,"parallel_tool_calls":false,"stream":true)", "parallel_tool_calls=false");
    rejected(net, user, tools + R"(,"tool_choice":"none","parallel_tool_calls":false)", "parallel_tool_calls=false");
    rejected(net, user, tools + R"(,"parallel_tool_calls":"false")", "parallel_tool_calls must be a boolean");
    rejected(net, user, R"(,"tool_choice":"none","tools":[{"type":"other","function":{"name":"lookup"}}])",
             "a tool's type must be function");

    const auto managed = submit(net, user, tools + R"(,"parallel_tool_calls":false)", true);
    assert(managed.job && managed.job->managed_mcp && !managed.job->m5_suppress_tools);
    assert(managed.job->prompt == omitted.job->prompt && managed.job->tools.a.size() == 2);
    rejected(net, user, tools + R"(,"parallel_tool_calls":false,"managed_mcp":true)", "parallel_tool_calls=false");

    const std::string continuation = R"({"messages":[{"role":"user","content":"Hitta staden."},{"role":"assistant","tool_calls":[{"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{}"}}]}],"continue_final_message":true)";
    rejected(net, continuation, R"(,"tool_choice":"none")", "cannot continue an assistant tool call");
    const std::string history = R"({"messages":[{"role":"user","content":"Hitta staden."},{"role":"assistant","tool_calls":[{"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_a","content":"Göteborg"},{"role":"user","content":"Svara nu."}])";
    const auto retained = submit(net, history, tools + R"(,"tool_choice":"none")");
    assert(retained.job && retained.job->m5_suppress_tools && retained.job->prefix.empty() &&
           std::find(retained.job->prompt.begin(), retained.job->prompt.end(), chat.CALLS) != retained.job->prompt.end());

    std::vector<int> generated;
    add(generated, tok, "Svar: ");
    const int boundary = static_cast<int>(generated.size()) + 1;
    for (const auto name : {"lookup", "record"}) {
        generated.push_back(chat.CALLS);
        add(generated, tok, name);
        generated.push_back(chat.ARGS);
        add(generated, tok, R"({"city":"Göteborg"})");
    }
    generated.push_back(chat.EOS);
    for (bool stream : {false, true}) {
        auto playback = submit(net, user, tools + (stream ? R"(,"stream":true)" : R"(,"stream":false)"));
        run(sv, playback.job, generated, static_cast<int>(generated.size()), 2, "tool_calls");
        auto blocked = submit(net, user, tools + R"(,"tool_choice":"none","ignore_eos":true)" +
                              (stream ? R"(,"stream":true)" : R"(,"stream":false)"));
        assert(run(sv, blocked.job, generated, boundary, 0, "stop") == "Svar: ");

        auto textstop = submit(net, user, tools + R"(,"tool_choice":"none","stop":"STOP")" +
                               (stream ? R"(,"stream":true)" : R"(,"stream":false)"));
        auto cross = words(tok, "Svar STOP efter");
        cross.insert(cross.end(), generated.begin(), generated.end());
        int trigger = 0;
        std::string bytes;
        for (int id : cross) {
            tok.bytes(id, bytes);
            ++trigger;
            if (bytes.find("STOP") != std::string::npos) break;
        }
        assert(run(sv, textstop.job, cross, trigger, 0, "stop") == "Svar ");
        assert(sv.wire.find("STOP") == std::string::npos);
    }

    puts("Mistral tool choice PASS: actual admission, SSE and JSON; managed origin unchanged");
}
