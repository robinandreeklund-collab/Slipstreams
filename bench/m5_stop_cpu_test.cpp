#include "../engine/chat_m5.h"
#include "../engine/m5_context_limit.h"
#include "../engine/text_stop.h"
#include <cassert>
#include <memory>

using clk = std::chrono::steady_clock;
double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
struct Samp { float temp, top_p; int top_k; unsigned seed; };
struct ImageRows { bool empty() const { return true; } };
const char *MODEL = "cpu-fixture";
#include "stop_server_extract.h"

JVal json(const std::string &text, bool strict_stop = false) {
    JParse parser{text.data(), text.data() + text.size()};
    parser.strict_stop = strict_stop;
    JVal value = parser.val();
    parser.ws();
    if (!parser.ok || parser.p != parser.e) throw std::invalid_argument("invalid JSON");
    return value;
}

std::vector<std::string> input_stops(const std::string &request) {
    const auto value = json(request, true);
    std::vector<std::string> stops;
    if (!TextStop::read(value.get("stop"), stops)) throw std::invalid_argument("invalid stop");
    return stops;
}

struct Reply {
    std::string content, reason, finish, calls;
    int used = 0;
    bool operator==(const Reply &v) const {
        return content == v.content && reason == v.reason && finish == v.finish &&
               calls == v.calls && used == v.used;
    }
};

Reply decode(const std::string &wire, bool stream) {
    Reply reply;
    if (!stream) {
        const auto start = wire.find("\r\n\r\n");
        assert(start != std::string::npos && wire.find("HTTP/1.1 200 OK") == 0);
        const auto j = json(wire.substr(start + 4));
        const auto &c = j.get("choices")->a.front();
        if (const auto *v = c.get("text")) reply.content = v->s;
        if (const auto *v = c.get("message")) {
            reply.content = v->get("content")->s;
            if (const auto *r = v->get("reasoning_content")) reply.reason = r->s;
            if (const auto *calls = v->get("tool_calls")) reply.calls = calls->a.front().get("function")->get("arguments")->s;
        }
        reply.finish = c.get("finish_reason")->s;
        reply.used = static_cast<int>(j.get("usage")->get("completion_tokens")->n);
        return reply;
    }
    bool done = false;
    for (size_t pos = 0;;) {
        const auto end = wire.find("\r\n", pos);
        assert(end != std::string::npos);
        size_t used;
        const auto size = std::stoul(wire.substr(pos, end - pos), &used, 16);
        assert(used == end - pos);
        pos = end + 2;
        if (!size) {
            assert(done && pos + 2 == wire.size() && wire.compare(pos, 2, "\r\n") == 0);
            break;
        }
        assert(!done && size >= 8 && wire.compare(pos, 6, "data: ") == 0);
        assert(wire.compare(pos + size - 2, 4, "\n\n\r\n") == 0);
        const auto payload = wire.substr(pos + 6, size - 8);
        pos += size + 2;
        if (payload == "[DONE]") {
            assert(!reply.finish.empty() && reply.used > 0);
            done = true;
            continue;
        }
        std::string pending = payload, clean;
        ChatM5::utf8(pending, clean, true);
        assert(clean == payload);
        const auto j = json(payload);
        const auto &choices = j.get("choices")->a;
        if (const auto *v = j.get("usage")) {
            assert(choices.empty() && !reply.finish.empty() && !reply.used);
            reply.used = static_cast<int>(v->get("completion_tokens")->n);
            continue;
        }
        assert(choices.size() == 1 && reply.finish.empty());
        const auto &c = choices.front();
        if (const auto *v = c.get("text")) reply.content += v->s;
        if (const auto *v = c.get("delta")) {
            if (const auto *s = v->get("content")) reply.content += s->s;
            if (const auto *s = v->get("reasoning_content")) reply.reason += s->s;
            if (const auto *calls = v->get("tool_calls")) reply.calls += calls->a.front().get("function")->get("arguments")->s;
        }
        if (c.get("finish_reason")->t == JVal::Str) reply.finish = c.get("finish_reason")->s;
    }
    return reply;
}

int add(Tok &tok, const std::string &bytes, bool special = false) {
    if (tok.offs.empty()) tok.offs.push_back(0);
    const int id = static_cast<int>(tok.flags.size());
    tok.blob.insert(tok.blob.end(), bytes.begin(), bytes.end());
    tok.offs.push_back(static_cast<uint32_t>(tok.blob.size()));
    tok.flags.push_back(special ? 2 : 0);
    if (special) tok.added.push_back(id);
    return id;
}

Reply run(CpuServer &sv, const std::vector<std::string> &stops, const std::vector<int> &ids,
          bool stream, bool chat, int limit = 128, bool ignore = true) {
    auto job = std::make_shared<Job>();
    job->conn = 0;
    job->id = "cpu-stop";
    job->chat = chat;
    job->stream = stream;
    job->usage = true;
    job->stop = stops;
    job->max_tokens = limit;
    job->ignore_eos = ignore;
    sv.wire.clear();
    CpuServer::Turn turn(sv.tok, job);
    // All ids are available to the verifier, but it hands them to the client
    // only until the actual M5 callback returns false.
    for (int id : ids) if (!sv.emit_token(turn, id)) break;
    sv.end_turn(turn);
    const auto reply = decode(sv.wire, stream);
    assert(reply.used == turn.r.produced && turn.r.ids.size() == static_cast<size_t>(reply.used));
    assert(std::equal(turn.r.ids.begin(), turn.r.ids.end(), ids.begin()));
    return reply;
}

void byte_partitions(const std::string &input, const std::vector<std::string> &stops,
                     const std::string &want, const char *why, int &checks) {
    assert(!input.empty() && input.size() <= 16);
    const size_t count = size_t{1} << (input.size() - 1);
    for (size_t mask = 0; mask < count; ++mask) {
        CpuServer sv;
        std::vector<int> ids;
        size_t start = 0;
        for (size_t i = 1; i < input.size(); ++i) {
            if (!(mask & (size_t{1} << (i - 1)))) continue;
            ids.push_back(add(sv.tok, input.substr(start, i - start)));
            start = i;
        }
        ids.push_back(add(sv.tok, input.substr(start)));
        for (bool chat : {false, true}) {
            const auto sse = run(sv, stops, ids, true, chat);
            const auto single = run(sv, stops, ids, false, chat);
            assert(sse == single && sse.content == want && sse.finish == why);
            ++checks;
        }
    }
}

void input_validation() {
    assert(input_stops(R"({"stop":null})").empty());
    assert(input_stops(R"({"stop":[]})").empty());
    assert(input_stops("{\"stop\":\"\\ud83d\\ude42\"}") == std::vector<std::string>{u8"🙂"});
    assert(input_stops("{\"stop\":\"\\u0000\"}") == std::vector<std::string>{std::string(1, '\0')});
    for (const std::string bad : {
            R"({"stop":""})", R"({"stop":["a",0]})", R"({"stop":[1]})",
            R"({"stop":["a","b","c","d","e"]})", "{\"stop\":\"\\ud800\\u0041\"}",
            "{\"stop\":\"\\ud800\"}", "{\"stop\":\"\\udc00\"}", "{\"stop\":\"\\uxxxx\"}",
            R"({"stop":"\y"})", "{\"stop\":\"\xc0\xaf\"}", "{\"stop\":\"\n\"}"}) {
        bool rejected = false;
        try { input_stops(bad); } catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    }
    assert(json("{\"other\":\"\\ud800\\u0041\"}", true).get("other"));
    assert(json("{\"stop\":\"\\ud800\\u0041\"}").get("stop")); // Qwen/legacy parser configuration
}

void terminals_and_channels() {
    CpuServer sv;
    const int think = add(sv.tok, "[THINK]", true);
    const int unthink = add(sv.tok, "[/THINK]", true);
    const int eos = add(sv.tok, "</s>", true);
    const int call = add(sv.tok, "[TOOL_CALLS]", true);
    const int args = add(sv.tok, "[ARGS]", true);
    sv.tok.eos.push_back(eos);
    const int a = add(sv.tok, "AB");
    const int c = add(sv.tok, "C!");
    const int hidden = add(sv.tok, "STOP");
    const int stop1 = add(sv.tok, "ST");
    const int stop2 = add(sv.tok, "OPtail");
    const int invalid = add(sv.tok, "\xe2\x82");
    const int f = add(sv.tok, "fn");
    const int arg_text = add(sv.tok, R"({"name":"STOP"})");
    for (bool stream : {false, true}) {
        const auto muted = run(sv, {"ABC", "STOP"}, {a, think, hidden, unthink, c, stop1, stop2, hidden}, stream, true);
        assert(muted.content == "ABC!" && muted.reason == "STOP" && muted.finish == "stop" && muted.used == 7);
        const auto boundary = run(sv, {"ABC"}, {a, think, unthink, c}, stream, true);
        assert(boundary.content == "ABC!" && boundary.reason.empty() && boundary.finish == "length");
        const auto tool = run(sv, {"STOP"}, {call, f, args, arg_text, eos}, stream, true, 5, false);
        assert(tool.content.empty() && json(tool.calls).get("name")->s == "STOP" && tool.finish == "tool_calls" && tool.used == 5);
        const auto tie = run(sv, {"STOP"}, {a, stop1, stop2, c}, stream, false, 3);
        assert(tie.content == "AB" && tie.finish == "stop" && tie.used == 3);
        const auto nonmatch = run(sv, {"STOP"}, {a, stop1, eos, stop2}, stream, false, 3, false);
        assert(nonmatch.content == "ABST" && nonmatch.finish == "stop" && nonmatch.used == 3);
        const auto flushed = run(sv, {u8"�"}, {a, invalid}, stream, false);
        assert(flushed.content == "AB" && flushed.finish == "stop" && flushed.used == 2);
        const auto previous = run(sv, {}, {a, stop1, stop2, c}, stream, false);
        assert(previous.content == "ABSTOPtailC!" && previous.finish == "length" && previous.used == 4);
    }
}

int main() {
    input_validation();
    terminals_and_channels();
    int checks = 0;
    byte_partitions(u8"café🙂STOPx", {"STOP", "OP"}, u8"café🙂", "stop", checks);
    byte_partitions(u8"é🙂ENDz", {u8"🙂END", "END"}, u8"é", "stop", checks);
    byte_partitions(u8"a停止b", {u8"停止", u8"止"}, "a", "stop", checks);
    byte_partitions("Xabcdtail", {"abcd", "bc"}, "Xa", "stop", checks);
    byte_partitions("Xabcdtail", {"bc", "abcd"}, "Xa", "stop", checks);
    byte_partitions("xABABACy", {"ABABAC", "BAC"}, "x", "stop", checks);
    byte_partitions("zabababaX", {"abababX", "babaX"}, "zaba", "stop", checks);
    byte_partitions(u8"x\u0065\u0301TAIL", {u8"é"}, u8"x\u0065\u0301TAIL", "length", checks);
    byte_partitions(u8"«x\n\"\\ST", {"STOP"}, u8"«x\n\"\\ST", "length", checks);
    byte_partitions(std::string("a\0b", 3), {std::string(1,'\0')}, "a", "stop", checks);
    printf("Actual M5 stop PASS: %d fragment partitions, SSE/JSON, channels and EOS\n", checks);
}
