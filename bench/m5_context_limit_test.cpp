// CPU regression for context-width-independent M5 emission and physical verifier bounds.
#include "../engine/m5_context_limit.h"
#include "../engine/chat_m5.h"
#include <cassert>
#include <climits>
#include <iostream>
#include <vector>

namespace {
using m5::context_completion_limit;
using m5::context_rows_fit;

// Model the exact spec_write order from the 697cc31 review: the anchor
// is emitted first, then the whole kept input prefix advances n_seen before
// any subsequent token is emitted. Only actual emitted IDs consume the cap.
int simulate(int context, int prompt, int requested, int preferred, int kept_max) {
    const int limit = context_completion_limit(context, prompt, requested);
    const int engine_context = context + 6;
    int produced = 0, seen = prompt;
    auto emit = [&] {
        assert(produced < limit);
        ++produced;
        return produced < limit;
    };
    if (!emit()) return produced;
    for (;;) {
        const int L = seen;
        assert(L == prompt + produced - 1);
        // If another token is needed, L cannot exceed C-1: the token at
        // logical position C is the final prediction and was not fed.
        assert(L < context);
        assert(context_rows_fit(engine_context, L, 6)); // old W4 +2 reserve
        int width = preferred;
        if (width > 4 && !context_rows_fit(engine_context, L, width + 3))
            width = width == 16 && context_rows_fit(engine_context, L, 11) ? 8 : 4;
        assert(context_rows_fit(engine_context, L, width));
        const int kept = std::min(width, kept_max);
        // mark/verify records at most width input rows, keep(k) cannot
        // advance past that physical bound. KV-only MTP uses L..L+k-2.
        assert(context_rows_fit(engine_context, L, kept));
        assert(L - 1 >= 0 && L + kept - 2 < engine_context);
        seen = L + kept;
        for (int j = 0; j < kept; ++j) if (!emit()) return produced;
    }
}

void test_context() {
    assert(context_completion_limit(64, 40, 100) == 25);
    assert(context_completion_limit(64, 40, 7) == 7);
    assert(context_completion_limit(64, 63, 12) == 2);
    assert(context_completion_limit(64, 64, 12) == 1); // non-HTTP script
    assert(context_completion_limit(64, 65, 12) == 0);
    assert(context_completion_limit(64, 40, 0) == 0);
    assert(context_completion_limit(-1, 0, 5) == 0);
    assert(context_completion_limit(INT_MAX, 0, INT_MAX) == INT_MAX);
    assert(context_rows_fit(INT_MAX, INT_MAX - 8, 8));
    assert(!context_rows_fit(INT_MAX, INT_MAX - 7, 8));
    assert(!context_rows_fit(64, -1, 4) && !context_rows_fit(64, 64, 1));
    // Reproduce review counterexample C64, prompt40, L56 under full
    // acceptance, then require same full completion length for W1/W4/W8.
    for (int width : {1, 2, 3, 4, 8, 16}) assert(simulate(64, 40, 25, width, width) == 25);
    // Physical guards exactly preserve old reserved-room comparisons.
    for (int physical = 16; physical <= 128; ++physical) for (int L = 0; L <= physical; ++L) {
        assert(context_rows_fit(physical, L, 6) == (L + 5 < physical));
        assert(context_rows_fit(physical, L, 11) == (L + 10 < physical));
        assert(context_rows_fit(physical, L, 19) == (L + 18 < physical));
    }
    long long cases = 0;
    for (int C = 16; C <= 96; ++C) for (int P = std::max(1, C - 20); P <= C; ++P)
        for (int max_tokens = 1; max_tokens <= 24; ++max_tokens)
            for (int width : {1, 2, 3, 4, 8, 16}) for (int kept = 1; kept <= width; ++kept) {
                assert(simulate(C, P, max_tokens, width, kept) == std::min(max_tokens, C - P + 1));
                ++cases;
            }
    std::cout << cases << " context/rejection simulations passed\n";
}

struct Emission {
    std::vector<int> ids;
    std::string reason = "length";
    ChatM5::Reply reply;
};

// Match Server5::emit_token's counting and terminal order using real M5
// special IDs and the same ChatM5 parser. No GPU or network needed.
Emission emit_chat(ChatM5 &chat, const std::vector<int> &prefix, const std::vector<int> &candidate,
                   int prompt, int context, int requested, bool ignore_eos) {
    int limit = context_completion_limit(context, prompt, requested);
    ChatM5::Stream stream(chat);
    std::vector<ChatM5::Stream::Piece> pieces;
    for (int id : prefix) stream.push(id, pieces);
    Emission result;
    for (int id : candidate) {
        if ((int)result.ids.size() >= limit) break;
        result.ids.push_back(id); // all IDs count, even if they produce no text
        if (chat.tok.is_eos(id) && !ignore_eos) { result.reason = "stop"; break; }
        stream.push(id, pieces);
        if ((int)result.ids.size() >= limit) break;
    }
    stream.end(pieces);
    chat.parse(prefix, result.ids, result.reply);
    if (!result.reply.calls.empty() && result.reason == "stop") result.reason = "tool_calls";
    return result;
}

void test_special_tokens(const char *path) {
    Tok tok;
    assert(tok.load(path));
    ChatM5 chat(tok);
    assert(chat.has_tokens() && tok.is_eos(chat.EOS));
    auto add = [&](std::vector<int> &out, const std::string &text) {
        auto ids = tok.encode(text, false);
        out.insert(out.end(), ids.begin(), ids.end());
    };
    // Prompt already includes the continue-final-message prefix. Neither
    // those IDs nor streamed pieces may be counted as new completion IDs.
    const std::vector<int> prefix = {chat.THINK};
    std::vector<int> generated;
    add(generated, "scratch");
    generated.push_back(chat.THINK_E);
    add(generated, "visible");
    generated.push_back(chat.CALLS);
    add(generated, "lookup");
    generated.push_back(chat.ARGS);
    add(generated, "{\"x\":1}");
    generated.push_back(chat.EOS);
    const int n = (int)generated.size();
    add(generated, "trailing text");
    const int prompt = 100, ctx = prompt + n - 1;
    // EOS exactly at the physical-cap prediction: stop wins over length;
    // complete tool call retains the existing HTTP tool_calls finish.
    auto full = emit_chat(chat, prefix, generated, prompt, ctx, n+10, false);
    assert((int)full.ids.size() == n && full.reason == "tool_calls");
    assert(full.reply.calls.size() == 1 && full.reply.calls[0].name == "lookup");
    assert(full.reply.reasoning == "scratch" && full.reply.content == "visible");
    // One token less caps immediately before EOS: no false tool_calls finish.
    auto cut = emit_chat(chat, prefix, generated, prompt, ctx, n-1, false);
    assert((int)cut.ids.size() == n-1 && cut.reason == "length");
    // Ignore EOS consumes that token as one generated ID, then continues until
    // cap even if the chat stream itself has finished parsing the reply.
    auto ignored = emit_chat(chat, prefix, generated, prompt, ctx+2, n+10, true);
    assert((int)ignored.ids.size() == n+2 && ignored.reason == "length");
    assert(ignored.ids[n-1] == chat.EOS);
    // Raw/normal EOS: stop has precedence at the same cap, no tool calls.
    std::vector<int> plain; add(plain, "hello"); plain.push_back(chat.EOS);
    auto ended = emit_chat(chat, {}, plain, 20, 20 + (int)plain.size()-1, 99, false);
    assert(ended.reason == "stop" && ended.ids == plain);
    std::cout << "special/continuation/tool/EOS/ignore_eos cap tests passed\n";
}
}

int main(int argc, char **argv) {
    test_context();
    if (argc != 2) { std::cerr << "usage: m5_context_limit_test <mistral tok.bin>\n"; return 2; }
    test_special_tokens(argv[1]);
}
