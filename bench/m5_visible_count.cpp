// Count visible assistant text after the HTTP run, without saving it to disk.
// Build with a C++17 compiler. One UTF-8 reply on stdin, one integer on stdout.
#include "../engine/tok.h"
#include <iostream>
#include <iterator>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: m5_visible_count tok.bin < reply.txt\n";
        return 2;
    }
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) < 0) return 2;
#endif
    Tok tok;
    if (!tok.load(argv[1])) return 2;
    std::string text(std::istreambuf_iterator<char>(std::cin), {});
    if (std::cin.bad() || text.empty()) return 2;
    const auto ids = tok.encode(text, false);
    if (ids.empty() || tok.decode(ids, false) != text) {
        std::cerr << "visible text did not round-trip\n";
        return 1;
    }
    std::cout << ids.size() << '\n';
}
