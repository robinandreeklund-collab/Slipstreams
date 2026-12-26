// Standalone parity probe. One inline image per line, binary rows on stdout.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <iostream>
#include <string>
#include <vector>

bool native_image(const char *, bool, const std::string &, uint32_t *, std::vector<float> &) noexcept;

int main(int argc, char **argv) {
    if (argc != 3 || (std::string(argv[1]) != "q4" && std::string(argv[1]) != "m5")) return 2;
    _setmode(_fileno(stdout), _O_BINARY);
    std::string uri;
    while (std::getline(std::cin, uri)) {
        uint32_t header[2];
        std::vector<float> rows;
        auto start = std::chrono::steady_clock::now();
        if (!native_image(argv[2], std::string(argv[1]) == "q4", uri, header, rows)) return 1;
        double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        fprintf(stderr, "%u x %u, %.2f ms\n", header[0], header[1], ms);
        if (fwrite(header, sizeof(header), 1, stdout) != 1 ||
            fwrite(rows.data(), sizeof(float), rows.size(), stdout) != rows.size()) return 1;
    }
    return 0;
}
