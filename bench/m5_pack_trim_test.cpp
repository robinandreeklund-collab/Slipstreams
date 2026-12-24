#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>
#include "../engine/m5_pack_read.h"

struct Record { std::string name; int block, kind; uint64_t off, bytes; };
using Range = std::pair<uint64_t,uint64_t>;

static std::vector<Range> ranges(const std::vector<Record> &records, bool drafter) {
    std::vector<Range> result;
    m5_pack_trim_uploaded(records, drafter, [&](uint64_t off, uint64_t size) {
        result.emplace_back(off, size);
    });
    return result;
}

static std::vector<bool> resident(const uint8_t *map, size_t pages) {
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info(pages);
    for (size_t i = 0; i < pages; ++i) info[i].VirtualAddress = (void *)(map + i * 4096);
    assert(QueryWorkingSetEx(GetCurrentProcess(), info.data(), DWORD(info.size() * sizeof(info[0]))));
    std::vector<bool> valid;
    for (const auto &query : info) valid.push_back(query.VirtualAttributes.Valid != 0);
    return valid;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::vector<Record> bounds = {
        {"first", 0, 3, 4096, 4095},
        {"scale", 0, 4, 8192, 1},
        {"router_biases", 0, 2, 12288, 16},
        {"tok_embeddings.weight", 0, 1, 16384, 4096},
        {"drafter", -2, 1, 20480, 4096},
        {"last", 0, 1, 24576, 17},
        {"empty", 0, 3, 28672, 0}
    };
    assert((ranges(bounds, false) == std::vector<Range>{{4096,4097},{24576,17}}));
    assert((ranges(bounds, true) == std::vector<Range>{{4096,4097},{20480,4113}}));
    assert(ranges({bounds[2], bounds[3], bounds[6]}, true).empty());

    constexpr DWORD bytes = 16 * 1024 * 1024;
    constexpr size_t half_pages = bytes / 8192;
    std::vector<uint8_t> disk(bytes);
    for (size_t i = 0; i < disk.size(); ++i) disk[i] = uint8_t((i / 4096) ^ i);
    const HANDLE file = CreateFileA(argv[1], GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                   FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    assert(file != INVALID_HANDLE_VALUE);
    DWORD written = 0;
    assert(WriteFile(file, disk.data(), bytes, &written, nullptr) && written == bytes);
    const HANDLE view = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    assert(view);
    const auto *map = static_cast<const uint8_t *>(MapViewOfFile(view, FILE_MAP_READ, 0, 0, 0));
    assert(map);
    assert(memcmp(map, disk.data(), bytes) == 0);
    const auto before = resident(map, 2 * half_pages);
    assert(std::count(before.begin(), before.end(), true) == 2 * half_pages);

    const std::vector<Record> files = {
        {"uploaded.weight", 0, 3, 0, bytes / 2},
        {"tok_embeddings.weight", 0, 1, bytes / 2, bytes / 2}
    };
    m5_pack_trim_uploaded(files, true, [&](uint64_t off, uint64_t count) {
        assert(!VirtualUnlock((void *)(map + off), (SIZE_T)count) && GetLastError() == ERROR_NOT_LOCKED);
    });

    const auto after = resident(map, 2 * half_pages);
    assert(std::count(after.begin(), after.begin() + half_pages, true) == 0);
    assert(std::count(after.begin() + half_pages, after.end(), true) == half_pages);
    assert(memcmp(map, disk.data(), bytes) == 0);
    assert(UnmapViewOfFile(map) && CloseHandle(view) && CloseHandle(file));
    printf("m5 pack trim PASS: %zu source pages evicted, %zu embedding pages retained, all bytes match\n", half_pages, half_pages);
}
