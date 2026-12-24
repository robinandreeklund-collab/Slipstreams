#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

// The v1 pack format uses aligned, ordered metadata sections followed by
// the tensor blobs. Validate bounds before deriving any mapped pointer.
struct M5PackSection { uint64_t offset, bytes; };
struct M5PackLayout {
    uint32_t records, shards, layers, experts;
    std::array<M5PackSection, 5> sections;
    uint64_t data_offset;
};

inline bool m5_pack_range_valid(uint64_t offset, uint64_t bytes, uint64_t end) {
    return offset <= end && bytes <= end - offset;
}

template<class T> inline T m5_pack_field(const uint8_t *p, std::size_t offset) {
    T value;
    std::memcpy(&value, p + offset, sizeof value);
    return value;
}

// Header identity, completion and declared-size diagnostics remain in
// load(). This function validates those fields as well for CPU callers.
inline bool m5_pack_read_layout(const uint8_t *p, uint64_t file_size, M5PackLayout &out) {
    constexpr uint64_t alignment = 4096;
    if (!p || file_size < alignment || std::memcmp(p, "SLIPM5\0\0", 8) ||
        m5_pack_field<uint32_t>(p, 8) != 1 || m5_pack_field<uint32_t>(p, 12) != alignment ||
        m5_pack_field<uint32_t>(p, 16) != 1 || m5_pack_field<uint64_t>(p, 104) != file_size)
        return false;
    M5PackLayout layout{};
    layout.records = m5_pack_field<uint32_t>(p, 20);
    layout.shards = m5_pack_field<uint32_t>(p, 40);
    layout.layers = m5_pack_field<uint32_t>(p, 44);
    layout.experts = m5_pack_field<uint32_t>(p, 48);
    layout.sections = {{{m5_pack_field<uint64_t>(p, 24), uint64_t(layout.records) * 128},
                         {m5_pack_field<uint64_t>(p, 56), uint64_t(layout.shards) * 128},
                         {m5_pack_field<uint64_t>(p, 64), uint64_t(layout.layers) * 64},
                         {m5_pack_field<uint64_t>(p, 72), uint64_t(layout.experts) * 64},
                         {m5_pack_field<uint64_t>(p, 80), m5_pack_field<uint64_t>(p, 88)}}};
    layout.data_offset = m5_pack_field<uint64_t>(p, 96);
    if (m5_pack_field<uint64_t>(p, 32) != layout.sections[0].bytes ||
        layout.data_offset % alignment || layout.data_offset > file_size || file_size % alignment)
        return false;
    uint64_t previous_end = alignment;
    for (const auto &section : layout.sections) {
        if (section.offset % alignment || section.offset < previous_end ||
            !m5_pack_range_valid(section.offset, section.bytes, layout.data_offset)) return false;
        previous_end = section.offset + section.bytes;
    }
    out = layout;
    return true;
}

inline bool m5_pack_blob_valid(uint64_t offset, uint64_t bytes, uint32_t rows, uint32_t cols,
                               uint64_t item, uint64_t previous_end, uint64_t file_size) {
    const uint64_t cells = uint64_t(rows) * cols;
    return item && cells <= std::numeric_limits<uint64_t>::max() / item &&
           bytes == cells * item && offset % 4096 == 0 && offset >= previous_end &&
           m5_pack_range_valid(offset, bytes, file_size);
}

template<class Rec>
inline bool m5_pack_upload_tensor(const Rec &rec, bool drafter) {
    return (rec.block != -2 || drafter) && rec.name != "tok_embeddings.weight";
}

// load() has checked disjoint records, all starting on 4 KiB boundaries.
// Keep F32 blobs for vec_host() and the BF16 token embedding for CPU lookup.
// The caller checks the system page size before changing page residency.
template<class Records, class Trim>
void m5_pack_trim_uploaded(const Records &records, bool drafter, Trim trim) {
    uint64_t start = 0, end = 0;
    for (const auto &rec : records) {
        if (rec.kind == 2 || !m5_pack_upload_tensor(rec, drafter) || !rec.bytes) continue;
        if (end > start && rec.off - end >= 4096) {
            trim(start, end - start);
            start = end = 0;
        }
        if (!end) start = rec.off;
        end = rec.off + rec.bytes;
    }
    if (end > start) trim(start, end - start);
}

// pack_m5.py hashes the five unpadded metadata sections in order, with
// each tensor CRC's four bytes cleared. Row2 checks that fingerprint,
// catching accidental in-range ERec edits as well as range corruption.
// Only metadata is copied (about a MiB for the released pack). The layout
// must come from a successful m5_pack_read_layout on this mapping.
inline std::vector<uint8_t> m5_pack_fingerprint_input(const uint8_t *p, const M5PackLayout &layout) {
    uint64_t bytes = 0;
    for (const auto &section : layout.sections) bytes += section.bytes;
    std::vector<uint8_t> input;
    input.reserve(static_cast<std::size_t>(bytes));
    for (const auto &section : layout.sections)
        input.insert(input.end(), p + section.offset, p + section.offset + section.bytes);
    for (uint32_t i = 0; i < layout.records; ++i)
        std::memset(input.data() + std::size_t(i) * 128 + 112, 0, 4);
    return input;
}
