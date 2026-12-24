#include "../engine/m5_pack_read.h"
#include "../engine/m5_load_workers.h"
#include "../engine/m5_scale_row2.h"
#include <cassert>
#include <iostream>
#include <stdexcept>

template<class T> void put(std::vector<uint8_t> &file, size_t offset, T value) {
    std::memcpy(file.data() + offset, &value, sizeof value);
}

int main() {
    // Tiny, complete v1 pack byte image. It has a real header, aligned
    // metadata sections, two ERecs and one tensor blob, without model data.
    constexpr uint64_t page = 4096;
    std::vector<uint8_t> bytes(7 * page);
    std::memcpy(bytes.data(), "SLIPM5\0\0", 8);
    put<uint32_t>(bytes, 8, 1);
    put<uint32_t>(bytes, 12, 4096);
    put<uint32_t>(bytes, 16, 1);
    put<uint32_t>(bytes, 20, 1);
    put<uint64_t>(bytes, 24, page);
    put<uint64_t>(bytes, 32, 128);
    put<uint32_t>(bytes, 40, 1);
    put<uint32_t>(bytes, 44, 1);
    put<uint32_t>(bytes, 48, 2);
    put<uint64_t>(bytes, 56, 2 * page);
    put<uint64_t>(bytes, 64, 3 * page);
    put<uint64_t>(bytes, 72, 4 * page);
    put<uint64_t>(bytes, 80, 5 * page);
    put<uint64_t>(bytes, 88, 2);
    put<uint64_t>(bytes, 96, 6 * page);
    put<uint64_t>(bytes, 104, bytes.size());
    bytes[5 * page] = '{'; bytes[5 * page + 1] = '}';
    put<uint32_t>(bytes, page + 112, 0x12345678);
    put<uint64_t>(bytes, 4 * page, 123456);
    M5PackLayout layout{};
    assert(m5_pack_read_layout(bytes.data(), bytes.size(), layout));
    assert(layout.records==1 && layout.shards==1 && layout.layers==1 && layout.experts==2);
    assert(layout.sections[3].offset==4*page && layout.sections[3].bytes==128);
    auto hash_input=m5_pack_fingerprint_input(bytes.data(), layout);
    assert(hash_input.size()==128+128+64+128+2);
    assert(m5_pack_field<uint32_t>(hash_input.data(),112)==0);
    assert(m5_pack_field<uint64_t>(hash_input.data(),128+128+64)==123456);
    assert(hash_input[hash_input.size()-2]=='{' && hash_input.back()=='}');
    auto bad=bytes;
    put<uint32_t>(bad,page+112,0xaabbccdd);
    // Tensor CRC is intentionally omitted from the metadata fingerprint.
    assert(m5_pack_fingerprint_input(bad.data(),layout)==hash_input);
    put<uint64_t>(bad,4*page,123457);
    // An in-range but altered expert offset changes the fingerprint input.
    assert(m5_pack_fingerprint_input(bad.data(),layout)!=hash_input);
    const auto reject = [&](size_t offset, uint64_t value) {
        auto malformed=bytes;
        put<uint64_t>(malformed,offset,value);
        M5PackLayout untouched=layout;
        assert(!m5_pack_read_layout(malformed.data(),malformed.size(),untouched));
        assert(untouched.sections[3].offset==layout.sections[3].offset);
    };
    assert(!m5_pack_read_layout(nullptr,bytes.size(),layout));
    assert(!m5_pack_read_layout(bytes.data(),4095,layout));
    assert(!m5_pack_read_layout(bytes.data(),4*page+63,layout)); // cut in first ERec
    bad=bytes;
    put<uint64_t>(bad,104,4*page+63); // forged size still cannot contain metadata
    assert(!m5_pack_read_layout(bad.data(),4*page+63,layout));
    reject(72,std::numeric_limits<uint64_t>::max()-63); // legacy check wrapped
    reject(72,3*page); // duplicated metadata region
    reject(72,4*page+1); // unaligned
    reject(72,0); // header overlap
    reject(88,std::numeric_limits<uint64_t>::max()); // config length wraps
    reject(32,64); // index length disagrees with count
    reject(96,4*page); // ERec extends into data region
    reject(96,8*page); // data region outside file
    bad=bytes; put<uint32_t>(bad,48,0xffffffff);
    assert(!m5_pack_read_layout(bad.data(),bad.size(),layout));
    assert(m5_pack_blob_valid(6*page,256,16,8,2,6*page,bytes.size()));
    assert(!m5_pack_blob_valid(5*page,256,16,8,2,6*page,bytes.size()));
    assert(!m5_pack_blob_valid(6*page,256,16,8,2,6*page+256,bytes.size()));
    assert(!m5_pack_blob_valid(6*page,256,16,8,2,6*page,6*page+255));
    assert(!m5_pack_blob_valid(std::numeric_limits<uint64_t>::max()-4095,8192,1,8192,1,6*page,bytes.size()));
    assert(!m5_pack_blob_valid(6*page,0,0xffffffff,0xffffffff,4,6*page,bytes.size()));
    // Raw shard ranges remain native sizes independently of resident row2.
    assert(m5_row2_raw_part_valid(4096,98304,98304,4096,102400));
    assert(!m5_row2_raw_part_valid(4096,98304,98304,4096,102399));
    assert(!m5_row2_raw_part_valid(4095,98304,98304,4096,102400));
    assert(!m5_row2_raw_part_valid(4096,28672,98304,4096,102400));
    assert(!m5_row2_raw_part_valid(std::numeric_limits<uint64_t>::max()-64,98304,98304,4096,102400));

    std::atomic<unsigned> ran{0}, finished{0};
    assert(m5_load_workers(8,[&](const std::atomic<bool>&) {
        ++ran; std::this_thread::yield(); ++finished; return true;
    }));
    assert(ran==8 && finished==8);
    ran=0; finished=0;
    assert(!m5_load_workers(8,[&](const std::atomic<bool>&) {
        const unsigned n=ran++; std::this_thread::yield();
        ++finished;
        if (!n) throw std::runtime_error("worker failed");
        return true;
    }));
    assert(ran==8 && finished==8);
    ran=0;
    assert(!m5_load_workers(8,[&](const std::atomic<bool>&) { ++ran; return false; }));
    assert(ran==8 && !m5_load_workers(0,[&](const std::atomic<bool>&) { return true; }));
    // Deterministically simulate thread creation failure after three
    // successful launches. All successfully created threads must join.
    unsigned attempts=0; ran=0; finished=0;
    assert(!m5_load_workers(8,[&](const std::atomic<bool>&) {
        ++ran; std::this_thread::yield(); ++finished; return true;
    },[&](const auto &run) {
        if (attempts++ == 3) throw std::runtime_error("thread creation failed");
        return std::thread(run);
    }));
    assert(attempts==4 && ran==3 && finished==3);
    std::cout << "v1 pack bounds, normalized fingerprint input, invalid ERec ranges, joined failed worker pool passed\n";
}
