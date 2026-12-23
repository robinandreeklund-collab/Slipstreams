#include "../engine/m5_row2_prepare.h"
#include <cassert>
#include <iostream>
#include <random>
#include <stdexcept>

int main() {
    std::mt19937 rng(1729);
    std::vector<std::vector<uint8_t>> matrices;
    std::vector<M5Row2CountTask> original;
    constexpr int n=193;
    matrices.reserve(n); original.reserve(n);
    for(int i=0;i<n;++i) {
        const int rows=1+(int)(rng()%127), words=i%2==0?6:32;
        matrices.emplace_back((size_t)rows*words*4);
        auto &x=matrices.back();
        for(int r=0;r<rows;++r) {
            uint8_t base=(uint8_t)(1+rng()%252);
            for(int j=0;j<words*4;++j) x[(size_t)r*words*4+j]=(uint8_t)(base+rng()%4);
            if(r%11==0) x[(size_t)r*words*4]=0;
            if(r%17==0) x[(size_t)r*words*4+words*4-1]=255;
        }
        original.push_back({x.data(),rows,words});
    }
    auto serial=original;
    size_t total=0,bytes=0;
    for(auto &t:serial) {
        assert(m5_row2_count(t.native,t.rows,t.words,t.count));
        t.first=total;total+=t.count;bytes+=(size_t)t.rows*t.words*4;
    }
    for(unsigned workers:{1u,2u,4u,8u}) for(int repeat=0;repeat<3;++repeat) {
        auto parallel=original;
        std::atomic<size_t> freed{0},calls{0};size_t sum=0;
        assert(m5_row2_count_tasks(parallel,workers,sum,[&](const uint8_t *,size_t nbytes){
            if(nbytes%7)std::this_thread::yield();
            freed+=nbytes;++calls;
        }));
        assert(sum==total&&freed==bytes&&calls==parallel.size());
        std::vector<uint8_t> table_a(total*M5_ROW2_RAW_ROW),table_b(table_a.size());
        for(size_t i=0;i<parallel.size();++i) {
            const auto &a=serial[i],&b=parallel[i];
            assert(a.first==b.first&&a.count==b.count);
            std::vector<uint8_t> pa((size_t)a.rows*(1+a.words)),pb(pa.size());
            assert(m5_pack_row2_into(a.native,a.rows,a.words,pa.data(),pa.size(),table_a.data(),total,a.first,a.count));
            assert(m5_pack_row2_into(b.native,b.rows,b.words,pb.data(),pb.size(),table_b.data(),total,b.first,b.count));
            assert(pa==pb&&m5_verify_row2_plane(b.native,pb.data(),b.rows,b.words,table_b.data(),total,b.first,b.count));
        }
        assert(table_a==table_b);
    }
    // Last representable index plus a normal row after a full exception
    // table is valid. The 65537th escape is refused before prefix assignment.
    std::vector<uint8_t> all_escape(65536*8,0),one_normal(8,127),one_escape(8,0);
    std::vector<M5Row2CountTask> boundary={{all_escape.data(),65536,2},{one_normal.data(),1,2}};
    size_t sum=19;const auto noop=[](const uint8_t*,size_t){};
    assert(m5_row2_count_tasks(boundary,8,sum,noop)&&sum==65536);
    assert(boundary[0].first==0&&boundary[0].count==65536&&boundary[1].first==65536&&boundary[1].count==0);
    boundary.push_back({one_escape.data(),1,2,123,0});sum=19;
    assert(!m5_row2_count_tasks(boundary,8,sum,noop)&&sum==19&&boundary[2].first==123);
    // Invalid dimensions, worker allocation limits, callback failure. The
    // caller must not consume any count/prefix result when false is returned.
    auto bad=original;bad[7].native=nullptr;sum=19;
    assert(!m5_row2_count_tasks(bad,8,sum,noop)&&sum==19);
    assert(!m5_row2_count_tasks(bad,0,sum,noop)&&sum==19);
    assert(!m5_row2_count_tasks(bad,9,sum,noop)&&sum==19);
    auto good=original;
    assert(!m5_row2_count_tasks(good,8,sum,[](const uint8_t*,size_t){throw std::runtime_error("test release failure");})&&sum==19);
    std::cout<<n<<" synthetic matrices, "<<total<<" exception rows; 12 deterministic 1/2/4/8-worker counts and packed table comparisons, boundary and failures exact\n";
}
