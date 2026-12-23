#include "../engine/m5_scale_row2.h"
#include <array>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

namespace fs = std::filesystem;
uint64_t read_le(const uint8_t *p, int n) {
    uint64_t value=0;
    for(int i=0;i<n;++i) value|=(uint64_t)p[i]<<(8*i);
    return value;
}
void read_at(std::ifstream &in,uint64_t offset,uint8_t *data,size_t bytes) {
    in.seekg((std::streamoff)offset);
    if(!in.read((char*)data,(std::streamsize)bytes)) throw std::runtime_error("short model metadata/scale read");
}
struct Shard { std::string name; uint64_t size,header; };
struct Matrix { uint64_t offset; uint32_t shard; int rows,words; size_t first=0,count=0; };

void synthetic() {
    assert(m5_row2_scale_plane_bytes(4096,768)==28672);
    assert(m5_row2_raw_part_valid(100,50,50,100,150));
    assert(!m5_row2_raw_part_valid(99,50,50,100,150));
    assert(!m5_row2_raw_part_valid(UINT64_MAX,50,50,100,150));
    assert(!m5_row2_raw_part_valid(100,49,50,100,150));
    assert(!m5_row2_raw_part_valid(101,50,50,100,150));
    for(int columns:{24,128}) {
        constexpr int rows=258;
        const int words=columns/4;
        std::vector<uint8_t> native((size_t)rows*columns);
        for(int base=0;base<256;++base) for(int j=0;j<columns;++j)
            native[(size_t)base*columns+j]=(uint8_t)(base+j%(1+std::min(3,255-base)));
        for(int j=0;j<columns;++j) {
            native[(size_t)256*columns+j]=j&1?255:0;
            native[(size_t)257*columns+j]=j==columns-1?104:100;
        }
        size_t count=0; assert(m5_row2_count(native.data(),rows,words,count)&&count==3);
        std::vector<uint8_t> table(8*M5_ROW2_RAW_ROW,0xa5), a((size_t)rows*(1+words)+7,0xa5), b(a.size(),0xa5);
        // Same immutable input, disjoint global row ranges, like two pack workers.
        std::thread t([&] { assert(m5_pack_row2_into(native.data(),rows,words,a.data(),a.size(),table.data(),8,1,3));
                            assert(m5_verify_row2_plane(native.data(),a.data(),rows,words,table.data(),8,1,3)); });
        assert(m5_pack_row2_into(native.data(),rows,words,b.data(),b.size(),table.data(),8,4,3));
        assert(m5_verify_row2_plane(native.data(),b.data(),rows,words,table.data(),8,4,3));
        t.join();
        assert(std::all_of(table.begin(),table.begin()+M5_ROW2_RAW_ROW,[](uint8_t x){return x==0xa5;}));
        assert(std::all_of(table.end()-M5_ROW2_RAW_ROW,table.end(),[](uint8_t x){return x==0xa5;}));
        assert(std::all_of(a.end()-7,a.end(),[](uint8_t x){return x==0;}));
        auto saved_a=a,saved_table=table;
        assert(!m5_pack_row2_into(native.data(),rows,words,a.data(),a.size(),table.data(),8,6,3));
        assert(!m5_pack_row2_into(native.data(),rows,words,a.data(),a.size(),table.data(),8,1,2));
        assert(!m5_pack_row2_into(native.data(),rows,words,a.data(),1,table.data(),8,1,3));
        assert(a==saved_a&&table==saved_table);
        assert(!m5_verify_row2_plane(native.data(),a.data(),rows,words,table.data(),8,4,3));
        // Verify that corrupting an escape index is rejected before reading
        // any other worker's raw row.
        a[rows]=7; a[rows+1]=0;
        assert(!m5_verify_row2_plane(native.data(),a.data(),rows,words,table.data(),8,1,3));
    }
    std::vector<uint8_t> native(24), packed(7), table(M5_ROW2_MAX_EXCEPTIONS*M5_ROW2_RAW_ROW);
    for(int j=0;j<24;++j) native[j]=(uint8_t)j;
    assert(m5_pack_row2_into(native.data(),1,6,packed.data(),packed.size(),table.data(),65536,65535,1));
    assert(packed[0]==0&&packed[1]==255&&packed[2]==255);
    assert(m5_verify_row2_plane(native.data(),packed.data(),1,6,table.data(),65536,65535,1));
    assert(!m5_pack_row2_into(native.data(),1,6,packed.data(),packed.size(),table.data(),65536,65536,1));
    std::fill(native.begin(),native.end(),(uint8_t)255);
    assert(m5_pack_row2_into(native.data(),1,6,packed.data(),packed.size(),nullptr,0,0,0));
    assert(m5_verify_row2_plane(native.data(),packed.data(),1,6,nullptr,0,0,0));
}

void real_model(const fs::path &pack_path,const fs::path &release) {
    std::ifstream pack(pack_path,std::ios::binary);
    std::array<uint8_t,4096> head{}; read_at(pack,0,head.data(),head.size());
    assert(std::equal(head.begin(),head.begin()+6,"SLIPM5")&&read_le(head.data()+8,4)==1&&read_le(head.data()+16,4)==1);
    const uint64_t pack_bytes=fs::file_size(pack_path);
    assert(read_le(head.data()+104,8)==pack_bytes);
    const size_t n_shards=(size_t)read_le(head.data()+40,4), n_layers=(size_t)read_le(head.data()+44,4),n_experts=(size_t)read_le(head.data()+48,4);
    const uint64_t so=read_le(head.data()+56,8),lo=read_le(head.data()+64,8),eo=read_le(head.data()+72,8);
    assert(n_shards==4&&n_layers==29&&n_experts==14848);
    assert(m5_row2_raw_part_valid(so,n_shards*128,n_shards*128,4096,pack_bytes));
    assert(m5_row2_raw_part_valid(lo,n_layers*64,n_layers*64,4096,pack_bytes));
    assert(m5_row2_raw_part_valid(eo,n_experts*64,n_experts*64,4096,pack_bytes));
    std::vector<Shard> shards; std::vector<std::ifstream> files;
    for(size_t i=0;i<n_shards;++i) {
        std::array<uint8_t,128> rec{}; read_at(pack,so+i*128,rec.data(),rec.size());
        size_t len=0; while(len<72&&rec[len]) ++len;
        Shard shard{std::string((char*)rec.data(),len),read_le(rec.data()+72,8),read_le(rec.data()+80,8)};
        assert(shard.size==fs::file_size(release/shard.name)&&shard.header<shard.size);
        files.emplace_back(release/shard.name,std::ios::binary);
        shards.push_back(shard);
    }
    std::vector<Matrix> matrices; std::vector<bool> seen(n_experts,false);
    for(size_t l=0;l<n_layers;++l) {
        std::array<uint8_t,64> layer{}; read_at(pack,lo+l*64,layer.data(),layer.size());
        const size_t first=(size_t)read_le(layer.data()+40,4);
        assert(read_le(layer.data()+28,4)==512&&read_le(layer.data()+32,4)==4096&&read_le(layer.data()+36,4)==768);
        assert(first+512<=n_experts);
        for(size_t e=0;e<512;++e) {
            assert(!seen[first+e]);seen[first+e]=true;
            std::array<uint8_t,64> expert{}; read_at(pack,eo+(first+e)*64,expert.data(),expert.size());
            for(int k=0;k<4;++k) {
                const uint8_t *p=expert.data()+16*k;
                const uint64_t offset=read_le(p,8), bytes=read_le(p+8,4); const uint32_t shard=(uint32_t)read_le(p+12,4);
                assert(shard<shards.size() && m5_row2_raw_part_valid(offset,bytes,k%2?98304:1572864,shards[shard].header,shards[shard].size));
                if(k%2) matrices.push_back({offset,shard,k==1?4096:768,k==1?6:32});
            }
        }
    }
    // Read sorted by shard/offset; assign prefixes in original layer/expert
    // order, exactly like the production loader.
    std::vector<size_t> order(matrices.size()); for(size_t i=0;i<order.size();++i) order[i]=i;
    std::sort(order.begin(),order.end(),[&](size_t a,size_t b){const auto &x=matrices[a],&y=matrices[b];return x.shard==y.shard?x.offset<y.offset:x.shard<y.shard;});
    std::vector<uint8_t> raw(98304), packed(28672);
    for(size_t i:order) {auto &m=matrices[i];read_at(files[m.shard],m.offset,raw.data(),raw.size());assert(m5_row2_count(raw.data(),m.rows,m.words,m.count));}
    size_t rows=0; for(auto &m:matrices){m.first=rows;rows+=m.count;}
    assert(rows==8928);
    std::vector<uint8_t> table(rows*M5_ROW2_RAW_ROW);
    for(size_t i:order) {
        const auto &m=matrices[i];read_at(files[m.shard],m.offset,raw.data(),raw.size());
        assert(m5_pack_row2_into(raw.data(),m.rows,m.words,packed.data(),packed.size(),table.data(),rows,m.first,m.count));
        assert(m5_verify_row2_plane(raw.data(),packed.data(),m.rows,m.words,table.data(),rows,m.first,m.count));
    }
    std::cout<<matrices.size()<<" actual scale matrices, "<<matrices.size()*raw.size()<<" scale bytes exact; "<<rows<<" deterministic global exception rows\n";
}
int main(int argc,char **argv) {
    synthetic();
    std::cout<<"row2 CPU sentinel, disjoint workers, raw ERec bounds, index65535/reject, slot padding exact\n";
    if(argc==3) real_model(argv[1],argv[2]);
    else if(argc!=1) return 2;
}
