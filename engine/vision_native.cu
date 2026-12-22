// Optional in-process image encoder for the Windows servers.
#define NOMINMAX
#include <windows.h>
#include <fstream>
#include <list>
#include <mutex>
#include <chrono>
#include <unordered_map>
#include "json.h"
#include "vision_compute.cuh"
#include "vision_pixels.h"
#include "vision_stacks.cuh"

namespace vision {
using std::string;
using std::runtime_error;

static JVal parse_header(const char *p, size_t n) {
    JParse parser{p,p+n};
    JVal value = parser.val();
    parser.ws();
    if (!parser.ok || parser.p != parser.e || value.t != JVal::Obj)
        throw runtime_error("invalid checkpoint metadata");
    return value;
}
static const JVal &field(const JVal &v, const char *name) {
    auto p = v.get(name);
    if (!p) throw runtime_error(string("missing checkpoint field ") + name);
    return *p;
}
static size_t number(const JVal &v) {
    if (v.t != JVal::Num || !(v.n >= 0 && v.n <= (1ULL<<48)) || floor(v.n) != v.n)
        throw runtime_error("invalid checkpoint offset or dimension");
    return size_t(v.n);
}

// Keep only file mappings on the host. Windows can reclaim cold pages.
struct Shard {
    const char *base = nullptr;
    size_t start = 0, bytes = 0;
    JVal header;
    ~Shard() { if (base) UnmapViewOfFile(base); }
    void open(const string &path) {
        HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) throw runtime_error("cannot open visual shard");
        LARGE_INTEGER size{};
        HANDLE map = GetFileSizeEx(f,&size) && size.QuadPart >= 8 ?
            CreateFileMappingW(f,nullptr,PAGE_READONLY,0,0,nullptr) : nullptr;
        CloseHandle(f);
        if (!map) throw runtime_error("cannot map visual shard");
        base = (const char*)MapViewOfFile(map,FILE_MAP_READ,0,0,0);
        CloseHandle(map);
        if (!base) throw runtime_error("cannot view visual shard");
        bytes = size.QuadPart;
        uint64_t len;
        memcpy(&len,base,8);
        if (len > 100000000 || len > bytes-8) throw runtime_error("invalid shard header");
        start = 8+len;
        header = parse_header(base+8,len);
    }
};

__global__ void expand_bf16(const unsigned short *src, float *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float(unsigned(src[i]) << 16);
}
Tensor Encoder::weight(const string &key) {
    auto packed = loader(key);
    Tensor weight(packed.rows, packed.cols, stream);
    expand_bf16<<<(weight.size()+255)/256,256,0,stream>>>(
        (const unsigned short*)packed.buffer.data(),weight.data(),int(weight.size()));
    check(cudaGetLastError());
    return weight;
}

struct Model {
    Encoder engine;
    string root;
    bool q4;
    std::unordered_map<string,string> files;
    std::unordered_map<string,Shard> shards;
    struct Entry { string uri; int h,w; std::vector<float> rows; };
    std::list<Entry> recent;
    // Keep an optional bounded prefix in its original BF16 representation.
    std::unordered_map<string,Tensor> resident;
    size_t remaining = 0;
    Model(const string &path, bool q): root(path), q4(q) {
        if (const char *limit = getenv("SLIP_VISION_CACHE_MIB")) {
            char *end = nullptr;
            long mib = strtol(limit,&end,10);
            if (*end || mib<0 || mib>8192) throw runtime_error("invalid SLIP_VISION_CACHE_MIB");
            remaining = size_t(mib)<<20;
        }
        std::ifstream f(root + (q ? "/model.safetensors.index.json" :
                                   "/consolidated.safetensors.index.json"), std::ios::binary | std::ios::ate);
        auto n = f.tellg();
        if (!f || n <= 0 || n > 100000000) throw runtime_error("cannot read visual weight index");
        string data(size_t(n),'\0');
        f.seekg(0);
        if (!f.read(data.data(),data.size())) throw runtime_error("short weight index");
        auto index = parse_header(data.data(),data.size());
        for (auto &item : field(index,"weight_map").o) files.emplace(item.first,item.second.s);
        engine.loader = [this](const string &name){ return load(name); };
    }
    ~Model() { cudaStreamSynchronize(engine.stream); }
    PackedMatrix load(const string &name) {
        auto it = files.find(name);
        if (it == files.end()) throw runtime_error("missing tensor " + name);
        const auto &file = it->second;
        if (file.empty() || file.find_first_of("/\\:") != string::npos || file.find("..") != string::npos)
            throw runtime_error("invalid shard name");
        auto &shard = shards[file];
        if (!shard.base) shard.open(root+"/"+file);
        auto &meta = field(shard.header,name.c_str());
        auto &shape = field(meta,"shape").a;
        auto &offsets = field(meta,"data_offsets").a;
        if (field(meta,"dtype").s != "BF16" || shape.empty() || offsets.size()!=2)
            throw runtime_error("unsupported visual weight " + name);
        size_t count = 1;
        for (auto &dim : shape) {
            size_t d = number(dim);
            if (!d || d > 65536 || count > (1u<<26)/d) throw runtime_error("invalid tensor size");
            count *= d;
        }
        size_t a = number(offsets[0]), b = number(offsets[1]);
        if (b < a || b-a != 2*count || b > shard.bytes-shard.start)
            throw runtime_error("invalid tensor bounds");
        int rows = shape.size()==1 ? 1 : int(number(shape[0]));
        Tensor staging;
        auto found = resident.find(name);
        if (found != resident.end()) {
            staging = found->second;
        } else {
            staging = Tensor(1,int((count+1)/2),engine.stream);
            check(cudaMemcpyAsync(staging.data(),shard.base+shard.start+a,b-a,cudaMemcpyHostToDevice,engine.stream));
            if (remaining >= staging.size()*4) {
                resident.emplace(name,staging);
                remaining -= staging.size()*4;
            }
        }
        return {staging, rows, int(count/rows)};
    }
    void encode(const string &uri, uint32_t *header, std::vector<float> &rows) {
        for (auto it=recent.begin(); it!=recent.end(); ++it) {
            if (it->uri != uri) continue;
            header[0]=it->h; header[1]=it->w;
            rows.insert(rows.end(),it->rows.begin(),it->rows.end());
            recent.splice(recent.begin(),recent,it);
            return;
        }
        auto p = pixels(uri,q4);
        int dim = q4 ? 1536 : 588;
        if (p.gh <= 0 || p.gw <= 0 || p.gh > (q4 ? 4096 : 1024) / p.gw ||
            p.patches.size()!=size_t(4*p.gh*p.gw*dim)) throw runtime_error("invalid pixel grid");
        Tensor input(4*p.gh*p.gw,dim,engine.stream);
        check(cudaMemcpyAsync(input.data(),p.patches.data(),input.size()*4,cudaMemcpyHostToDevice,engine.stream));
        auto x = q4 ? encode_q4(engine,input,p.gh,p.gw) : encode_m5(engine,input,p.gh,p.gw);
        if (x.n!=p.gh*p.gw || x.d!=(q4?2048:3072)) throw runtime_error("invalid projection");
        std::vector<float> out(x.size());
        check(cudaMemcpyAsync(out.data(),x.data(),x.size()*4,cudaMemcpyDeviceToHost,engine.stream));
        check(cudaStreamSynchronize(engine.stream));
        for (float v : out) if (!std::isfinite(v)) throw runtime_error("nonfinite projection");
        header[0]=p.gh; header[1]=p.gw;
        rows.insert(rows.end(),out.begin(),out.end());
        if (!getenv("SLIP_VISION_NO_CACHE")) {
            recent.push_front({uri,p.gh,p.gw,std::move(out)});
            if (recent.size()>4) recent.pop_back();
        }
    }
};
} // namespace vision

bool native_image(const char *path, bool qwen, const std::string &uri,
                  uint32_t *header, std::vector<float> &rows) noexcept {
    static std::mutex guard;
    static std::unique_ptr<vision::Model> model;
    std::lock_guard<std::mutex> lock(guard);
    try {
        if (!model || model->root!=path || model->q4!=qwen)
            model = std::make_unique<vision::Model>(path,qwen);
        model->encode(uri,header,rows);
        return true;
    } catch (const std::exception &e) {
        fprintf(stderr,"[vision] %s\n",e.what());
        model.reset();
        return false;
    }
}
