#pragma once
#include <windows.h>
#include <wincodec.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "windowscodecs.lib")

namespace vision {
struct Pixels { int gh, gw; std::vector<float> patches; };
namespace pixel_detail {
using Byte = unsigned char;
struct Image { int w, h; std::vector<Byte> rgba; };
inline void check(bool valid, const char* message) { if (!valid) throw std::runtime_error(message); }
inline void hr(HRESULT result) { check(SUCCEEDED(result), "Image decoding failed"); }
template<class T> struct Com {
    T* p = nullptr;
    Com() = default;
    Com(const Com&) = delete;
    ~Com() { if (p) p->Release(); }
    T* operator->() const { return p; }
    T** out() { return &p; }
};
struct Apartment {
    HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    Apartment() { check(SUCCEEDED(result) || result == RPC_E_CHANGED_MODE, "COM initialization failed"); }
    ~Apartment() { if (SUCCEEDED(result)) CoUninitialize(); }
};
inline uint32_t le(const Byte* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
inline uint32_t be(const Byte* p) { return uint32_t(p[3]) | uint32_t(p[2]) << 8 | uint32_t(p[1]) << 16 | uint32_t(p[0]) << 24; }
inline int orientation(const Byte* data, size_t n) {
    if (n >= 6 && !memcmp(data, "Exif\0\0", 6)) { data += 6; n -= 6; }
    if (n < 8) return 1;
    bool little = data[0] == 'I' && data[1] == 'I';
    if (!little && !(data[0] == 'M' && data[1] == 'M')) return 1;
    auto u16 = [little](const Byte* p) { return little ? unsigned(p[0]) | unsigned(p[1]) << 8 : unsigned(p[1]) | unsigned(p[0]) << 8; };
    auto u32 = [little](const Byte* p) { return little ? le(p) : be(p); };
    if (u16(data + 2) != 42) return 1;
    size_t off = u32(data + 4);
    if (off > n - 2) return 1;
    size_t entries = u16(data + off); off += 2;
    if (entries > (n - off) / 12) return 1;
    for (size_t i = 0; i < entries; ++i, off += 12) {
        if (u16(data + off) == 274 && u16(data + off + 2) == 3 && u32(data + off + 4) == 1) {
            unsigned value = u16(data + off + 8); return value >= 1 && value <= 8 ? int(value) : 1;
        }
    }
    return 1;
}
inline std::vector<Byte> base64(const std::string& uri, size_t off) {
    const size_t max_bytes = 4 * 1024 * 1024;
    size_t len = uri.size() - off;
    check(len && len % 4 == 0 && len <= (max_bytes + 2) / 3 * 4, "Invalid image size or base64");
    auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<Byte> out; out.reserve(len / 4 * 3);
    for (; off < uri.size(); off += 4) {
        int a = value(uri[off]), b = value(uri[off+1]), c = value(uri[off+2]), d = value(uri[off+3]);
        bool pad2 = uri[off+2] == '=', pad1 = uri[off+3] == '=';
        check(a >= 0 && b >= 0 && (c >= 0 || (pad2 && pad1)) && (d >= 0 || pad1) &&
              (!(pad1 || pad2) || off + 4 == uri.size()), "Invalid base64 image");
        out.push_back(Byte((a << 2) | (b >> 4)));
        if (!pad2) out.push_back(Byte((b << 4) | (c >> 2)));
        if (!pad1) out.push_back(Byte((c << 6) | d));
    }
    check(out.size() <= max_bytes, "Image too large");
    return out;
}
inline void dimensions(uint32_t w, uint32_t h) {
    check(w && h && uint64_t(w) * h <= 16000000 && uint64_t(w) <= 32ull*h && uint64_t(h) <= 32ull*w,
          "Invalid image dimensions");
}
// Inspect file signatures, animation chunks, and TIFF orientation before invoking a codec.
inline int inspect(const std::vector<Byte>& data, int format) {
    const Byte* p = data.data(); size_t n = data.size(); int orient = 1;
    if (format == 0) {
        check(n >= 4 && p[0] == 255 && p[1] == 216, "Image format mismatch");
        size_t i = 2;
        while (i + 1 < n && p[i] == 255) {
            while (i < n && p[i] == 255) ++i;
            if (i == n) break;
            Byte marker = p[i++];
            if (marker == 0xda || marker == 0xd9) break;
            if (marker == 1 || (marker >= 0xd0 && marker <= 0xd7)) continue;
            check(n - i >= 2, "Invalid JPEG segment");
            size_t len = (p[i] << 8) | p[i+1];
            check(len >= 2 && len <= n - i, "Invalid JPEG segment");
            if ((marker >= 0xc0 && marker <= 0xcf) && marker != 0xc4 && marker != 0xc8 && marker != 0xcc) {
                check(len >= 8, "Invalid JPEG frame");
                dimensions((p[i+5] << 8) | p[i+6], (p[i+3] << 8) | p[i+4]);
            }
            if (marker == 0xe1 && len >= 8 && !memcmp(p+i+2, "Exif\0\0", 6)) orient = orientation(p+i+2, len-2);
            i += len;
        }
    } else if (format == 1) {
        check(n >= 33 && !memcmp(p, "\x89PNG\r\n\x1a\n", 8) && !memcmp(p+12, "IHDR", 4), "Image format mismatch");
        dimensions(be(p+16), be(p+20));
        for (size_t i = 8; i + 12 <= n;) {
            size_t len = be(p+i); check(len <= n-i-12, "Invalid PNG chunk");
            check(memcmp(p+i+4, "acTL", 4) && memcmp(p+i+4, "fcTL", 4), "Animated image rejected");
            if (!memcmp(p+i+4, "eXIf", 4)) orient = orientation(p+i+8, len);
            i += len+12;
        }
    } else {
        check(n >= 12 && !memcmp(p, "RIFF", 4) && !memcmp(p+8, "WEBP", 4) && uint64_t(le(p+4))+8 == n, "Image format mismatch");
        for (size_t i = 12; i + 8 <= n;) {
            size_t len = le(p+i+4); check(len + (len & 1) <= n-i-8, "Invalid WebP chunk");
            check(memcmp(p+i, "ANIM", 4) && memcmp(p+i, "ANMF", 4), "Animated image rejected");
            if (!memcmp(p+i, "VP8X", 4)) {
                check(len >= 10 && !(p[i+8] & 2), "Animated or malformed WebP");
                auto dim = [](const Byte* q) { return 1u + (uint32_t(q[0]) | uint32_t(q[1]) << 8 | uint32_t(q[2]) << 16); };
                dimensions(dim(p+i+12), dim(p+i+15));
            }
            if (!memcmp(p+i, "EXIF", 4)) orient = orientation(p+i+8, len);
            i += 8 + len + (len & 1);
        }
    }
    return orient;
}
inline Image wic(std::vector<Byte>& data) {
    Apartment apartment;
    Com<IWICImagingFactory> factory;
    hr(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.out())));
    Com<IWICStream> stream; hr(factory->CreateStream(stream.out()));
    hr(stream->InitializeFromMemory(data.data(), DWORD(data.size())));
    Com<IWICBitmapDecoder> decoder; hr(factory->CreateDecoderFromStream(stream.p, nullptr, WICDecodeMetadataCacheOnDemand, decoder.out()));
    UINT frames = 0; hr(decoder->GetFrameCount(&frames)); check(frames == 1, "Animated image rejected");
    Com<IWICBitmapFrameDecode> frame; hr(decoder->GetFrame(0, frame.out()));
    UINT w, h; hr(frame->GetSize(&w, &h)); dimensions(w, h);
    Com<IWICFormatConverter> converter; hr(factory->CreateFormatConverter(converter.out()));
    hr(converter->Initialize(frame.p, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom));
    Image im{int(w), int(h), std::vector<Byte>(size_t(w)*h*4)};
    hr(converter->CopyPixels(nullptr, w*4, UINT(im.rgba.size()), im.rgba.data()));
    return im;
}
// A trusted operator may point to a native libwebp DLL if WIC lacks its WebP codec.
inline Image decode_image(std::vector<Byte>& data, int format) {
    try { return wic(data); }
    catch (const std::runtime_error&) {
        if (format != 2) throw;
        wchar_t path[32768];
        DWORD len = GetEnvironmentVariableW(L"SLIP_VISION_WEBP_DLL", path, DWORD(sizeof(path)/sizeof(path[0])));
        check(len >= 3 && len < sizeof(path)/sizeof(path[0]) && path[1]==L':' && (path[2]==L'\\' || path[2]==L'/'),
              "WebP codec unavailable; set SLIP_VISION_WEBP_DLL to the full libwebp DLL path");
        struct Module { HMODULE handle; ~Module() { if (handle) FreeLibrary(handle); } } module{
            LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)};
        check(module.handle != nullptr, "Failed to load libwebp");
        using GetInfo = int (__cdecl*)(const Byte*, size_t, int*, int*);
        using Decode = Byte* (__cdecl*)(const Byte*, size_t, Byte*, size_t, int);
        auto get_info = reinterpret_cast<GetInfo>(GetProcAddress(module.handle, "WebPGetInfo"));
        auto decode = reinterpret_cast<Decode>(GetProcAddress(module.handle, "WebPDecodeRGBAInto"));
        int w=0,h=0;
        check(get_info && decode && get_info(data.data(), data.size(), &w, &h), "Invalid WebP image");
        dimensions(w,h);
        Image im{w,h,std::vector<Byte>(size_t(w)*h*4)};
        check(decode(data.data(),data.size(),im.rgba.data(),im.rgba.size(),w*4) != nullptr,"Invalid WebP image");
        return im;
    }
}
inline Image orient_image(Image im, int o) {
    if (o == 1) return im;
    bool swap = o >= 5;
    Image target{swap ? im.h : im.w, swap ? im.w : im.h, std::vector<Byte>(im.rgba.size())};
    for (int y=0; y<target.h; ++y) for (int x=0; x<target.w; ++x) {
        int sx = swap ? y : x, sy = swap ? x : y;
        if (o == 2 || o == 3 || o == 7 || o == 8) sx = im.w-1-sx;
        if (o == 3 || o == 4 || o == 6 || o == 7) sy = im.h-1-sy;
        memcpy(target.rgba.data()+(size_t(y)*target.w+x)*4, im.rgba.data()+(size_t(sy)*im.w+sx)*4, 4);
    }
    return target;
}
inline double lanczos(double x) {
    x = std::abs(x); if (x >= 3) return 0; if (x < 1e-12) return 1;
    double p = 3.14159265358979323846 * x;
    return std::sin(p)/p * std::sin(p/3)/(p/3);
}
inline double cubic(double x) {
    x = std::abs(x); if (x < 1) return 1.5*x*x*x-2.5*x*x+1;
    if (x < 2) return -.5*x*x*x+2.5*x*x-4*x+2;
    return 0;
}
// Pillow's separable, 22-bit quantized resampling for byte pixels.
inline Image resample_axis(const Image& im, int count, bool horizontal, bool thumbnail, double extent=0) {
    int old = horizontal ? im.w : im.h;
    if (!extent) extent=old;
    if (extent == count && old == count) return im;
    Image out{horizontal ? count : im.w, horizontal ? im.h : count, {}};
    out.rgba.resize(size_t(out.w)*out.h*4);
    double scale = extent/count, stretch = (std::max)(scale, 1.0), radius = (thumbnail ? 3 : 2)*stretch;
    for (int k=0; k<count; ++k) {
        double center = (k+.5)*scale;
        int lo=(std::max)(0,int(center-radius+.5)), hi=(std::min)(old,int(center+radius+.5));
        std::vector<double> raw; double sum=0;
        for (int a=lo; a<hi; ++a) { double t=(a+.5-center)/stretch; double w=thumbnail?lanczos(t):cubic(t); raw.push_back(w); sum+=w; }
        std::vector<int> coeff;
        for (double w : raw) coeff.push_back(int(std::round(w/sum*(1<<22))));
        int other = horizontal ? out.h : out.w;
        for (int j=0; j<other; ++j) for (int c=0; c<4; ++c) {
            int64_t total=1<<21;
            for (int a=lo; a<hi; ++a) {
                size_t src=horizontal ? size_t(j)*im.w+a : size_t(a)*im.w+j;
                total+=int64_t(im.rgba[4*src+c])*coeff[a-lo];
            }
            size_t dst=horizontal ? size_t(j)*out.w+k : size_t(k)*out.w+j;
            out.rgba[4*dst+c]=Byte((std::max)(int64_t(0),(std::min)(int64_t(255),total>>22)));
        }
    }
    return out;
}
inline Image resize(Image im,int w,int h,bool thumbnail) {
    if (im.w==w && im.h==h) return im;
    return resample_axis(resample_axis(im,w,true,thumbnail),h,false,thumbnail);
}
inline Image reduce(const Image& im, int fx, int fy) {
    Image out{(im.w+fx-1)/fx, (im.h+fy-1)/fy,{}};
    out.rgba.resize(size_t(out.w)*out.h*4);
    for (int y=0;y<out.h;++y) for (int x=0;x<out.w;++x) {
        int xend=(std::min)(im.w,(x+1)*fx), yend=(std::min)(im.h,(y+1)*fy);
        unsigned n=(xend-x*fx)*(yend-y*fy);
        unsigned totals[4]={};
        for(int sy=y*fy;sy<yend;++sy) for(int sx=x*fx;sx<xend;++sx) for(int c=0;c<4;++c)
            totals[c]+=im.rgba[4*(size_t(sy)*im.w+sx)+c];
        for(int c=0;c<4;++c) out.rgba[4*(size_t(y)*out.w+x)+c]=Byte((totals[c]+n/2)/n);
    }
    return out;
}
inline Image thumbnail(Image im, bool nearest, bool alpha_mode, int edge) {
    if ((std::max)(im.w,im.h)>edge) {
        int w=im.w, h=im.h;
        double aspect=double(w)/h;
        if(w>h) {
            double raw=edge/aspect; int lo=int(std::floor(raw)), hi=int(std::ceil(raw));
            h=(std::max)(1, std::abs(aspect-double(edge)/lo)<=std::abs(aspect-double(edge)/hi)?lo:hi); w=edge;
        } else { w=(std::max)(1,int(std::ceil(edge*aspect-.5))); h=edge; }
        if(nearest) {
            Image out{w,h,std::vector<Byte>(size_t(w)*h*4)};
            for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
                int sy=int((y+.5)*im.h/h), sx=int((x+.5)*im.w/w);
                memcpy(out.rgba.data()+4*(size_t(y)*w+x),im.rgba.data()+4*(size_t(sy)*im.w+sx),4);
            }
            im=std::move(out);
        } else if (alpha_mode) {
            for (size_t i=0;i<im.rgba.size();i+=4) for(int c=0;c<3;++c)
                im.rgba[i+c]=Byte((unsigned(im.rgba[i+c])*im.rgba[i+3]+127)/255);
            im=resize(std::move(im),w,h,true);
            for (size_t i=0;i<im.rgba.size();i+=4) if (im.rgba[i+3]) for(int c=0;c<3;++c)
                im.rgba[i+c]=Byte((std::min)(255u,unsigned(im.rgba[i+c])*255/im.rgba[i+3]));
        } else {
            int fx=(std::max)(1,im.w/w/2), fy=(std::max)(1,im.h/h/2);
            double box_w=double(im.w)/fx, box_h=double(im.h)/fy;
            if(fx>1 || fy>1) im=reduce(im,fx,fy);
            im=resample_axis(resample_axis(im,w,true,true,box_w),h,false,true,box_h);
        }
    }
    for (size_t i=0;i<im.rgba.size();i+=4) {
        unsigned a=im.rgba[i+3];
        for(int c=0;c<3;++c) im.rgba[i+c]=Byte((unsigned(im.rgba[i+c])*a+255*(255-a)+127)/255);
        im.rgba[i+3]=255;
    }
    return im;
}
inline int round_even(double n) {
    int lo=int(std::floor(n)); double frac=n-lo;
    return lo + (frac>.5 || (frac==.5 && (lo&1)));
}
struct Weight { int index; float weight; };
inline std::vector<Weight> area_weights(int old,int count,int k,bool both_down) {
    double scale=double(old)/count;
    if (!both_down) {
        int first=int(std::floor(k*scale));
        double frac=(k+1)-(first+1)/scale;
        float second=frac<=0?0:float(frac-std::floor(frac));
        return {{(std::min)(first,old-1),1-second},{(std::min)(first+1,old-1),second}};
    }
    double lo=k*scale, hi=(k+1)*scale;
    std::vector<Weight> out;
    for(int i=int(std::floor(lo));i<old && i<hi;++i) {
        double overlap=(std::min)(hi,double(i+1))-(std::max)(lo,double(i));
        if(overlap>0) out.push_back({i,float(overlap/scale)});
    }
    return out;
}
inline std::vector<float> area_rgb(const Image& im,int w,int h) {
    std::vector<float> out(size_t(w)*h*3);
    bool both_down=w<=im.w && h<=im.h;
    std::vector<std::vector<Weight>> xs; for(int x=0;x<w;++x) xs.push_back(area_weights(im.w,w,x,both_down));
    for(int y=0;y<h;++y) {
        auto ys=area_weights(im.h,h,y,both_down);
        for(int x=0;x<w;++x) for(int c=0;c<3;++c) {
            float total=0;
            for(auto wy:ys) { float row=0; for(auto wx:xs[x]) row+=im.rgba[4*(size_t(wy.index)*im.w+wx.index)+c]*wx.weight; total+=row*wy.weight; }
            out[3*(size_t(y)*w+x)+c]=total;
        }
    }
    return out;
}
} // namespace pixel_detail

inline Pixels pixels(const std::string& uri,bool q4) {
    using namespace pixel_detail;
    const char* prefixes[]={"data:image/jpeg;base64,","data:image/png;base64,","data:image/webp;base64,"};
    int format=0; while(format<3 && uri.compare(0,strlen(prefixes[format]),prefixes[format])) ++format;
    check(format<3,"Expected inline JPEG, PNG or WebP");
    auto bytes=base64(uri,strlen(prefixes[format]));
    int o=inspect(bytes,format);
    Image im=orient_image(decode_image(bytes,format),o);
    bool nearest=format==1 && (bytes[25]==3 || (bytes[24]==1 && bytes[25]==0));
    bool alpha_mode=format==1 && (bytes[25]==4 || bytes[25]==6);
    if(format==2) for(size_t i=3;i<im.rgba.size();i+=4) if(im.rgba[i]!=255) { alpha_mode=true; break; }
    const char *limit = q4 ? std::getenv("SLIP_VISION_EDGE") : nullptr;
    const int edge = limit ? std::clamp(std::atoi(limit),448,1920) : 448;
    im=thumbnail(std::move(im),nearest,alpha_mode,edge);
    const int patch=q4?16:14, stride=2*patch;
    int gh,gw;
    if(q4) {
        gh=round_even(double(im.h)/stride); gw=round_even(double(im.w)/stride);
        if(gh*gw*stride*stride<65536) {
            double scale=std::sqrt(65536.0/(im.h*im.w));
            gh=int(std::ceil(im.h*scale/stride)); gw=int(std::ceil(im.w*scale/stride));
        }
    } else { gh=(im.h+stride-1)/stride; gw=(im.w+stride-1)/stride; }
    const int height=gh*stride,width=gw*stride;
    check(gh>0 && gw>0 && gh*gw<=(q4?4096:1024),"Invalid image token grid");
    std::vector<float> rgb;
    if(q4) {
        im=resize(std::move(im),width,height,false);
        rgb.resize(size_t(width)*height*3);
        for(size_t i=0;i<rgb.size()/3;++i) for(int c=0;c<3;++c) rgb[i*3+c]=(im.rgba[i*4+c]*(1.f/255.f)-.5f)/.5f;
    } else {
        rgb=area_rgb(im,width,height);
        const float mean[]={.48145466f,.4578275f,.40821073f},stddev[]={.26862954f,.26130258f,.27577711f};
        for(size_t i=0;i<rgb.size();++i) rgb[i]=(rgb[i]/255.f-mean[i%3])/stddev[i%3];
    }
    Pixels output{gh,gw,{}};
    output.patches.reserve(size_t(height)*width*3*(q4?2:1));
    auto emit=[&](int py,int px) {
        for(int c=0;c<3;++c) for(int t=0;t<(q4?2:1);++t) for(int y=0;y<patch;++y) for(int x=0;x<patch;++x)
            output.patches.push_back(rgb[3*(size_t(py*patch+y)*width+px*patch+x)+c]);
    };
    if(q4) {
        for(int y=0;y<gh;++y) for(int x=0;x<gw;++x) for(int dy=0;dy<2;++dy) for(int dx=0;dx<2;++dx) emit(2*y+dy,2*x+dx);
    } else { for(int y=0;y<2*gh;++y) for(int x=0;x<2*gw;++x) emit(y,x); }
    return output;
}
} // namespace vision
