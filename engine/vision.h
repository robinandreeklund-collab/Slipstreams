// Optional in-process CUDA encoder or inherited pipes to the reference launcher.
// No client-supplied filenames, commands or external URLs.
#pragma once
#include <cmath>
#ifdef SLIPSTREAM_VISION
#include <windows.h>
#ifdef SLIPSTREAM_NATIVE_VISION
bool native_image(const char *path, bool qwen, const std::string &uri,
                  uint32_t *header, std::vector<float> &rows) noexcept;
#endif
#endif

struct ImageRows {
    struct Grid { int start, h, w, offset; };
    std::vector<Grid> grids;
    std::vector<float> rows;
    bool empty() const { return grids.empty(); }
    const float *m5_row(int pos) const {
        for (auto g : grids) {
            const int i = pos - g.start;
            if (i >= 0 && i < g.h * (g.w + 1) && i % (g.w + 1) < g.w)
                return rows.data() + (size_t)(g.offset + i - i / (g.w + 1)) * 3072;
        }
        return nullptr;
    }
#ifdef SLIPSTREAM_VISION
    static HANDLE pipe(const char *key) {
        const char *s = getenv(key);
        return s ? (HANDLE)(uintptr_t)strtoull(s, nullptr, 10) : nullptr;
    }
    static bool transfer(void *buf, size_t n, bool write) {
        HANDLE h = pipe(write ? "SLIP_VISION_WRITE" : "SLIP_VISION_READ");
        char *p = (char *)buf;
        while (n) {
            DWORD k = 0, count = (DWORD)std::min(n, size_t(65536));
            if (!(write ? WriteFile(h, p, count, &k, nullptr) : ReadFile(h, p, count, &k, nullptr)) || !k) return false;
            p += k; n -= k;
        }
        return true;
    }
#endif
    static bool enabled(const char *model) {
#ifdef SLIPSTREAM_VISION
#ifdef SLIPSTREAM_NATIVE_VISION
        const char *path = getenv("SLIP_VISION_WEIGHTS");
        if (path && *path) return true;
#endif
        const char *m = getenv("SLIP_VISION_MODEL");
        return m && !strcmp(m, model) && pipe("SLIP_VISION_WRITE") && pipe("SLIP_VISION_READ");
#else
        return false;
#endif
    }
    bool prepare(const JVal &messages, std::vector<int> &ids, bool qwen, bool slots_ok, std::string &err) {
        std::vector<const std::string *> urls;
        size_t total = 0;
        for (const auto &msg : messages.a) {
            const auto *c = msg.get("content");
            if (!c || c->t != JVal::Arr) continue;
            for (const auto &part : c->a) {
                const auto *type = part.get("type");
                if (!type || (type->s != "image_url" && type->s != "image")) continue;
                if (!slots_ok || !enabled(qwen ? "q4" : "m5")) {
                    err = "Images require a configured vision encoder and a supported slot count"; return false;
                }
                const auto *role = msg.get("role"), *url = part.get("image_url");
                if (url && url->t == JVal::Obj) url = url->get("url");
                if (!role || role->s != "user" || !url || url->t != JVal::Str || url->s.compare(0, 11, "data:image/")) {
                    err = "Use an inline image_url data URI in a user message"; return false;
                }
                total += url->s.size();
                if (urls.size() >= 4 || url->s.size() > 5592500 || total > 16777500) {
                    err = "Limit: four images, 4 MiB each and 12 MiB total"; return false;
                }
                urls.push_back(&url->s);
            }
        }
        if (urls.empty()) return true;
#ifdef SLIPSTREAM_VISION
        const int pad = qwen ? 248056 : 10, dim = qwen ? 2048 : 3072;
        if ((size_t)std::count(ids.begin(), ids.end(), pad) != urls.size()) {
            err = "Image token count mismatch"; return false;
        }
        std::vector<int> out;
        for (int id : ids) {
            if (id != pad) { out.push_back(id); continue; }
            const auto &uri = *urls[grids.size()];
            uint32_t len = (uint32_t)uri.size(), header[2] = {};
            err = "Local image encoder unavailable";
            const int offset = (int)(rows.size()/dim);
#ifdef SLIPSTREAM_NATIVE_VISION
            const char *path = getenv("SLIP_VISION_WEIGHTS");
            if (path && *path) {
                if (!native_image(path, qwen, uri, header, rows)) {
                    err = "Invalid image or native encoder failure. Check the server log."; return false;
                }
            } else
#endif
            {
                if (!transfer(&len, sizeof len, true) || !transfer((void *)uri.data(), len, true) ||
                    !transfer(header, sizeof header, false)) return false;
                if (!header[0] || header[0] > 1024 || !header[1] || header[1] > 1024 || header[0]*header[1] > 1024) {
                    err = "Invalid image or encoder failure. Use a single-frame PNG, JPEG or WebP."; return false;
                }
                const int h = (int)header[0], w = (int)header[1];
                rows.resize(rows.size() + h*w*dim);
                if (!transfer(rows.data() + (size_t)offset*dim, (size_t)h*w*dim*sizeof(float), false)) return false;
            }
            const int h = (int)header[0], w = (int)header[1];
            if (offset + h*w > (qwen ? 4096 : 1024)) { err = "Too many image tokens. Use smaller images."; return false; }
            grids.push_back({(int)out.size(), h, w, offset});
            for (int y = 0; y < h; ++y) {
                out.insert(out.end(), w, pad);
                if (!qwen) out.push_back(y+1 == h ? 13 : 12);
            }
        }
        ids.swap(out);
        err.clear();
        return true;
#else
        return false;
#endif
    }
};
