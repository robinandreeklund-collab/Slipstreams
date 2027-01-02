// How much of this process's GPU memory Windows keeps on the card, and how much it has put in system memory.
//
// Under WDDM an allocation that does not fit does not fail: part of it is backed by system memory, and every step that
// touches it is many times slower. Three readings were tried on an 8 GB card, allocating past its end in 512 MiB steps
// and timing a write over all of it (a spill drops it from 417 to 134 GB/s):
//   cudaMemGetInfo                     0 MB free from 6.7 GB on, 1 GB before the spill: it counts against a budget
//                                      Windows moves around (6.4 to 7.1 GB), not against the card
//   DXGI QueryVideoMemoryInfo          never shows it: the overflow is still counted as local, 8.8 GB on an 8 GB card
//   the "GPU Process Memory" counters  Shared Usage rises by exactly the overflow, at the step where the speed drops
// So this reads the third, for this process and the adapter CUDA uses. The first call takes about 0.2 s.
//
// pdh.dll is loaded by hand, so nothing is added to the build line. Elsewhere than Windows, and whenever the counter
// is missing, gpu_process_memory() returns false and the caller falls back on what CUDA says.
#pragma once
#include <cstddef>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <cstdio>
#include <cstring>
#include <vector>
// luid: cudaDeviceProp::luid, the adapter's name in the counter's instances (pid_<id>_luid_0x<high>_0x<low>_phys_<n>).
static bool gpu_process_memory(const char *luid, size_t *on_card, size_t *in_system) {
    const HMODULE dll = LoadLibraryExA("pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) return false;
#define PDH_FN(f) const auto p##f = (decltype(&f))GetProcAddress(dll, #f)
    PDH_FN(PdhOpenQueryW); PDH_FN(PdhAddEnglishCounterW); PDH_FN(PdhCollectQueryData); PDH_FN(PdhGetFormattedCounterArrayW); PDH_FN(PdhCloseQuery);
#undef PDH_FN
    if (!pPdhOpenQueryW || !pPdhAddEnglishCounterW || !pPdhCollectQueryData || !pPdhGetFormattedCounterArrayW || !pPdhCloseQuery) return false;
    LUID id; memcpy(&id, luid, sizeof id);
    PDH_HQUERY q;
    if (pPdhOpenQueryW(nullptr, 0, &q) != ERROR_SUCCESS) return false;
    const wchar_t *names[2] = {L"Dedicated Usage", L"Shared Usage"};   // English names, whatever language Windows is in
    PDH_HCOUNTER c[2]; size_t sum[2] = {0, 0}; bool ok = true;
    for (int i = 0; i < 2 && ok; ++i) {
        wchar_t path[256];
        swprintf(path, 256, L"\\GPU Process Memory(pid_%lu_luid_0x%08lX_0x%08lX_*)\\%ls", GetCurrentProcessId(), (unsigned long)id.HighPart, (unsigned long)id.LowPart, names[i]);
        ok = pPdhAddEnglishCounterW(q, path, 0, &c[i]) == ERROR_SUCCESS;
    }
    ok = ok && pPdhCollectQueryData(q) == ERROR_SUCCESS;
    for (int i = 0; i < 2 && ok; ++i) {
        DWORD bytes = 0, n = 0;
        ok = pPdhGetFormattedCounterArrayW(c[i], PDH_FMT_LARGE, &bytes, &n, nullptr) == (PDH_STATUS)PDH_MORE_DATA && bytes;
        if (!ok) break;
        std::vector<long long> buf(bytes / 8 + 1);
        PDH_FMT_COUNTERVALUE_ITEM_W *it = (PDH_FMT_COUNTERVALUE_ITEM_W *)buf.data();
        ok = pPdhGetFormattedCounterArrayW(c[i], PDH_FMT_LARGE, &bytes, &n, it) == ERROR_SUCCESS && n;
        for (DWORD k = 0; k < n && ok; ++k) {
            const DWORD st = it[k].FmtValue.CStatus;
            ok = st == PDH_CSTATUS_VALID_DATA || st == PDH_CSTATUS_NEW_DATA;
            sum[i] += (size_t)it[k].FmtValue.largeValue;
        }
    }
    pPdhCloseQuery(q);
    if (ok) { *on_card = sum[0]; *in_system = sum[1]; }
    return ok;
}
#else
static bool gpu_process_memory(const char *, size_t *, size_t *) { return false; }
#endif
