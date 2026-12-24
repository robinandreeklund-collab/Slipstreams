# RC2 source-pack working-set experiment

Build the RC2 row2 server with the existing staging recipe. Set `M5_PACK_TRIM_UPLOADS=1` for the B arm and leave it off for A. Use the same binary and expert slot count within each ABBA series. The startup log should show `m5: pack-trim ranges=184 bytes=7273832448 errors=0` with MTP on for the qualified release. Compare the Windows process working-set high-water, private commit, minimum available RAM, listener time, TTFT and exact output across the short and 32368-token fixtures.

## Where the memory goes

The local release's v1 pack occupies 8,897,626,112 bytes (8.287 GiB). The loader copies 7,284,382,588 bytes to CUDA with MTP enabled and retains the original read-only file view. The resident source pages and uploaded device tensors can coexist through the whole lease. The trim covers 7,273,832,448 bytes (6.774 GiB) across 184 page ranges on the released pack.

The embedding is 1,610,612,736 bytes (1.500 GiB) and is read from the file view during token lookup. The live router biases total 59,392 bytes. The trim conservatively retains every F32 record, including the biases, and the BF16 token embedding. The range planner shares the existing upload exclusions for the embedding and disabled MTP. It merges adjacent trim pages without crossing a retained record. The call runs after the packed CPU data readers and H2D uploads, before expert pinning. [Microsoft VirtualUnlock behavior](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualunlock)

Both 2,349 and 6,815 GPU cache slots leave the same 47,559,213,056 bytes (44.293 GiB) of packed experts pinned. The current cache can refill or evict any slot, including lending banks to prefill. Dropping the pinned copy of an expert currently on the GPU would require a new eviction source and prefill loan semantics. The four raw release shards span 58.944 GiB of file views, and the row2 code already trims the ranges it reads after counting and packing. Their virtual length is not a resident duplicate. The CPU exception staging table is 1,142,784 bytes and is released at publish.

The full-budget tester showed 13.265 GiB greater peak private commit than the 16 GiB run, close to the 13.322 GiB increase in the device-cache allocation alone. The code creates the same pinned CPU payload in both. The measured difference is consistent with device allocation accounting under Windows, with WDDM's exact attribution unverified. Trimming read-only pack pages addresses physical working set. Private commit may remain unchanged.

## CPU verification

From an x64 Visual Studio developer shell, build and run the test below. Supply a new temporary filename for the file-backed mapping. The test removes it on close.

```powershell
cl /nologo /W4 /WX /EHsc /std:c++17 /O2 bench/m5_pack_trim_test.cpp psapi.lib
./m5_pack_trim_test.exe ./m5-pack-trim-test.bin
```

The test confirms exact range boundaries around retained embedding, F32 and optional MTP records. It verifies with `QueryWorkingSetEx` that Windows removed 2,048 selected read-only pages and retained all 2,048 embedding pages. A second read checks that the original bytes still match. Working-set and startup impact on the full server require guarded measurement.
