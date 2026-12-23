# Row2 prefixscan, separat opt-in

Bas ea5b8d1. Befintliga resident-loadern använder åtta workers för
ompackning och verifiering av de pinned expertplatserna. Men den
föregående `row2_prepare()` går genom alla aktiva skalmatriser seriellt
för att räkna undantag och tilldela råtabellens prefixindex.

Kandidaten använder `M5_ROW2_PREPARE_PAR=1` med samma resident-build
(`-DM5_ROW2_RESIDENT`, `M5_ROW2_RESIDENT=1`). Native build nekas vid
aktivering. Med flaggan av körs originalets seriella count/prefix-väg.
Ingen ny viktrepresentation, lagringsfil eller cachebytekostnad.

Huvudtråden enumererar originalets aktiva lager, experter och plan
(W1/W2) och validerar ERec mot de autentiserade shard-mappningarna.
Kontrollen av dubbletter och överlappande expertintervall behålls.
Jobben innehåller bara råpekare, radmått och count/prefix; de kopierar
inte viktdata. Alla shard-mappar är klara innan workers startar, så
workers muterar inte `Shard::open` eller gör egna lazy mappingar.
Upp till åtta CPU-trådar räknar varje jobbs scale exception count och
frigör källsidor på samma sätt som tidigare `VirtualUnlock`. Varje
worker skriver bara sitt eget jobbs count. Den globala prefixsummeringen
görs först när samtliga workers är joinade, i ursprunglig expert-/plan-
ordning. Prefix och råtabellens innehåll blir därmed identiska oavsett
på vilken tråd eller i vilken ordning count-jobben blir klara.
Överskridande av 65536 råtabellrader nekas före prefixassignering;
ogiltigt jobb eller thread-launch-fel nekas före cacheallokering.
Den befintliga direct pack-writern verifierar samtliga skalbyte/ord
som tidigare. Row2-device-tabellen allokeras alltjämt före resident
cachebudgeten och dess device-symbol ändras aldrig under graphs.

Vid full release med 14 848 experter tillkommer 29 696 små jobb
(32 byte/job på x64) och 14 848 pekare för ursprunglig planordning,
sammanlagt 1 069 056 B (~1,02 MiB) temporär hostmetadata, som frigörs
när row2_prepare returnerar. Ingen extra GPU-payload, ingen extra
viktscan och ingen temporär modellkopia. Worker-stacks tillkommer
som vanlig CPU-trådkostnad. Den parallella filåtkomsten kan bero på
OS-filcache och hosttryck; mät såväl kall som varm start.

## Isolerad mätning

Sätt `M5_ROW2_PREPARE_TRACE=1` i båda armarna, `M5_ROW2_PREPARE_PAR=0`
respektive `1`. Ny marker före befintlig `row2-plan`:

```
m5: row2-prefix-scan workers=8 matrices=29696 exceptions=8928 enumerate_ms=... post_enumerate_ms=... total_ms=...
```

`total_ms` omfattar ERec/shardvalidering, count, prefix och page
release, men inte allokering av host/device exceptionstabell. I
seriell arm görs allt count-arbete under `enumerate_ms`; i parallell
arm ligger count + join/prefix i `post_enumerate_ms`. Jämför först
`total_ms` i samma processmodell/slotbudget, därefter `[serve] ready in`
och befintligt `page-locked ... in` separat. Den senare mäter loader-
workers, inte prefixscan. Samma 8928 undantag och full `row2-ready`
matris/byte-täckning krävs i A/B. Befintlig row2-plan/ready-logg ändras
inte, så r2a-auditen kan fortsätta kontrollera paritet och fysisk budget.

## CPU syntetiskt test

```powershell
cl /std:c++17 /EHsc /O2 /W4 /Fe:row2_prepare_test.exe bench\m5_row2_prepare_test.cpp
.\row2_prepare_test.exe
cl /std:c++17 /EHsc /O2 /W4 /Fe:row2_resident_test.exe bench\m5_row2_resident_test.cpp
.\row2_resident_test.exe
```

193 olika syntetiska 24/128-skalmatriser med 1876 escape-rader.
Tolv repetitioner för 1/2/4/8 workers jämförde exakt count, prefix,
kompakt planarbyte och globaltabell mot seriell count, med yield
för varierande completion order. Kontrollerar callbacktäckning och
att samtliga råbyte round-trip via samma writer. En full tabell med
65536 rader inklusive index 65535 och ytterligare normal rad tillåts;
65537:e escape nekas före tilldelning av prefix. Ogiltig pekare,
workerantal och callbackfel nekas. Befintligt syntetiskt resident-
sentinel/offset/slice-test passerade också. Inga modellfiler öppnades,
ingen GPU/nvcc kördes. Denna kandidat har ännu inga mätta load-tider.
