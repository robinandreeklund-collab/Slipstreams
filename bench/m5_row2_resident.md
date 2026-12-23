# M5 resident row2, isolerat opt-in-bygge

Bas 175d409. Källkodsvarianten kräver både kompilatorflaggan
`-DM5_ROW2_RESIDENT` och processmiljön `M5_ROW2_RESIDENT=1`.
Flaggan gäller endast `engine/serve_m5.cu` och `engine/m5.cu`;
standalone-probes med andra råa expertdata kan inte råka använda
produktionsformatet. Den vanliga byggvarianten behåller native
expertstride och native skalåtkomst. En native byggvariant med
`M5_ROW2_RESIDENT=1` nekas.

## Layout och laddning

Rå ERec-validering använder alltid oförändrade 1 572 864, 98 304,
1 572 864, 98 304 B per del. Filoffset måste ligga efter autentiserad
shardheader och inom shardens storlek (kontroll med subtraktion så
`offset+size` inte kan slå runt). Packens shard-CRC/SHA256 verifieras
via befintliga `shard()`. Det komprimerade lagringssteget använder
separat e1s/e2s = 28 672 B och eBYTES = 3 203 072 B. Råa koder
är orörda, skalorna avkodas exakt, W2 har 3 328 nollpaddade byte
för lika stora expertplan. Offset för W1 code/scale, W2 code/scale
är 0, 1 572 864, 1 601 536, 3 174 400. Hela platsen är 16/256-byte
justerad.

I `setup()` före cachebudgeten läses endast skalplanen från original-
mappning. Expertlagrens ERec-intervall valideras för dubbletter och
alla råa delars metadata kontrolleras. Det tilldelas deterministiska,
disjunkta uint16-indexintervall per matrisskalplan. Ingen kopierad
native viktmatris byggs. Prefixplanen använder ~464 KiB och den
exakta råtabellen ~1,09 MiB för hela 29-lagers modellen.
GPU-tabellen allokeras före cachegränsens fri-byte-query.

De befintliga åtta loader-trådarna skriver koder direkt från
release-mappning till de befintliga kompakta pinned hostplatserna.
Skalorna skrivs direkt till rätt del av sitt pinned slot, med
kontrollerat indexintervall i en förallokerad global tabell. Endast
trådens egna undantagsrader skrivs/läses. Räkning och validering
hindrar indexöverskridande före skrivning. Både byteaccessorn för
decode och wordaccessorn för wide verifierar varje råskalbyte när
platsen är packad. Först efter alla workers och täckningskontroll
kopieras den lilla globala tabellen till kortet. Värdtabell och
prefixplan frigörs. `g_row2_exceptions` är en immutable device
constant-pointer som publiceras en gång före cacheplacering,
warmup och CUDA graph capture. Inga modellfiler skrivs.

Förväntade loggrader med MTP:

```
m5: row2-plan experts=14848 native_slot=3342336 packed_slot=3203072 exceptions=8928 table_bytes=1142784
m5: row2-ready experts=14848 matrices=29696 verified_scale_bytes=2919235584 exceptions=8928 slot=3203072
```

Om MTP är av verifieras endast faktiskt använda expertlager.
Observerat cacheantal beror på aktuell GPU-budget, med oförändrad
fysisk expertgräns kan 1769 bli 1827. `fetch-stats`, Feeder,
loan/refill, split-plane, expert `ExpertAt`-adresser och cacheplatsens
GPU-kopiering använder samma nya compile-time storage-stegring.
Det går inte att blanda native och row2 i cacheplatsen eller under
löpande request. Olika binärer kan använda originalpacken.

## Reader-audit och spärrar

Alla tio direkta expert-scale-läsarställen i `k_exp1/2`, `k_exp1b/2b`,
`k_exp1g/2g`, `k_exp1s/2s`, `k_exp1t/2t` använder gemensam
`expert_scale_row`. I native-bygget returneras exakt originalets
skalrad-pekare, även för andra dimensionsbyggen. I row2-bygget används
radens bas och packed delta eller global råtabell. W2:s kod- och
skaloffset följer storage-stride. Wide `k_prod<P_FP4>` och `k_prod4`
hämtar exakt samma E8M0-ord som tidigare genom row2-accessorn.
Generella `Lin`-kernlars råa skalor är separata dense-tensorer och
ändras inte. Wide FP8/I16/BF16 vägar behåller rå scale-läsning.

För första residentprovet krävs mapped, pinned experter med card
placement och sammanhängande cacheallokering större än ett lager.
Nekad mapped/in-memory allokering, raw ERec-fel, för stort exception-
index, mismatch vid CPU-roundtrip, felaktig mapped-bytecheck,
råfilfallback eller otillräcklig cache ger fail closed. Native
fallback för `expert_to_card` har preprocessats bort i row2-bygget.
`--row`, `--no-lock`, `--exp-v2`, `--exp-group`, `--exp-tile`,
`--share-experts` och `M5_PROD4` nekas i denna första variant. De
alternativa scale readers har konverterats även om deras GPU-paritet
inte är verifierad. Ready-spärrar i default decode och wide förhindrar
att den nya skalrepresentationen konsumeras före publicering.

## CPU-verifiering

```powershell
cl /std:c++17 /EHsc /O2 /W4 /Fe:row2_resident_test.exe bench\m5_row2_resident_test.cpp
.\row2_resident_test.exe `
    C:/Users/robin/.cache/inferensmotor/mistral5-nano-packed/m5.bin `
    C:/Users/robin/.cache/inferensmotor/mistral5-nano-release
```

Syntetiska hörnfall verifierar samtliga radbaser 0..255, båda
radbreddarna, disjunkta workerintervall, plane-padding, index 65535,
full tabell med normal rad utan raw-pointer, felaktiga raw ERec-
offsets/längder, out-of-range och felaktigt in-range slice-index,
och utebliven mutation vid för liten destination/fel count.
Verkliga CPU-testet läser originalpackens metadata och samtliga
29 696 skalmatriser, utan att läsa kodplanen eller skriva viktfiler.
Råskalor räknas först, deterministiska prefix i packordning, sedan
samma direkta writer och verifierare som produktionsloadern.
Resultat 2 919 235 584 skalbyte exakt, 8 928 globala raw-rader.
Båda testdelarna passerade på MSVC CPU. GPU/kompilering och verklig
E2E-paritet i huvudagentens kö återstår.
