# Row2 loader: releasegranskning och defensiv validering

Bas `daaa141`. Ingen ny filrepresentation, viktkopia eller ändring
av row2-index, workerantal, cachebudget, eller beräkningskärnor.
Den ordinarie native-laddarens giltiga v1 pack- och fallbackvägar
behålls. Row2 förblir explicit compile-time/runtime opt-in.

## Felvägar

- Saknad `m5.bin`, för liten/ofärdig pack och storlek som avviker
  från header avvisas innan metadata derefereras. Tidigare addition
  `o_exp + n_exp*64` kunde slå runt uint64 och gå förbi kontrollen.
  Samma problem fanns i de andra sektionerna samt tensorblobbar.
  Gemensam boundsvalidering för v1 använder subtraktion, kontrollerar
  dokumenterad 4096-justering, ordnade icke-överlappande regioner,
  metadata/datagräns, recordlängd och dimensionsproduktens overflow.
  Ogiltigt shardindex avvisas vid ERec-tolkning innan någon worker
  indexerar shardvektorn. Native fallback-kopiering kontrollerar
  även råfilens headergräns och undviker offset+bytes-overflow.
- En in-range ändring av en ERec-offset kan annars peka ut fel
  innehåll trots korrekta storlekar. Row2 jämför packens befintliga
  plan-fingerprint (SHA256 av packerns fem metadataområden, utan
  padding och med tensor-CRC-fält nollställda) före tolkning. Detta
  fångar ofrivilliga ändringar även om det nya offsetet har giltigt
  intervall. Det är integritetskontroll inom packformatet, inte
  signaturverifiering mot en betrodd extern nyckel. Det läser inga
  modellpayloadbyte.
- Saknad release-shard, avvikande shardlessize/header-hash och
  rådel som ligger före headern, har fel längd eller löper utanför
  mappningen avvisas redan i seriell ERec-enumeration. Samtliga
  aktiva experters metadata räknas upp före parallel prefixscan.
  Shardmapping och hashkontroll sker därför utan samtidiga writers.
  Packformatet verifierar releasefilens storlek och header, inte
  hela expertpayloadens checksumma.
- Prefixscan och efterföljande expert-fill använder gemensam
  join-hantering: misslyckad workerstart, kastat C++-undantag eller
  explicit worker-fel markerar misslyckande. Redan startade workers
  joinas, inklusive de som redan delvis fyllt disjunkta slots.
  Ingen table-publicering efter misslyckad fill. Prefixens
  deterministiska ordning och exception-indexgräns är oförändrade.
- Row2 stoppar på otillräcklig/avstängd expertcache eller misslyckad
  sammanhängande allokering före per-layer-fallback. Fallback-
  CUDA-allokeringen kompileras inte i resident-byggets cachegren.
  Misslyckad mapped pinned allokering eller device-pointer-lookup
  stoppar utan vanlig pinned- eller raw mmap-laddning. Tidigare
  allokerade resurser ägs av processen som avslutas. Native
  fallback kvarstår med oförändrad layout.
- Roundtrip/mapped-bytecheck, exception table-copy och readyness-
  spärrar gäller även efter patchen. Inget misslyckande kan
  fortsätta till `[serve] ready` med blandat native/row2-format.
  Row2 plan/ready-loggar och prefixscan-logg behåller exakt format
  som tidigare ABBA-audit förväntar sig.

## CPU-verifiering

Kört med MSVC C++17 /EHsc /O2 /W4:

```powershell
cl /std:c++17 /EHsc /O2 /W4 /Fe:m5_pack_read_test.exe bench\m5_pack_read_test.cpp
.\m5_pack_read_test.exe
cl /std:c++17 /EHsc /O2 /W4 /Fe:m5_row2_prepare_test.exe bench\m5_row2_prepare_test.cpp
.\m5_row2_prepare_test.exe
cl /std:c++17 /EHsc /O2 /W4 /Fe:m5_row2_resident_test.exe bench\m5_row2_resident_test.cpp
.\m5_row2_resident_test.exe
```

Syntetisk giltig v1-filavbild och trasiga varianter (trunkerad
ERec, manipulerad headerstorlek, uint64-wrap, överlappande sektion,
fel alignment, fel datagräns/recordlängd och produkt-overflow)
passerade. Fingerprint-input ändras om en in-range ERec-offset
ändras, förblir densamma om endast ett tensor-CRC-fält ändras.
Worker-testet täcker framgång, explicit false, kastat worker-
undantag och deterministiskt simulerat launch-undantag efter tre
startade workers, som alla joinas. Prefix-testet verifierade 193
matriser, 1876 escape-rader, 12 deterministiska 1/2/4/8-worker-
rundresor samt overflow- och callback-fel. Resident syntetiska
sentinel, disjunkta intervall, index65535/reject och padding exakta.

Det faktiska packhuvudets integritetskontroll dubbelkontrollerades
också separat med Python genom endast 1 145 405 lästa metadata-byte
(inklusive header), fem sektioners SHA256 matchade packens header.
Förslagen testades utan modellpayloadläsning, nvcc, GPU eller
tjänststart. En central CUDA-kompilering och normal valid-pack-
smoketest återstår; faktisk CUDA-/OS-allokeringsinjektion är
inte testad i CPU-miljön.
