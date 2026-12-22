# Slipstream Mistral 5 Nano – från fråga till synligt svar

21 december 2026 · Lokal körning · En GPU · En HTTP-plats · Temperatur 0 · Seed 421 · Låg resonemangsnivå

## Två VRAM-budgetar för Mistral

Kör från den isolerade arbetskopian med en aktuell server kompilerad med stöd för M5_FIT_PIECES.

~~~powershell
./bench/m5_e2e_run.ps1 -Mode vram -Binary bench/results/codex-compact/serve.exe
~~~

Testet kör full budget, begränsad budget, begränsad budget och full budget. Varje server får en uppvärmning och fyra mätningar. Andra gången körs de fyra i omvänd ordning. Vi använder en ström, adaptiv MTP, temperatur 0, samma startsituation för expertval och 32 800 tokens kontext utan promptcache. De tre korta frågorna genererar 512 token och den med 32 368 token genererar 64. Jämför varje ny version mot samma budget. Använd samma minnesinställningar även vid riktade A/B-test. Isolerade kärntester utan expertcache behöver bara köras en gång.

Hela kortets budget är 31 300 respektive 16 384 MiB. ENGINE_MEMFLOOR räknas om från kortets totalminne och lämnar 1 152 MiB inom budgeten för senare allokeringar. Den verkliga expertcachen varierar med ledigt minne. Övervakaren avbryter vid uppmätt överskridande. Stickprov med cirka 250 ms mellan mätkommandon kan missa korta toppar. Detta är ett test på 5090, utan fysisk begränsning av RAM, PCIe eller GPU-kapacitet.

M5_FIT_PIECES=1 låter långläsningen försöka med mindre delar om expertcachen inte kan låna ut tillräckligt med arbetsminne. 16 GB-profilen fick ingen första data inom 120 sekunder för 32k i det första försöket. Vid omtestet höjdes även M5_SELECT_MAX från 4 096 till 8 192 för att tillåta enkelbuffring för större delar. Vid den ursprungliga mätningen använde båda profilerna samma inställningar. 16 GB-profilen använde fyra delar vid 32k. Inga standardvärden för servern ändrades.

[Verifierade anrop](measurements/m5-2026-12-21/codex-vram/verified.json) visar två körningar per mätpunkt. Tabellen visar medelvärden. Hastighet är genererade token/s, första data och hela svarstiden anges i ms.

| Fall | Full hastighet | Första | Totalt | 16 GB hastighet | Första | Totalt |
|---|---:|---:|---:|---:|---:|---:|
| conv | 172.9 | 165.5 | 3117.5 | 100.0 | 398.2 | 5487.2 |
| prose | 178.7 | 166.5 | 3013.3 | 109.0 | 255.7 | 4926.6 |
| struct | 208.1 | 452.6 | 2897.3 | 105.5 | 768.1 | 5591.3 |
| 32k | 104.8 | 1881.3 | 2482.6 | 73.0 | 3661.2 | 4524.3 |

## Färre promptdelar med begränsat grafikminne

Med M5_FIT_PIECES=2 prövar motorn först hela frågan och därefter två och tre jämna delar om hela frågan inte får plats. Den gamla sökningen med halverad storlek finns kvar som reserv. Delgränser följer grupper om åtta token. Testprofilen för 16 GB använder nu läge 2 och M5_SELECT_MAX=16384. Full profil behåller läge 1 och 8192. Serverns grundinställningar är oförändrade.

[Parat försök](measurements/m5-2026-12-21/codex-piece-ab/paired.txt) med 32 368 token och 64 genererade token. Samma process inom varje budget. 0 betyder referens, 1 kandidat. Körordning 0101101001 vid full budget och 1010010110 vid 16 GB. De två första anropen per process värmer upp. Alla 20 anrop matchade för indata, text, tokenantal, utdata-ID, första logitvärden och avslut. Tider i ms och hastighet i genererade token/s. Räknaren summerar expertbyte som skickas till kopieringskön under promptinläsningen. Den räknar samma expert i samma lager efter första överföringen inom frågan som upprepning. Den mäter inte fysisk busstrafik eller generering.

- Vid 16 GB minskade tiden till första data från 3 644 till 2 997 ms och hela svaret från 4 511 till 3 856 ms. Tre delar vann alla fyra par. Expertdata sjönk från 154,38 till 119,17 GB, varav upprepade överföringar från 112,94 till 77,36 GB. Hastighet 72,7 till 73,4 token/s. Topp 15 881 MiB och expertcache 7,17 GB.
- Vid full budget använde båda en del med 32,79 GB expertdata. Första data tog 1 894 respektive 1 884 ms och hastigheten var 117,6 respektive 116,4 token/s. Topp 30 586 MiB och expertcache 22,78 GB. Skillnaden visar variation med samma beräkningsväg.

[Standardtest med den nya binären](measurements/m5-2026-12-21/codex-piece-ab/verified.json). Alla 20 signaturer matchade även den föregående versionen. Vid 16 GB valde båda körningarna 10 792, 10 792 och 10 784 positioner. Medelvärden för 32k och två anrop per profil följer nedan. Mätningarna gjordes i separata körningar. Använd det parade försöket ovan för slutsatser om effekten.

| Budget | Första data i ms | Hela svaret i ms | Token/s | Topp MiB | Expertcache GB |
|---|---:|---:|---:|---:|---:|
| Full | 1881,8 | 2482,3 | 104,9 | 30777 | 22,68–22,78 |
| 16 GB | 3014,1 | 3882,7 | 72,5 | 15882 | 7,17 |

## Återanvändning av arbetsminne

M5_COMPACT_SCRATCH=1 aktiveras i båda testprofilerna. Serverns standard är av. Expertresultatet yx använder u, x, xh och sh efter deras sista läsning. Gather läser klart resultatet före nästa skrivning i u. I sparse attention följer xf, ids och o8 med skalor på varandra. Värden för poäng och attention-utdata använder samma utrymme i olika steg. Allt detta arbete måste fortsätta i ordning på samma CUDA-ström. Ändringen gäller Mistrals arbetsbuffertar. Qwen4:s expertkärna delar uppackade vikter mellan flera jobb och har en annan minneslayout.

[Parat test](measurements/m5-2026-12-21/codex-compact-ab/paired.txt) enligt samma protokoll som ovan, med tre delar som referens vid 16 GB. 20/20 anrop matchade. Vid 16 184 positioner minskade arbetsminnet från 2 367 369 216 till 1 913 581 568 byte. Med 2 146 expertplatser och 1 024 i reserv kunde den kompakta varianten därför låna plats för två delar utan att ändra reserven. Överförd expertdata vid 16 GB sjönk från 119,14 till 81,86 GB varav upprepade överföringar från 77,35 till 39,74 GB.

| Budget | Första data i ms | Hela svaret i ms | Token/s | Topp MiB | Expertcache GB |
|---|---:|---:|---:|---:|---:|
| Full | 1877 → 1869 | 2417 → 2386 | 116,7 → 121,9 | 30769 | 22,78 |
| 16 GB | 3006 → 2316 | 3868 → 3184 | 73,1 → 72,6 | 15888 | 7,17 |

Alla fyra paren vid 16 GB hade kortare tid till första data. Vid full budget kördes samma prompt i en del med båda alternativen. Variation i cacheinnehåll kan påverka genereringen.

[Standardtest med kompakt arbetsminne](measurements/m5-2026-12-21/codex-compact-ab/verified.json). Alla 20 signaturer matchade föregående version. Vid 16 GB användes två delar om 16 184 token i båda körordningarna. Den isolerade förbättringen i generering vid full budget upprepades inte i standardtestet. Två mätningar per fall ger begränsat underlag.

| Budget | 32k första data i ms | Hela svaret i ms | Token/s vid 32k | Topp MiB | Expertcache GB |
|---|---:|---:|---:|---:|---:|
| Full | 1882,2 | 2491,4 | 103,5 | 30597 | 22,78 |
| 16 GB | 2335,0 | 3207,3 | 72,2 | 15807 | 7,08–7,17 |

## Beslut

1. Prioritera inläsningen av nya frågor mellan 128 och 383 token. En okänd sekvens på 256 token tog i genomsnitt 937 ms att läsa med 21 GB expertcache. Hela vägen till första strömdata tog 957 ms. En omedelbar upprepning tog 18 ms, varav motorns läsning tog 0,51 ms. Mät nästa gång samma prefix vid 128, 192, 256, 320, 383 och 384 token, inklusive redigeringar. Profilera den korta läsvägen skilt från genereringen. Tidigare försök att sänka gränsen direkt ändrade svar eller kontrollvärden i flera fall (codex-shortwide). Behåll gränsen tills exakthet är verifierad.
2. Använd 21 GB som kandidat i nästa försök, behåll ordinarie standardvärden. Hela den uppvärmda sviten tog 16,236 respektive 15,559 sekunder. Båda testordningarna gynnade 21 GB, med 5,78 respektive 2,52 procent. Längsta kontrollen på 32 368 token försämrades med ungefär 27 ms totalt. Mät fler arbetslaster och bakgrundslaster före ett standardbyte.
3. Separera väntan på modellens första riktiga svar från strömstart. Testa optimeringar av huvudmodellens verifiering med samma genererade token. Jämför ändrade resonemangsnivåer och val av modell i en separat kvalitetsutvärdering. De ändrar uppgiften som mäts.
4. Behåll återanvändning av HTTP-anslutningar i klienter som stöder det. Prioritera inte ombyggnad av användargränssnittet för att åtgärda sekunder av modellväntan. Behåll separat kötest för fler klienter.

## Försök och resultat

Kapacitetstestet kördes i ordningen 20, 21, 21, 20 GB med ny server för varje del. 5 974 respektive 6 264 expertplatser. Motorn använde adaptiv MTP och kopiering, fasta historiska expertvikter, tidig routing, selektiv hämtning till 4 096 positioner och två kontrollpunkter. Alla 52 anrop matchade per testfall på indata, första logitkontroll, genererade token-ID, svarstext, resonemang, verktygsinnehåll, antal och stopporsak. 24 chatt- eller verktygssvar blev färdiga. 28 råa kontroller stannade avsiktligt efter 96 token. Verktyget var syntetiskt och anropet exekverades aldrig. Inga modelltexter sparas i mätfilerna.

| Fall | 20 GB totalt ms | 21 GB totalt ms | 21 GB första data ms | 21 GB första innehåll eller verktyg ms |
|---|---:|---:|---:|---:|
| Svensk fråga | 1384 | 1308 | 159 | 1048 |
| Kod | 2642 | 2589 | 210 | 1757 |
| Följdfråga | 950 | 922 | 266 | 865 |
| JSON | 482 | 412 | 139 | 353 |
| Verktyg | 450 | 422 | 334 | 384 |
| Ny 256 | 1743 | 1540 | 957 | 957 |
| Upprepning | 518 | 465 | 18 | 18 |
| Fortsättning av prefix | 755 | 722 | 146 | 146 |
| Redigering | 1225 | 1176 | 602 | 602 |
| 2 960 | 1366 | 1292 | 551 | 551 |
| 11 760 | 1679 | 1645 | 806 | 806 |
| 32 368 | 3041 | 3068 | 2114 | 2114 |

Medel per fall över två serverstarter per konfiguration. Första anropet redovisas separat som cold i CSV och ingår inte i totalsumman. Start inklusive kontroll av webbfiler tog cirka 14,1 s. Högsta samplade GPU-minne i kapacitetstestet var 29 250 MiB. Temperatur, effekt, klockor, GPU-utnyttjande och minne samplades ungefär en gång per sekund. De ger bakgrund till körningen och kan inte användas för att tidsätta enskilda kärnor.

Kontroll av mätpåverkan kördes utan, med, med och utan extra diagnostik vid 21 GB. 52 anrop i sviten och 76 kontroller av anslutning, cache och kö. Skillnaden i uppvärmd totaltid var -0,34 procent och bytte tecken mellan ordningarna. Vid 32 nya och 32 återanvända anslutningar var medianen till första data 15,405 respektive 1,519 ms vid full cacheträff och 12 genererade token. Två samtidiga anrop till en plats visade 24,9 och 48,9 ms kö för den senare begäran i de två spårade försöken. Detta är inte ett kapacitetstest av två GPU-platser.

Chrome kördes lokalt med tillfällig profil, utan GPU-rendering. Åtta tester använde det riktiga formuläret och en separat kopia av gränssnittet med mätpunkter. Svarets sparade text, strömmad text och resonemangets kontrollvärde matchade HTTP-referensen. Median från klick till första svarstext i sidans DOM var 1,149 s på svenska och 1,702 s för kod. Från första innehåll till DOM tog det 14,9 ms i median, till andra bildrutans callback 45,75 ms. Det senare är en approximation. Fysisk skärm, mobilanslutning och användarens normala webbläsarprofil ingår inte.

En fristående kontroll med ett fast utkast (codex-residency1, 72 anrop) mätte 7,30 procent färre logiska expertbyte per genererad token och 1,74 procent kortare totaltid. Det är en annan arbetslast än den adaptiva sviten. Tidigare Nsight-spår av enstaka varv finns i [profileringsrapporten](m5_profiling.md). De är inte kopplade till samma anrops-ID som dessa HTTP-mätningar. De räcker inte för att avgöra om RAM, PCIe eller GPU är den generella gränsen.

## Upprepa och granska

Från den separata utvecklingskopian, med ett serverbygge som innehåller mätpunkterna. Skriptet hämtar GPU-låset, kräver under 2 700 MiB vid start, använder port 8298 och avbryter sin egen server över 31 300 MiB. Varje körning får en ny katalog. Använd -Binary för att ange ett nytt bygge och -Reference för att ange den matchande kapacitetsmappen vid webbläsartest.

    ./bench/m5_e2e_run.ps1 -Mode capacity
    ./bench/m5_e2e_run.ps1 -Mode overhead
    ./bench/m5_e2e_run.ps1 -Mode browser
    python -I bench/m5_e2e.py bench/results/codex-e2e1 --selftest

[Anrop och mätvärden](measurements/m5-2026-12-21/codex-e2e1/requests.csv) · [Tidslinjer](measurements/m5-2026-12-21/codex-e2e1/timeline.json) · [Mätpåverkan](measurements/m5-2026-12-21/codex-overhead1/summary.txt) · [Chrome](measurements/m5-2026-12-21/codex-ui-e2e1/summary.txt) · [Omkörning i Chrome](measurements/m5-2026-12-21/codex-e2e-browser-20261221-162223/browser.jsonl)

Varje serverstart har en egen serie ID. Nyckeln är körning, del och anrops-ID. Klientens och serverns klockor jämförs som varaktigheter. Nätverkets delsträckor och motorns interna delsträckor överlappar och ska inte summeras med varandra. Percentilerna för token och strömdata beskriver mellanrum inom varje svar. Två upprepningar per konfiguration räcker inte för stabila p95- eller p99-värden på hela användarförfrågningar.

## Kort inläsning med högst 256 i stället för 128 token per grupp

Beslut 2026-12-21 kl. 16.32. Behåll 128 som standard. Kör försöket med följande kommando i utvecklingskopian.

    ./bench/m5_e2e_run.ps1 -Mode width -Binary bench/results/codex-shortbatch1/serve.exe

[Isolerad kontroll](measurements/m5-2026-12-21/codex-shortbatch1/summary.txt) med 20 GB expertcache, ett fast utkast och avstängd konversationscache. Alla 144 anrop matchade på första logitkontroll, utkast inklusive konfidens, svarstext, ID, längd och stopp. Vid 256 token minskade logiska expertöverföringar under läsningen från 24,60 till 16,36 GB och första data från 978 till 820 ms. Vid 320 och 383 token var tidsvinsten 3,17 respektive 2,21 procent. Diagnostik med M5_PROFILE=short och --fetch-stats räknar överföringar före generering separat.

[Helhetstest](measurements/m5-2026-12-21/codex-e2e-width-20261221-162945.txt) med 21 GB expertcache och adaptiv MTP. Alla 52 anrop matchade. För en ny inmatning på 256 token kom första data efter 860 i stället för 959 ms. När samma konversation redigerades fanns ingen kontrollpunkt efter 128 token, vilket gav 0 återanvända token i stället för 128. Första data tog då 1 036 i stället för 611 ms. Hela cachesekvensen tog 10,23 procent längre tid och hela uppvärmda sviten 2,74 procent längre i genomsnitt. Båda ordningarna visade samma riktning. Maximal uppmätt minnesanvändning var 29 419 MiB.

Nästa försök bör behålla gränsen vid 128 och mäta hur många experter som hämtas igen av andra gruppen inom samma inmatning. Verifiera expertidentiteter och överlapp innan någon policy för att behålla vikter ändras.

## Återanvändning av experter inom korta frågor

[Diagnostik](measurements/m5-2026-12-21/codex-reuse1/summary.txt) med 21 GB cache, 6 264 platser, högst 128 positioner per grupp och ett fast utkast. Två serverstarter med samma ordning, tre olika indata, fem längder och en uppvärmning plus en mätning. Alla 60 anrop matchade den tidigare referensen inklusive logit- och utkastkontroller. Kompilera med -DM5_TRACE_REUSE och kör med M5_PROFILE=short och --fetch-stats för maskerna. En bit representerar ett besök i lagret. Summerade hämtningar kontrolleras mot motorns oberoende räknare. Diagnostikbygget ska inte användas som hastighetsreferens.

Båda mätningarna på 256 token gav identiska antal. Av de experter som användes i båda grupperna behövde den andra gruppen hämta 0 av 4 202 för prosa, 279 av 4 139 för dialog och 3 124 av 4 582 för strukturerad text. För strukturerad text motsvarar detta 10,44 GB logiska vikter. Bara 458 av dessa 3 124 hämtades två gånger. Övriga fanns redan i cache när första gruppen använde dem och hade försvunnit före återbesöket. Hela inläsningen över alla tre typer hade endast 3,0 procent dubbla hämtningar. Resultaten gäller de aktuella inmatningarna, deras ordning och cachetillstånd. De är inte en prognos för sparad tid.

Nästa försök bör begränsa förändringen till den andra gruppen. Undersök om tidigare lager som redan slutfört sitt andra besök kan lämna plats före de lager som snart återbesöks. Kontrollera återläsning, första text, generering och efterföljande anrop mot oförändrad policy, även med omvänd frågeordning. Behåll 128-gränsen och kontrollpunkterna.

## Skydd av expertvikter inför andra gruppen

Den valfria flaggan --revisit-experts ger vikter som snart kan användas igen lägre prioritet för utbyte. Endast den andra hela gruppen om 128 token vid en ny kort inläsning berörs. Åldern på varje plats och vikterna ändras inte av prioriteringen. Vid återställt prefix används den ordinarie policyn. Kontrollpunkterna efter 128 och 256 token finns kvar.

    ./bench/m5_e2e_run.ps1 -Mode revisit -Binary bench/results/codex-revisit1/serve.exe

[Isolerad mätning](measurements/m5-2026-12-21/codex-revisit1/summary.txt) med 21 GB cache, ett fast utkast och omvänd frågeordning i andra halvan. Alla 96 anrop matchade på ID, text, logit- och utkastkontroller. För de berörda längderna 256, 320 och 383 sjönk logiska experthämtningar i snitt från 23,67 till 20,83 GB. För strukturerad indata minskade de med 25,55 procent och tid till första data med 12,58 procent. Dialog förbättrades med 0,53 procent, prosa försämrades med 0,24 procent. Ingen tydlig förändring av genereringstiden.

[Helhetstest](measurements/m5-2026-12-21/codex-e2e-revisit-20261221-164213.txt) med adaptiv utkastare. Alla 52 anrop matchade. Vid 256 nya token sjönk tiden till första data från 969 till 848 ms och totaltiden från 1 570 till 1 436 ms. Redigeringen behöll 128 återanvända token. Hela cachesekvensen blev 4,74 procent kortare. Den uppvärmda sviten blev 2,50 procent kortare, men även kontroller före första berörda indata gick snabbare. Tillskriv inte hela skillnaden policyn. Maximal uppmätt minnesanvändning var 29 916 MiB. Behåll valfri tills effekten verifierats på fler oberoende frågor, långa svar och skiftande cachetillstånd.

## Oberoende chattfrågor med längre svar

    ./bench/m5_e2e_run.ps1 -Mode holdout -Binary bench/results/codex-revisit1/serve.exe

[Resultat](measurements/m5-2026-12-21/codex-e2e-holdout-20261221-164616.txt) och [tidslinjer per anrop](measurements/m5-2026-12-21/codex-e2e-holdout-20261221-164616/requests.csv). Fyra serverstarter med omvänd frågeordning i andra halvan, ingen prefixträff, 21 GB cache, adaptiv MTP och 1 536 tokens svarsgräns. Alla 28 anrop matchade referensen inklusive genererade token och logitkontroll. Fem nya frågor per körning aktiverade policyn. Hämtade logiska expertdata under inläsning föll i snitt från 20,11 till 19,49 GB. Första strömdata kom efter 998 respektive 980 ms. Total tid sjönk 2,01 procent. För de fyra berörda frågorna med fullständiga svar sjönk medelväntan på synlig text från 5 465 till 5 367 ms. Python-frågan nådde gränsen utan synlig text i samtliga fyra körningar och ingår bara i total- och strömmåtten.

Även kontrollfrågan på 201 token utan direkt aktivering av policyn blev 2,90 procent snabbare totalt. Kontrollfrågan låg sist vid omvänd ordning och kan då påverkas av tidigare cachetillstånd. Ingen säker generell tidsvinst för längre svar. Behåll valfri. Nästa test bör isolera Python-frågan med högre svarstak och oförändrad prompt samt kontrollera om första 1 536 token matchar den avbrutna genereringen. Högsta samplade GPU-minne 29 647 MiB.

## Pythonfrågan som inte hann ge ett synligt svar

[Resultat](measurements/m5-2026-12-21/codex-prefix1/summary.txt) och [tidslinjer](measurements/m5-2026-12-21/codex-prefix1/results/requests.csv). Samma 325 inmatningstoken, temperatur 0, seed 421 och låg resonemangsnivå. Konversationscache avstängd, 21 GB expertcache. Serverbygget loggar en kontrollsumma efter ett valt antal genererade token när M5_LOGIT_CHECK och M5_PREFIX_CHECK är satta.

    ./bench/m5_e2e_run.ps1 -Mode prefix -Binary bench/results/codex-prefix1/serve.exe -Reference bench/results/codex-e2e-holdout-20261221-164616

Båda körningarna med tak 1 536 avslutades utan synlig text. Med tak 4 096 nådde samma generering naturligt stopp efter 2 302 token med 2 052 synliga tecken. Kontrollsumman för de första 1 536 token matchade det tidigare testet i samtliga fyra körningar. Det fullständiga svaret var identiskt med adaptiv utkastare och med noll utkast. Första innehåll kom efter 11,85 respektive 14,01 sekunder och hela svaret efter 15,10 respektive 18,92 sekunder. En körning per villkor räcker inte för en generell hastighetsjämförelse.

Slutsats för just denna fråga: svarsgränsen var orsaken. Fortsätt skilja på oavslutat resonemang, kapad synlig text och naturligt stopp. Inga ändrade standardgränser eller automatiska omförsök. Jämför samma generering vid större tak före slutsatser om andra arbetslaster.

## Gles softmax med adaptiv MTP och konversationscache

Samma integrerade bygge med och utan `--soft-bits`, 21 GB expertcache, en HTTP-ström, fyra serverstarter i ordningen ABBA. Alla 84 svar matchade på text, resonemang, verktyg, token-ID, stopp och kontrollsumma för initiala logits. Högsta uppmätta minnesanvändning var 29 272 MiB.

    ./bench/m5_e2e_run.ps1 -Mode softbits -Binary bench/results/codex-soft-main/serve.exe
    ./bench/m5_e2e_run.ps1 -Mode longcache -Binary bench/results/codex-soft-main/serve.exe

[52 anrop i ordinarie svit](measurements/m5-2026-12-21/codex-e2e-softbits-20261221-172835.txt) gav 0,98 % lägre sammanlagd svarstid efter uppvärmning. Korta samtal och cachefallen för tillägg och redigering varierade mellan körordningarna. Vid 32 368 token sjönk tiden för 96 genererade token inklusive inläsning från 3 095 till 3 009 ms.

[32 anrop med lång kontext](measurements/m5-2026-12-21/codex-e2e-longcache-20261221-173110.txt) omfattade två inmatningar per start, vardera med tre exakta upprepningar efter första anropet. Alla 24 upprepningar återanvände hela inmatningen. Med 192 genererade token vid 32 368 inmatningstoken sjönk svarstiden för upprepningarna från 1 681 till 1 558 ms, 7,33 % lägre (6,44 och 8,21 % i respektive ordning). Antalet verifieringsomgångar sjönk samtidigt 4,95 %. Testet mäter därmed hela den adaptiva policyn. Vid 11 760 token blev förändringen totalt −1,31 % med olika tecken i de två ordningarna. Ingen säker vinst där. Testet av långa upprepningar gäller identiska frågor. Tillägg och redigering av långa frågor saknar ännu motsvarande verifiering.

Behåll flaggan valbar. Nästa steg är att pröva samma väg med oberoende långa inmatningar och separera ändrat antal verifieringsomgångar från kärnans effekt. Kontrollera även k_amix_li, där alla trådar går igenom hela listan trots att varje delsumma bara använder en av fyra positionsklasser.

## Båda attention-kärnorna med adaptiv MTP

Samma serverbygge jämfördes utan flaggor för attention och med `--soft-bits --mix-group`. En ström, 21 GB expertcache, ABBA och fyra serverstarter per svit. Maximal uppmätt minnesanvändning var 29 275 MiB. Alla 84 anrop i de två godkända sviterna matchade på text, resonemang, verktyg, token-ID, initiala logits och stopp. Även tidigare bygges referenssvar matchade.

    ./bench/m5_e2e_run.ps1 -Mode combined -Binary bench/results/codex-attention-main/serve.exe
    ./bench/m5_e2e_run.ps1 -Mode combinedcache -Binary bench/results/codex-attention-main/serve.exe

[Upprepade långa inmatningar](measurements/m5-2026-12-21/codex-e2e-combinedcache-20261221-174420.txt). 32 anrop, 24 kompletta cacheträffar, 192 genererade token. Vid 11 760 token sjönk svarstiden för träffarna från 1 581 till 1 409 ms (−10,88 %). Vid 32 368 token sjönk den från 1 713 till 1 482 ms (−13,48 %). Båda ordningarna visade samma riktning. Verifieringsomgångarna minskade med cirka 1 %. Endast två unika inmatningar. Upprepning av exakt samma fråga skiljer sig från att förlänga en konversation.

[Ordinarie svit](measurements/m5-2026-12-21/codex-e2e-combined-20261221-174647.txt). 52 anrop. Sammanlagd uppvärmd svarstid sjönk 1,05 %. För 32 368 nya inmatningstoken och 96 genererade token sjönk tiden från 3 063 till 2 994 ms. Första data tog fortfarande 2 110 ms. Vid 11 760 token var totaltiden i princip oförändrad. De långa fallen varierade mellan ordningarna. Nästa prioritet är inläsningen när kontexten är ny.

Körningen 174155 uteslöts eftersom två svenska testfrågor fått fel teckenkodning vid redigering av testskriptet. UTF-8 återställdes och kontrollsummor för de svenska anropen kontrolleras nu automatiskt vid körning och analys. Alla 13 ursprungliga frågors kontrollsummor verifierades före omkörningen.

## Gränsen vid 384 token

[Redigeringar](measurements/m5-2026-12-21/codex-short-edges/summary.txt). Samma binär som för kompakt arbetsminne. En ström, adaptiv MTP, 32 genererade token, M5_PROFILE=short och ENGINE_STAMPS=1. A utan konversationscache, B med repeat, append, prefix, branch och två kontrollpunkter. Full A, 16 A, 16 B, full B. Efter uppvärmning med conv, använd L32:s första ID och n−1 ID från offset 500 + 2500k där n är 128, 192, 256, 320, 383, 384 i ordning och k börjar på noll. Byt sista 32 ID mot 32 från offset +900. Alla 52 anrop matchade per fall för indata, text, tokenantal, utdata-ID, första logitvärden och avslut. Redigeringen vid 383 återanvände 256 token. Första data gick från 1363 till 392 ms vid full budget och 2331 till 965 ms vid 16 GB. En observation per fall. Qwen4:s Keep4 och Mistrals kontrollpunkter återanvänder båda prefix. Mistral kräver också samma följd av gruppstorlekar.

[Gemensamma prefix](measurements/m5-2026-12-21/codex-threshold/summary.txt). Samma inställningar som A. Tre L32-prefix med första ID och fortsättning från offset 500, 5500 och 10500. Mellanserien kördes i omvänd längdordning. 38/38 anrop matchade mellan profilerna vid samma indata. Olika längder har olika indata. Tabellen visar median per längd för tre prefix. input_GB avser logiska experthämtningar vid kort läsning respektive den breda delens köade expertbyte vid lång läsning. Vid 385 ingår inte den sista positionen i den senare räknaren.

| Budget | Första data 383 → 384 ms | Generering token/s | Expertdata GB | Topp MiB | Expertcache GB |
|---|---:|---:|---:|---:|---:|
| Full | 1317 → 255 | 150,3 → 159,9 | 27,86 → 11,18 | 30604 | 22,78 |
| 16 GB | 2401 → 529 | 86,6 → 79,9 | 82,62 → 26,49 | 15907 | 7,17 |

Behåll gränsen eftersom tidigare flytt ändrade resultat. Nästa test gäller en enda avslutande grupp vid 65–127 återstående token. Behåll gränserna efter varje hel grupp om 128 och verifiera exakthet mot samma indata innan tidsjämförelse.

## Sista gruppen vid kort inläsning

Testbinären i batch_width_at behåller bmax=128, hela grupper och kontrollpunkter. Vid 65–127 återstående token och tillräcklig plats används hela resten i ett anrop till step_batch. Från 64 positioner använder denna väg inga CUDA-grafer. Ingen ändring i serverns standard. Samma inställningar som gränstestet ovan. Från L32 använd första ID och n−1 ID från 500 + 1400k, där k är nollbaserat och n i ordning är 128, 65, 95, 96, 127, 193, 223, 255, 321, 352, 376, 383, 383. Generera 32 token.

[Parvis inom processen](measurements/m5-2026-12-21/codex-tail-ab/paired.txt) utan konversationscache. Kör varje fråga två gånger med växlande ordning och motsatt startordning per budget. 52/52 matchade. Expertcache från det första anropet kan påverka det andra.

[Separata starter](measurements/m5-2026-12-21/codex-tail-ab/fresh.txt) i ordning full A, 16 A, 16 B, full B. A är referens och B sammanhållen sista grupp. Aktivera samma konversationscache som i redigeringstestet. Efter 223, 255, 376 och båda 383 byts sista 32 ID mot 32 från offset +900. Alla 72 matchade på indata, text, tokenantal, avslut, utdata-ID och första logitvärden. Varje redigering behöll 128 eller 256 token. Alla oredigerade anrop matchade även första testet. Medel per anrop efter 128-kontrollen, 17 fall inklusive fem redigeringar. GB avser logisk expertdata under inläsning.

| Budget | Första data ms | Hela svaret ms | Token/s | GB | Topp MiB | Expertcache GB |
|---|---:|---:|---:|---:|---:|---:|
| Full | 777 → 808 | 984 → 1018 | 150,4 → 148,9 | 17,78 → 20,43 | 30795 → 30770 | 22,68 → 22,68 |
| 16 GB | 1383 → 1139 | 1742 → 1519 | 87,6 → 82,4 | 49,19 → 37,49 | 15641 → 15791 | 6,98 → 7,08 |

Första data kom tidigare i 16/17 fall vid 16 GB och 4/17 vid full budget. Behåll nuvarande kod. Pröva längre svar med samma antal expertplatser per budget och omvänd ordning. Skillnad i cachekapacitet, ett försök per fall och korta svar begränsar slutsatserna.

### Längre svar med lika stora expertcachar

[Samtliga mätpar](measurements/m5-2026-12-21/codex-tail-ab/long.txt). Samma experimentbinär, profiler och konversationscache som i testet med separata starter ovan. Kör full B, 16 B, 16 A, full A. Ange --expert-cache-gb 22.4 respektive 6.7 utöver ordinarie minnesgränser. Värm upp med de första 128 ID från L32 och 32 svarstoken. Mät sedan k=12, 10, 7, 6 i den tidigare serien, längder 383, 376, 255 och 223. Följ varje fråga med samma redigering av 32 token som tidigare. Alla 32 mätanrop genererade 512 token. 36/36 anrop inklusive uppvärmning matchade på indata, svarstext, tokenantal, utdata-ID, första logitvärden och avslut. Redigeringarna behöll kontrollpunkterna.

| Profil | Första data ms | Hela svaret ms | Token/s | Topp MiB | Expertcache |
|---|---:|---:|---:|---:|---|
| Full A → B | 814 → 832 | 3507 → 3631 | 192,5 → 185,4 | 30407 → 30311 | 6699 platser, 22,39 GB |
| 16 GB A → B | 1489 → 1166 | 7087 → 6840 | 92,4 → 91,1 | 15546 → 15431 | 2001 platser, 6,69 GB |

Medel per anrop utan uppvärmning. Vid 16 GB vann B 8/8 till första data och 7/8 på total tid. Hela svaret gick från 8123 till 7852 ms för nya frågor och från 6051 till 5828 ms för redigeringar. Logiska expertöverföringar sjönk under inläsning från 53,45 till 37,94 GB men ökade under generering från 173,00 till 178,43 GB. Vid full budget vann B bara 1/8 på total tid. Nya frågor gick från 4022 till 4159 ms och redigeringar från 2992 till 3103 ms. Detta gäller fyra utvalda prefix ur samma text med många små restgrupper och en körning per variant. Pröva oberoende dialog, prosa och strukturerad text i båda profilerna innan eventuell aktivering vid 16 GB. Ingen standardändring.

### Oberoende chattfrågor och synlig svarstext

[Sex nya frågor och tre redigeringar](measurements/m5-2026-12-21/codex-independent/questions.json), samma A/B-binär och cachetak som föregående försök. Använd en användarfråga per anrop, låg resonemangsnivå, streaming och temperatur noll. Redigeringarna återanvände 128 token. [Första serien](measurements/m5-2026-12-21/codex-independent/short.txt) kördes i ordningen full B, 16 B, 16 A, full A. Alla 40 anrop inklusive fyra uppvärmningar matchade på indata, textkanaler, tokenantal, utdata-ID, första logitvärden och avslut. Samtliga nio frågor per process stannade vid 512 token med enbart resonemang. Medelvärdena gäller därför tiden till första data och till tokenstoppet. De mäter inte färdiga svar.

| Profil | Första data ms | Till 512 token ms | Token/s | Topp MiB | Expertcache |
|---|---:|---:|---:|---:|---|
| Full A → B | 502 → 492 | 3494 → 3573 | 170,4 → 165,4 | 30499 → 30500 | 6699 platser, 22,39 GB |
| 16 GB A → B | 999 → 808 | 6385 → 6240 | 94,6 → 93,8 | 15524 → 15534 | 2001 platser, 6,69 GB |

B vann 9/9 till tokenstoppet vid 16 GB och 0/9 vid full budget. [Dialoguppföljning](measurements/m5-2026-12-21/codex-independent/visible.txt) med samma uppvärmning och dialog1, max 4096 token, ordning full A, 16 A, 16 B, full B. Ett första försök avbröts efter fel i omräkningen av minnesreserven i testskriptet och ingår inte. Efter rättning verifierades samma reserv som i standardtestet. 8/8 matchade, inklusive fyra uppvärmningar. Alla fyra dialogkörningar matchade även tidigare kontrollvärden för de första 512 token och avslutade självmant efter 1187 token.

| Profil | Första data ms | Första svarstext ms | Hela svaret ms | Token/s | Topp MiB | Cache GB |
|---|---:|---:|---:|---:|---:|---:|
| Full A → B | 341 → 319 | 4734 → 4667 | 6413 → 6266 | 195,0 → 199,2 | 30319 → 30315 | 22,39 |
| 16 GB A → B | 786 → 593 | 8684 → 8462 | 12387 → 12088 | 102,0 → 102,9 | 15345 → 15340 | 6,69 |

Första svarstext avser innehåll i HTTP-strömmen. En enda komplett dialog per variant räcker inte för en generell slutsats. Nästa steg är ett avstängt tillval för sista gruppen med verifiering av gränslängder, redigeringar och tillägg innan aktivering i 16 GB-profilen. Full profil behåller referensen.

### Kontrollpunkter med `--short-tail`

En HTTP-ström, fyra separata serverstarter per omgång i ordning full B, 16 B, 16 A, full A. A är standard och B använder tillvalet med `--spec --batch-max 128`. Samma VRAM-reserv som i `m5_vram.py`, expertcache begärd 22,4 respektive 6,7 GB. Repetition, tillägg, prefixankare, grencache och dubbla ankare aktiva.

Värm med L32[:128]. För serie k från 0 till 2 används BOS följt av n−1 ID från L32 vid index 1500 + 5000k. Längderna är (64,65,95,96,127,128), (128,192,193,223,255,256) och (256,320,321,352,383,384). Efter 95, 223 och 383 byts sista 16 ID mot 16 från seriens startindex + 900, sedan skickas originalet två gånger. Max 16 token per svar. Medel över 27 anrop per arm utan uppvärmning. Token/s är medel av korta svar och ger ett osäkert mått på längre generering.

| Omgång A → B | Första data ms | Hela svaret ms | Token/s | Topp MiB | Expertcache |
|---|---:|---:|---:|---:|---|
| Ursprunglig full | 257 → 339 | 356 → 440 | 155,7 → 151,8 | 30506 → 30497 | 6699 / 22,39 GB |
| Ursprunglig 16 GB | 512 → 554 | 693 → 745 | 85,5 → 81,4 | 15360 → 15336 | 2001 / 6,69 GB |
| Skyddad full | 252 → 278 | 351 → 379 | 154,7 → 150,5 | 30336 → 30479 | 6699 / 22,39 GB |
| Skyddad 16 GB | 514 → 447 | 695 → 631 | 85,25 → 84,19 | 15564 → 15505 | 2001 / 6,69 GB |

[Första försöket](measurements/m5-2026-12-21/codex-tail-flag/original.txt) tappade prefix i 9 av 27 fall per profil. Med tilläggscache behåller vi nu den första gruppen för korta frågor, jämna längder och redan sparade tillägg som kräver en finare gruppgräns än 128. [Omtestet](measurements/m5-2026-12-21/codex-tail-flag/guarded.txt) matchade referensens återanvändning i alla fall. Vid 192 → 193 token i 16 GB återanvändes 192 token, med 42 ms till första data mot referensens 19 ms. Båda omgångarna matchade 112/112 för begäran, strömmade kanaler, token-ID, inläsningens logits, stoppskäl och svarslängd inklusive uppvärmning.

Tillvalet är avstängt som standard. Full budget blev långsammare. Bekräfta vinsten vid 16 GB med omvänd ordning innan beslut om profiländring. En begränsad RTX 5090 simulerar en minnesbudget, inte ett RTX 5080.

#### Omvänd ordning för samma skyddade variant

[Omtest med referensen först](measurements/m5-2026-12-21/codex-tail-flag/reverse.txt) i ordningen full A, 16 A, 16 B, full B. Samma binär. Alla 112 HTTP-signaturer matchade även föregående omgång. Antalet återanvända token stämde i varje fall. Medel per anrop utan uppvärmning.

| Profil A → B | Första data ms | Hela svaret ms | Token/s | Topp MiB | Expertcache |
|---|---:|---:|---:|---:|---|
| Full | 261 → 277 | 361 → 377 | 150,3 → 151,3 | 30336 → 30334 | 6699 / 22,39 GB |
| 16 GB | 512 → 445 | 691 → 631 | 86,2 → 83,4 | 15522 → 15364 | 2001 / 6,69 GB |

[Inläsning och hämtade byte](measurements/m5-2026-12-21/codex-tail-flag/reads.txt) för de sex fallen med 95 eller 127 nya token som kan grupperas. Vid 16 GB sjönk experttrafiken från 35,73 till 21,04 GB per anrop och inläsningen från 925 till 621 ms. B vann 6/6 i vardera ordning. Vid full budget ökade trafiken från 3,84 till 8,05 GB och tiden från 308 till 372 ms. B vann 2/6 i vardera ordning. Trafik avser motorns short-read-räknare, inte en hårdvarumätning av PCIe.

Behåll standarden vid full budget. Gå vidare endast som kandidat för 16 GB. Testa längre svar på nya dialog-, prosa- och strukturfrågor som faktiskt aktiverar tillvalet. Minskad genereringstakt kan äta upp tidsvinsten vid start.

#### Skyddad sista grupp med 512 genererade token

[Frågor](measurements/m5-2026-12-21/codex-longtail/questions.json) och [mätvärden](measurements/m5-2026-12-21/codex-longtail/timings.txt). Samma inställningar som kontrollpunktstestet i ordning full B, 16 B, 16 A, full A. Ett användarmeddelande per anrop, `reasoning_effort=low`. Först 32 token uppvärmning, sedan dialog, prosa och strukturerad text med en redigering vardera. Alla sex frågorna har udda längd 193–245 token, redigeringarna återanvände 128 och övriga 0. Varje mätvärde är medel över sex svar utom toppminne och expertcache.

| Profil A → B | Första data ms | Till 512 token ms | Token/s | Topp MiB | Expertcache |
|---|---:|---:|---:|---:|---|
| Full | 527 → 502 | 3500 → 3499 | 171,2 → 169,9 | 30454 → 30501 | 6699 / 22,39 GB |
| 16 GB | 996 → 861 | 6554 → 6331 | 91,6 → 93,0 | 15526 → 15522 | 2001 / 6,69 GB |

28/28 matchade inklusive uppvärmning, strömmade kanaler, token-ID och inläsningens logits. Inget av de 24 mätta svaren nådde synlig svarstext inom 512 token. B vann 6/6 till tokenstoppet vid 16 GB och 3/6 med full budget. Genomsnittlig experttrafik vid inläsning var 33,08 → 26,45 GB respektive 9,10 → 8,81 GB. Ett försök per fråga och arm. Behåll standarden och mät synlig text i en längre körning med referensen först. Qwen4 tillåter avstängt resonemang men Mistrals chattmall stöder som lägst low.

#### Synlig svarstext, första försök med 4096 token

[Underkänd tidsjämförelse](measurements/m5-2026-12-21/codex-longtail/visible-unequal.txt) med samma frågor som vid 512 token och referensen först. Begärd storlek var ett tak. Faktisk cache skilde sig inom båda profilerna. Sista kontrollen avbröt sammanställningen. Separat kontroll av sparade loggar bekräftade 28/28 matchande signaturer inklusive uppvärmning. Logits efter inläsning matchade 512-testet. Endast redigerad prosa gav synlig text inom gränsen, efterföljande stopp vid 3530 token. De fem övriga stannade under resonemanget.

| Arm | Första data ms | Token/s | Synlig prosa ms | Slut prosa ms | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---|
| Full A | 547 | 165,35 | 18052 | 21915 | 30441 | 6699 / 22,39 |
| Full B | 521 | 166,50 | 17909 | 21753 | 30907 | 6583 / 22,00 |
| 16 A | 976 | 95,23 | 29878 | 37104 | 15958 | 2001 / 6,69 |
| 16 B | 844 | 92,87 | 30628 | 38480 | 16050 | 1943 / 6,49 |

Första data och token/s är medel över sex frågor. A är referens och B använder `--short-tail`. Ingen slutsats om prestanda. Nytt omtest med `bench/m5_e2e_run.ps1 -Mode tailvisible -Binary <sökväg>` delar gränser och övervakning med vram. Läget kräver 6438 respektive 1769 platser före första frågan i varje arm (begärt 21,6 och 6,0 GB). Frågorna och kapacitetskontrollen har testats offline. Standardläget vram är oförändrat.

#### Omtest med lika stor expertcache

[Mätvärden och experttrafik](measurements/m5-2026-12-21/codex-longtail/visible-equal.txt) från `-Mode tailvisible` med kontroll före första frågan i varje arm. Samma frågor och ordning full A, 16 A, 16 B, full B. B har `--short-tail`. Alla 28 anrop inklusive fyra uppvärmningar matchade mellan armar och mot föregående körning. Det gäller begäran, strömmade kanaler, token-ID, inläsningens logits, stoppskäl och svarslängd.

Första data och genereringstakt avser medel för sex frågor. Endast redigerad prosa nådde svarstext och avslutades efter 3530 token. Text och slut nedan gäller enbart den frågan, mätt i HTTP-klienten. För övriga fem kom bara resonemangsdata fram till 4096 token.

| Profil A → B | Första data ms | Token/s | Text ms | Slut ms | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---|
| Full | 567 → 537 | 160,75 → 165,13 | 18717 → 18041 | 22673 → 21756 | 30490 → 30954 | 6438 / 21,52 |
| 16 GB | 1017 → 843 | 88,33 → 90,17 | 32425 → 31362 | 40911 → 39383 | 15489 → 15768 | 1769 / 5,91 |

B vann 5/6 till stopp i varje profil. Vid 16 GB minskade experthämtningar under inläsning från 33,60 till 26,72 GB i snitt. Under generering gick samma räknare från 1321,58 till 1310,79 GB och verifieringsrundor från 2668 till 2785. Vid full budget startade redigerad prosa inom en millisekund för båda varianterna. Tidsvinsten till synlig text kom under genereringen. En enda avslutad fråga och adaptiva fönster gör att resultatet inte räcker för aktivering. Nästa kontroll håller utkastarens fönster fast och använder kortare svarsuppgifter med samma längd på indata. Ingen ändrad standard.

#### Fast MTP-fönster för korta svar

Kör `bench/m5_e2e_run.ps1 -Mode tailfixed -Binary <sökväg>`. Samma VRAM-gränser, expertplatser och ordning som tailvisible. [Sex läsförståelsefrågor](measurements/m5-2026-12-21/codex-longtail/short-answers.json) har samma längder som tidigare och ber om korta faktasvar. Frågorna skiljer sig från föregående test, så jämför endast A mot B inom profilen. För att isolera skillnaden mellan adaptiv och fast MTP behöver även adaptiv MTP köras på dessa nya frågor.

Båda armarna använder `--spec-fixed 1 --copy-min 0`. Endast B använder `--short-tail`. Kontrollera identiska token, logits, återanvänt prefix och antal verifieringsrundor per fönsterbredd. Räkneverken visar fördelningen av fönster, inte ordningen på enskilda rundor. Förkontrollen använder 6438 och 1769 platser. Ett test med syntetiska loggrader avvisade felaktig fördelning, fel totalsumma, kopiering och bredd fyra. Inga prestandaslutsatser från dessa kontroller.

#### Adaptiv kontroll på samma korta frågor

Efter godkänd tailfixed körs `bench/m5_e2e_run.ps1 -Mode tailadaptive -Binary <samma server> -Reference <resultatmappen från tailfixed>`. Båda använder `--copy-min 0` så att växling av MTP-fönster är den enda skillnaden mellan lägena för respektive arm. Den adaptiva kontrollen är därför skild från standardprofilen. Behåll samma binär, frågor och mätskript mellan körningarna. Före serverstart kontrolleras referensens manifest och att den har verifierade resultat. Efteråt jämförs varje arm mot motsvarande fast körning med samma minnesgräns, expertplatser, återanvänt prefix och HTTP-signatur. Endast jämförelser inom samma budget används för beslut.

Offline verifierades identiska anropskroppar för 28 par, avvisning av sex ändrade resultatfält och återspelning av 20 standardanrop samt 28 tidigare tailvisible-anrop. Detta mäter testverktygets funktion.

#### Korta faktasvar med fast MTP

[Mätvärden](measurements/m5-2026-12-21/codex-longtail/fixed.txt) i ordningen full A, 16 A, 16 B, full B. Efter tre minuters väntan på ledigt minne inför 16 A avbröts första körningen. Full A bevarades vid återstart efter kontroll av binär, skript, indata, GPU, cache och fönster. Alla 28 anrop matchade inklusive uppvärmning. Alla 24 mätta svar avslutades självmant. Varje arm använde samma 145 verifieringsrundor över sex frågor, alla med bredd två.

| A → B | Första data ms | Synlig text ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---|
| Full | 475 → 474 | 684 → 678 | 704 → 697 | 181,3 → 184,7 | 30325 → 30310 | 6438 / 21,52 |
| 16 GB | 974 → 824 | 1373 → 1228 | 1413 → 1268 | 91,6 → 89,7 | 15444 → 15435 | 1769 / 5,91 |

B med `--short-tail` vann 6/6 till synlig text i 16 GB, med 6–300 ms per fråga. Hämtade expertvikter vid inläsning minskade från 33,53 till 26,07 GB per fråga. Full budget vann 3/6. Mätvärdena gäller en begränsad RTX 5090 och en observation per fall. Behåll standarden inför adaptiv kontroll.

#### Korta faktasvar med adaptiv MTP

[Mätvärden](measurements/m5-2026-12-21/codex-longtail/adaptive.txt) för samma sex frågor, ordning och cache som fast MTP. Kopiering avstängd i båda lägen. Två väntestopp före kandidatarmarna krävde återstart. Färdiga armar behölls efter kontroll av binär, frågor, mätskript, GPU och cache. Samtliga 28 anrop matchade fast MTP i HTTP-signatur, inklusive fyra uppvärmningar. Alla 24 mätta svar avslutades självmant. A är referens och B har `--short-tail`.

| A → B | Första data ms | Synlig text ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---|
| Full | 477 → 466 | 679 → 669 | 700 → 689 | 187,6 → 186,9 | 30365 → 30244 | 6438 / 21,52 |
| 16 GB | 973 → 824 | 1364 → 1221 | 1400 → 1258 | 94,6 → 92,3 | 15669 → 15757 | 1769 / 5,91 |

B vann 6/6 till synlig text vid 16 GB och 4/6 vid full budget. Vid 16 GB minskade medelvärdet för hämtade expertvikter från 33,55 till 26,07 GB vid inläsning och ökade från 14,49 till 15,03 GB under genereringen. För 65 och 67 kvarvarande token sparades 7–11 ms, för 89 och 91 sparades 130–153 ms och för 117 sparades 259–297 ms. Ämne, grupplängd och antal separata grupper samvarierar. Ett prov per fråga och arm med begränsad RTX 5090. Ingen ändrad standard. Nästa kontroll varierar längden inom samma text och jämför bredder runt gränser där antalet grupper ändras.

#### Längd på sista gruppen med fast MTP

Kör `-Mode tailwidth` med aktuell server. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/widths.txt) från L32 med BOS och text från index 1500 i stigande längd respektive 6500 i fallande längd. Efter uppvärmning och två prefixanrop per arm läses 65, 79, 81, 95, 97, 111, 113, 117 eller 127 token efter 128 sparade token. Svar upp till 16 token. A ordinarie grupper och B `--short-tail`, ett utkast och kopiering avstängd. 84/84 matchade inklusive uppvärmning, cachegränser, verifieringsrundor och HTTP-signaturer. Medel över 18 längdtester per arm, toppminne för hela armen.

| A → B | Första data ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---|
| Full | 320 → 369 | 423 → 470 | 149,0 → 151,0 | 30223 → 30196 | 6438 / 21,52 |
| 16 GB | 804 → 571 | 1006 → 786 | 74,8 → 70,3 | 15333 → 15348 | 1769 / 5,91 |

B vann 18/18 vid 16 GB och 6/18 vid full budget till första data. Vid 16 GB sparade 95 token 235–244 ms mot 180–199 ms för 97. Däremot gav 113 token större vinst än 111 trots färre ordinarie grupper. Antal grupper räcker alltså inte som väljare. Text och ordning varierar tillsammans, vilket begränsar jämförelser mellan passagerna.

Vid 16 GB gick hämtade expertvikter från 31,14 till 19,85 GB under inläsningen men från 7,01 till 7,72 GB under genereringen. Full budget gick från 5,68 till 8,97 GB vid inläsning. Ingen standard ändrad. Nästa test undersöker hur länge skillnaden i hämtningar efter inläsning kvarstår med längre svar.

#### Hur länge varar fördröjningen efter inläsning?

[Mätvärden](measurements/m5-2026-12-21/codex-longtail/decode.txt) från `-Mode taildecode`. Samma upplägg som tailwidth med 128 genererade token för varje mätfall. Uppvärmning och prefixanrop behåller 16 token. 84/84 matchade i HTTP-signatur och fönsterfördelning. Alla 72 längdtester återanvände 128 token och nådde 128 genererade token. A ordinarie, B med `--short-tail`. Medel över 18 fall per arm.

| A → B | Första data ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---|
| Full | 370 → 359 | 1156 → 1153 | 161,9 → 160,3 | 30206 → 30194 | 6438 / 21,52 |
| 16 GB | 792 → 572 | 2394 → 2191 | 79,5 → 78,6 | 15324 → 15318 | 1769 / 5,91 |

| Extra tid B minus A i motorn | Token 1–16 | 16–32 | 32–64 | 64–128 |
|---|---:|---:|---:|---:|
| Full | 1,26 ms | 1,69 ms | 5,24 ms | 0,07 ms |
| 16 GB | 14,27 ms | 0,44 ms | 1,28 ms | 1,79 ms |

Intervallen är skillnader mellan motorns tidsstämplar för de angivna token. Vid 16 GB hämtades i snitt 31,18 → 19,89 GB expertvikter vid inläsning och 56,36 → 57,06 GB under generering. Räknarna gäller hela respektive del, så de visar inte när de extra hämtningarna skedde. B vann 16/18 till stopp vid 16 GB, men förlorade 22 och 9 ms vid 65 nya token. Full budget vann 12/18 med liten nettoskillnad och tidigare varierande resultat. Behåll standarden. Mät udda längder 65–79 i fler passager innan val av nedre gräns. En mätning per kombination, begränsad RTX 5090.

#### Nedre gräns för sista gruppen

[Mätvärden](measurements/m5-2026-12-21/codex-longtail/edge.txt) från `-Mode tailedge` med fast MTP och samma profilinställningar som taildecode. Fyra nya passager från L32 med startindex 3200, 9200, 17200 och 25200. Udda bredder 65–79 i stigande, fallande och två roterade ordningar. A ordinarie och B med `--short-tail`. Alla 148 anrop matchade inklusive uppvärmning och prefix. 32 mätfall per arm med 128 återanvända token. Ett svar per arm avslutades efter 123 token och räknas med för tid till stopp men saknar intervallet 64–128.

| A → B | Första data ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---|
| Full | 275 → 276 | 996 → 1001 | 178,2 → 176,9 | 30203 → 30190 | 6438 / 21,52 |
| 16 GB | 519 → 469 | 2012 → 1986 | 86,3 → 85,0 | 15318 → 15314 | 1769 / 5,91 |

B vann 10/32 till stopp med full budget och 27/32 vid 16 GB. Vid 16 GB låg alla fem förluster mellan 65 och 69 token. Vid 71–79 vann B 20/20 men minsta marginal var 0,67 ms. Vid 75–79 vann B 12/12 med 46,8 ms i snitt och minst 6,9 ms. Hämtade expertvikter vid 16 GB gick från 19,52 till 16,79 GB under inläsning och 52,04 till 53,00 GB under generering. Den lägre gränsen 75 väljs för separat validering vid 16 GB på nya passager med omvänd armordning. Gränsen har valts på dessa data och är ännu inte införd. Full budget behåller standarden.

#### Validering av gränsen 75 med omvänd körordning

[Mätvärden](measurements/m5-2026-12-21/codex-longtail/validate.txt) från `-Mode tailvalidate`. Samma villkor som tailedge, men full B, 16 B, 16 A, full A och fyra andra L32-passager vid index 4700, 11400, 20200 och 28300. 148/148 anrop matchade inklusive uppvärmning och prefix. Alla 128 mätfall återanvände 128 token och genererade 128. Tabellen avser de 24 fallen per arm vid de förvalda bredderna 75, 77, 79, 81, 95 och 127. Toppminne gäller hela armen.

| A → B | Första data ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---|
| Full | 329 → 321 | 1087 → 1097 | 168,0 → 164,3 | 30220 → 30190 | 6438 / 21,52 |
| 16 GB | 702 → 536 | 2275 → 2124 | 80,9 → 80,1 | 15320 → 15310 | 1769 / 5,91 |

B vann 24/24 till stopp vid 16 GB och 7/24 vid full budget. Vid 16 GB minskade experthämtningarna under inläsning från 27,34 till 18,88 GB och ökade under generering från 55,26 till 56,04 GB. B var aktiv även vid 71 och 73 token. Där vann B 8/8 vid 16 GB med 49 ms i snitt och 3/8 vid full budget. Resultaten stöder 75 som försiktig gräns men fastställer inte en optimal gräns. Ingen automatisk väljare testades. Nästa steg är ett separat tillval för 75 med blandade längder och kontroll av prefix, även på samma server efter växling. Full budget behåller standarden. Begränsad RTX 5090, ett prov per kombination.

### Växling över gränsen 75 med gemensamt prefix

Kör `bench/m5_e2e_run.ps1 -Mode tailswitch -Binary <sökväg>` för fast MTP och `-Mode tailswitchauto` för adaptiv MTP med omvänd ordning och ordinarie kopieringsinställning. B använder `--short-tail-75`. A har ingen gruppering. Två olika prefix på 128 token följs av 73, 75, 65, 127, 71 och 77 token i motsatt ordning på andra passagen. Alla 120 anrop matchade över både lägen och profiler för samma indata, inklusive token-ID, kanaler och första logits. Varje fortsättning återanvände 128 token. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/switch75.json).

Medianer för de sex fortsättningarna per arm där gränsen uppnås. Hämtade expertvikter är medel per inläsning. Begränsad RTX 5090.

| MTP och profil | Första data ms | Slut ms | Token/s | Topp MiB | Platser / GB | Hämtat GB |
|---|---:|---:|---:|---:|---|---:|
| Fast full | 333 → 330 | 1057 → 1059 | 188,8 → 186,2 | 30204 → 30203 | 6438 / 21,52 | 8,91 → 9,23 |
| Fast 16 GB | 578 → 507 | 2263 → 2115 | 80,4 → 79,7 | 15322 → 15324 | 1769 / 5,91 | 28,11 → 19,39 |
| Adaptiv full | 325 → 344 | 1055 → 1063 | 185,8 → 185,2 | 30204 → 30205 | 6438 / 21,52 | 8,98 → 9,25 |
| Adaptiv 16 GB | 580 → 505 | 2295 → 2158 | 81,8 → 80,6 | 15324 → 15320 | 1769 / 5,91 | 28,10 → 19,41 |

Vid 16 GB vann B 6/6 till slut i båda lägena över gränsen. Vinsten kom vid inläsning. Genereringen tappade något. Full budget behåller standarden. Ingen ändring av Qwen4 som har en annan schemaläggare. Mät redigerade chattfrågor innan ett automatiskt val införs.

### Chatt 75 med adaptiv MTP

`bench/m5_e2e_run.ps1 -Mode tailchat75 -Binary <sökväg>` kör sex chattfrågor per arm med vanlig adaptiv MTP och kopieringsinställning. B använder `--short-tail-75`. [28/28 exakta HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/chat75.json) inklusive uppvärmning. Alla 24 mätta svar nådde naturligt stopp, med 26–68 token. Alla 12 redigeringar återanvände 128 token.

| A → B, snitt | Första data ms | Synlig text ms | Slut ms | Token/s | Topp MiB | Expertplatser / GB |
|---|---:|---:|---:|---:|---:|---|
| Full | 506 → 485 | 717 → 696 | 737 → 716 | 179,8 → 180,8 | 30299 → 30195 | 6438 / 21,52 |
| 16 GB | 1015 → 861 | 1418 → 1278 | 1458 → 1316 | 90,9 → 87,9 | 15314 → 15434 | 1769 / 5,91 |

Dialogparet ligger under 75 och fungerar som kontroll. De fyra övriga frågorna vann till synlig text vid båda budgetarna. Vid 16 GB kom den i snitt 208 ms tidigare på dessa fyra, vid full budget 38 ms tidigare. En observation per fall på RTX 5090. Behåll tillvalet avstängt som standard tills längre svar är kontrollerade.

### Chatt 512 med adaptiv MTP

`bench/m5_e2e_run.ps1 -Mode tail512 -Binary <sökväg>`. [28/28 identiska HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/chat512.json). Fyra uppvärmningar exkluderade. Alla 24 mätningar bröts vid 512 token utan synlig svarstext. Medel per sex frågor. Tokenpunkterna använder motorns klocka, första data och total tid klientens. B använder `--short-tail-75`. Begränsad RTX 5090.

| Profil | Första data ms | 128 token (ms) | 256 token (ms) | 512 token (ms) | HTTP totalt ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Full | 533 → 535 | 1258 → 1259 | 2027 → 2030 | 3569 → 3626 | 3577 → 3641 | 167,2 → 163,9 | 30091 → 30273 | 6438 / 21,52 |
| 16 GB | 1013 → 884 | 2375 → 2250 | 3829 → 3728 | 6770 → 6726 | 6785 → 6740 | 88,2 → 86,9 | 15324 → 15424 | 1769 / 5,91 |

På de fyra frågorna över gränsen vid 16 GB var försprånget 128 ms vid 512 token, men även kontrollparet under gränsen varierade. En körning per fall. Behåll standardläget.

### Chatt med 100 ord eller 10 poster

`bench/m5_e2e_run.ps1 -Mode tailmedium -Binary <sökväg>`. [28/28 exakta HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/medium75.json). B använder `--short-tail-75`. Medel över sex frågor efter uppvärmning. Första synliga text avser endast tre frågor per arm, varav en avbruten dialog. Bara de två prosasvaren per arm nådde naturligt stopp. Inga ändrade standardinställningar.

| Profil | Första data ms | Synlig ms | HTTP totalt ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---|
| Full | 552 → 532 | 6817 → 6841 | 8456 → 8369 | 177,1 → 178,6 | 30268 → 30270 | 6438 / 21,52 |
| 16 GB | 1008 → 872 | 13516 → 13414 | 16433 → 16362 | 90,5 → 90,2 | 15389 → 15403 | 1769 / 5,91 |

Medel på de två färdiga svaren vid 16 GB med B var 863 ms till första data, sedan ytterligare 10479 ms till synlig text och 1156 ms tills svaret var klart. Vid full budget var motsvarande tider 508, 5237 och 507 ms. Den dominerande väntan ligger efter första data. En observation per fråga och arm på begränsad RTX 5090.

### Experttrafik före första synliga text

`bench/m5_e2e_run.ps1 -Mode tailstage -Binary <sökväg>`. [12/12 identiska HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/stage75.json), även mot motsvarande anrop i tailmedium. Två prosafrågor och en uppvärmning per arm. B har `--short-tail-75`. Instrumenteringen med `M5_PROFILE_VISIBLE=1` läser räknarna efter att första synliga texten köats. Räknarna inkluderar hela verifieringsrundan med den token som utlöste texten. Synkronisering kan påverka fortsättningen. Experttrafiken gäller generering utan inläsning.

| Profil | Första data ms | Synlig ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---|
| Full | 522 → 505 | 5762 → 5754 | 6314 → 6290 | 188,2 → 187,8 | 30145 → 30299 | 6438 / 21,52 |
| 16 GB | 988 → 862 | 11473 → 11158 | 12575 → 12321 | 93,5 → 95,3 | 15358 → 15411 | 1769 / 5,91 |

Första synliga text vid token 1288 respektive 657. Vid 16 GB var utkastaren pausad 128 → 256 rundor för originalet och 384 → 64 för redigeringen. Full budget hade inga pauser. Mät pauslängden separat innan orsak tillskrivs inläsningsvalet. Begränsad RTX 5090.

### MTP-pauser på 64 respektive 16 rundor

Kör `bench/m5_e2e_run.ps1 -Mode tailpause -Binary <sökväg>` och sedan `tailpauserev` för omvänd ordning. Båda använder standardinläsning. [24/24 HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/pause-pair.json) matchade tailstage. Medel per anrop för två prosafrågor i två körningar per inställning, utan uppvärmning. Maximal uppmätt minnesanvändning per inställning. RTX 5090 med två budgetar.

| Profil | Paus | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---|
| Full | 64 | 189,9 | 527 | 5731 | 6256 | 30199 | 6438 / 21,52 |
| Full | 16 | 188,7 | 520 | 5775 | 6292 | 30215 | 6438 / 21,52 |
| 16 GB | 64 | 93,0 | 1003 | 11597 | 12748 | 15381 | 1769 / 5,91 |
| 16 GB | 16 | 94,8 | 1008 | 11445 | 12576 | 15466 | 1769 / 5,91 |

Vid full budget utlöstes inga MTP-pauser före synlig text. Vid 16 GB var kort paus snabbare till text i två av fyra par. Båda frågorna bytte vinnare när ordningen vändes. Behåll 64 rundor.

### Historikkostnad i MTP

Kör `bench/m5_e2e_run.ps1 -Mode tailcost -Binary <sökväg>` följt av `tailcostrev`. Bara B har `--mtp-full-cost`. Pauslängd 64 i båda. [24/24 HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/cost-pair.json) matchade tailstage. Två prosafrågor i två ordningar på RTX 5090. Medel per anrop utan uppvärmning och högsta observerade minne. 16 GB är en begränsad RTX 5090.

| Profil | Historik i beslut | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Nej | 191,6 | 513,5 | 5700,3 | 6190,5 | 30083 | 6438 / 21,52 |
| Full | Ja | 191,5 | 508,6 | 5672,6 | 6191,7 | 30079 | 6438 / 21,52 |
| 16 GB | Nej | 96,5 | 982,6 | 11208,0 | 12333,0 | 15365 | 1769 / 5,91 |
| 16 GB | Ja | 96,1 | 990,3 | 11214,4 | 12331,5 | 15378 | 1769 / 5,91 |

Behåll standarden. Total svarstid skiljde under 2 ms i båda profilerna. För referensen stod `window batch` för cirka 80,1 respektive 88,2 % av rundornas tid, viktat med antal rundor och beräknat från avrundade servervärden. Qwen4 begränsar utkastarens ordförråd i v2.cu. Mistrals tvåbitarsurval och efterkontroll (`screened head`) tog 3,9 respektive 2,0 %. Prioritera uppdelning av verifieringstiden. Experttrafik i byte räcker inte för att avgöra hur mycket tid som går åt till att vänta på överföringar.

### Expertväntan vid verifiering

Kör `bench/m5_e2e_run.ps1 -Mode tailfork -Binary <sökväg>`. [12/12 exakta HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/fork-times.json) mot tailstage. A utan klocka, B med `M5_TIME_FORKS=1` och `--fetch-stats`. Endast en samtidig generering stöds för mätningen eftersom klockvärdena delas på GPU:n. Mätpunkterna ligger i CUDA-grafen och är avstängda som standard. Två prosasvar per arm utan uppvärmning. RTX 5090 med två budgetar.

| Profil | Klocka | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Av | 193,7 | 506,5 | 5640 | 6113 | 30078 | 6438 / 21,52 |
| Full | På | 189,5 | 523,4 | 5756 | 6261 | 30100 | 6438 / 21,52 |
| 16 GB | Av | 94,9 | 1005,6 | 11313 | 12423 | 15201 | 1769 / 5,91 |
| 16 GB | På | 96,7 | 989,0 | 11152 | 12295 | 15394 | 1769 / 5,91 |

Samma GPU-klocka som Qwen4 använder i k4_stamp. Per lager mäts intervallet runt k_fetchl och hur mycket senare expertsidan är klar än huvudströmmen före sammanfogning. Minsta värdet av dessa två tider per lager uppskattar hur mycket som högst kan sparas om hämtningen blir gratis och alla andra tider är oförändrade. Beräkningen inkluderar mätpåverkan och bortser från ändrad resurskonkurrens. Nämnaren är summerad tid för window batch från serverns avrundade rundmedel.

| Profil | Lagerpassager | Hämtning | Expertsidan sen | Möjlig besparing av verifieringstiden |
|---|---:|---:|---:|---:|
| Full | 34440 | 20,6 % | 4,6 % | högst 4,5 % |
| 16 GB | 43120 | 62,9 % | 32,9 % | högst 32,8 % |

Alla 28 lager per runda registrerades. Adaptiv MTP valde olika pauser mellan armarna vid 16 GB. Tidsskillnaden mellan A och B kan därför inte isolera mätkostnaden. Nästa mätning gäller fördelningen av cachemissar per lager.

### Expertcache per lager

`bench/m5_e2e_run.ps1 -Mode taillayers -Binary <sökväg>`. [12/12 exakta HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/layers.json) mot tailstage. A utan lagerräknare, B med `--fetch-layers`. För varje B-anrop stämde summan av hämtningar, lagerbesök med miss och expertval över alla 29 lager med respektive total. Medel per anrop för två prosasvar utan uppvärmning. RTX 5090 med två budgetar.

| Profil | Räknare | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Av | 190,2 | 509,3 | 5697 | 6247 | 30077 | 6438 / 21,52 |
| Full | På | 191,3 | 517,4 | 5706 | 6206 | 30076 | 6438 / 21,52 |
| 16 GB | Av | 98,2 | 972,3 | 10977 | 12084 | 15201 | 1769 / 5,91 |
| 16 GB | På | 97,4 | 983,2 | 11168 | 12249 | 15308 | 1769 / 5,91 |

Under generering med 16 GB hämtades 92,28 respektive 92,99 experter per utgående token. Med full budget var motsvarande tal 14,13 och 13,42. Vid 16 GB stod lager 0–5 för 21,1 % av expertvalen och 34,8 respektive 35,4 % av hämtningarna. Vid full budget var andelen hämtningar 29,0 % för båda frågorna. Flera token i samma runda kan dela en hämtning. Antalet hämtningar per expertval är alltså ingen ren missfrekvens.

Alla lager delar samma utrymme. Hög trafik räcker inte för att motivera reserverade platser. Mät återanvändning efter utkastning och simulera en ändrad utkastningsregel mot samma följd av expertval innan GPU-koden ändras.

### Simulering av expertcache

Bygg testservern med `-DM5_TRACE_DECODE` och kör `bench/m5_e2e_run.ps1 -Mode tailreplay -Binary <sökväg>`. En aktiv generering åt gången. B sparar startläge, slutläge och expertval lokalt via `M5_TRACE_DECODE_PATH`. Råfilerna stannar i testmappen. Kör om simuleringen med `python -I bench/m5_decode_replay.py <testmapp>`. [Resultat](measurements/m5-2026-12-21/codex-longtail/replay.json) med 12/12 exakta HTTP-signaturer och 6/6 referenser med samma expertval per lager i antal, hämtningar per lager, klocka, ägare och tidsstämpel per cacheplats som GPU:n.

| RTX 5090 | Registrering | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Av | 187,2 | 531,9 | 5813 | 6354 | 30180 | 6438 / 21,52 |
| Full | På | 188,1 | 525,9 | 5777 | 6321 | 30192 | 6438 / 21,52 |
| 16 GB | Av | 96,0 | 992,0 | 11197 | 12365 | 15321 | 1769 / 5,91 |
| 16 GB | På | 93,3 | 997,5 | 11501 | 12605 | 15330 | 1769 / 5,91 |

Medel per anrop på två prosasvar utan uppvärmning. Tabellen gäller standardregeln. Simuleringen startar om från samma GPU-läge för varje svar. Vid cacheträff får platsen en bonus i utkastningsordningen. Nyhämtade experter får ingen bonus. Skydda alltid alla platser som behövs i aktuell runda.

| Bonus i lagerbesök | Hämtningar 16 GB | Hämtningar full |
|---:|---:|---:|
| 0 | 203884 | 29727 |
| 116 | 197387 | 29552 |
| 232 | 193255 | 29352 |
| 348 | 192636 | 29145 |
| 464 | 194175 | 28915 |
| 696 | 201087 | 28661 |

348 gav 5,52 % färre hämtningar vid 16 GB och 1,96 % färre med full budget. Under uppvärmning vid 16 GB ökade hämtningarna från 2972 till 3093. Simuleringen håller expertvalen fasta och mäter ingen tidsvinst. Kontrollera kostnaden i GPU-koden och testa på andra frågor innan beslut.

### Expertbonus 348 på GPU

Testbygge med `-DM5_REUSE_EXPERIMENT -DM5_TRACE_DECODE`. Kör `bench/m5_e2e_run.ps1 -Mode tailbonuscheck -Binary <sökväg>`, följt av `tailbonus` och `tailbonusrev` med samma binär. En ström. Under spekulativ generering i B sätter testet `M5_DECODE_BONUS=348`. Efter en träff får platsen 348 extra lagerbesök i utkastningsordningen. Urvalet utesluter alla platser i aktuell runda. Den verkliga tidsstämpeln bevaras. Bonusmarkeringarna nollställs före varje generering.

[Kontroll med registrering](measurements/m5-2026-12-21/codex-longtail/bonus-check.json) gav 12/12 exakta svar och 6/6 cacheförlopp som matchade simuleringen med bonus på varje plats. Vid samma expertval på prosa sjönk antalet hämtningar från 200138 till 189428 vid 16 GB och från 29790 till 29194 med full budget.

[HTTP utan registrering av expertval](measurements/m5-2026-12-21/codex-longtail/bonus-pair.json) gav 24/24 exakta signaturer inklusive uppvärmning. Tabellen visar medelvärden per anrop på två prosafrågor i två ordningar utan uppvärmning och högsta observerade minne. RTX 5090 med två budgetar.

| Profil | Bonus | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---|
| Full | 0 | 189,4 | 517,4 | 5729 | 6266 | 30052 | 6438 / 21,52 |
| Full | 348 | 188,6 | 510,1 | 5764 | 6295 | 30053 | 6438 / 21,52 |
| 16 GB | 0 | 95,8 | 987,5 | 11252 | 12364 | 15284 | 1769 / 5,91 |
| 16 GB | 348 | 100,3 | 993,8 | 10777 | 11878 | 15257 | 1769 / 5,91 |

Vid 16 GB kom synlig text tidigare i 4/4 par och första data i snitt 6 ms senare. Hämtningarna sjönk från 407611 till 386135. Med full budget sjönk de från 59749 till 58301 utan stabil tidsvinst. Adaptiv MTP valde olika pauser. Båda armarna använde experimentbygget och samma frågor som användes när bonusen valdes. Behåll standarden och testa på oberoende uppgifter samt mot vanligt bygge före införande.

### Expertbonus på oberoende uppgifter

Kör `-Mode bonusmix` och `-Mode bonusmixrev` med `-Reference` för den vanliga serverbinären och `-Binary` för testbygget från föregående avsnitt. B använder bonus 348. [Sex nya frågor](measurements/m5-2026-12-21/codex-longtail/bonus-holdout.json) per arm i två ordningar. Inga återanvända prompttoken. [56/56 identiska signaturer](measurements/m5-2026-12-21/codex-longtail/bonus-mix.json) inklusive uppvärmning. 48/48 övriga svar nådde naturligt stopp. Ett tidigare försök avbröts efter två anrop då en kontroll av promptlängd för ett annat test aktiverades. Det ingår inte i resultaten.

| RTX 5090 | Bygge | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Standard | 188,4 | 256,8 | 847,7 | 1019,2 | 30170 | 6438 / 21,52 |
| Full | Bonus | 183,2 | 256,5 | 864,5 | 1045,4 | 30163 | 6438 / 21,52 |
| 16 GB | Standard | 95,2 | 548,4 | 1698,1 | 2038,4 | 15282 | 1769 / 5,91 |
| 16 GB | Bonus | 95,3 | 547,2 | 1714,3 | 2060,3 | 15283 | 1769 / 5,91 |

Medel per anrop utan uppvärmning och högsta observerade minne. Total svarstid i ms för standard → bonus.

| Uppgift | Full | 16 GB |
|---|---:|---:|
| Kort svar på svenska och engelska | 317,9 → 320,7 | 714,2 → 716,9 |
| Python och JavaScript | 1962,5 → 2036,6 | 3868,0 → 3944,9 |
| JSON och CSV | 777,2 → 778,9 | 1533,0 → 1519,2 |

Vid 16 GB minskade hämtningarna från 167998 till 161086. Python-svaret på 530 token tog 299 rundor i båda referenserna mot 327 och 400 med bonus. Varje runda gick snabbare men det räckte inte för att minska svarstiden. Behåll standarden. Jämför fast utkastlängd med samma kopieringsinställningar för att isolera effekten på verifieringen.

### Expertbonus med fast MTP

Kör `-Mode bonusfixed` och `-Mode bonusfixedrev` med samma binärer och sex frågor som bonusmix. Båda byggena använder `--spec-fixed 1 --copy-min 0`. [56/56 signaturer](measurements/m5-2026-12-21/codex-longtail/bonus-fixed.json) matchade även den adaptiva körningen. Samtliga 48 ordinarie svar nådde naturligt stopp. Antal verifieringsrundor i frågeordning var 18, 7, 294, 71, 56 och 40 i samtliga armar. Medel per anrop utan uppvärmning och högsta observerade minne.

| RTX 5090 | Bygge | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Standard | 189,2 | 256,4 | 852,7 | 1030,1 | 30166 | 6438 / 21,52 |
| Full | Bonus | 186,7 | 256,0 | 858,7 | 1038,4 | 30162 | 6438 / 21,52 |
| 16 GB | Standard | 99,7 | 543,6 | 1680,2 | 2015,0 | 15278 | 1769 / 5,91 |
| 16 GB | Bonus | 99,6 | 541,6 | 1676,8 | 2008,6 | 15283 | 1769 / 5,91 |

Vid 16 GB sjönk antal hämtningar under generering från 170428 till 166096. Total svarstid minskade 6,4 ms i snitt. På Python kom synlig text 52 och 64 ms tidigare men på JSON 25 och 30 ms senare. Med full budget ökade svarstiden 8,3 ms. Detta test ändrar även kopieringsinställningen jämfört med adaptiv MTP. Ingen generell vinst som motiverar ny standard.

Referensens korta frågor på 57 och 46 token krävde vid 16 GB i snitt 17,81 GB hämtade expertvikter under inläsning och 7,23 GB under generering. Inläsningen tog 460,2 ms av 704,1 ms total svarstid. Med full budget var motsvarande siffror 2,98 GB, 1,25 GB och 173,8 ms av 306,8 ms. Detta är trafik per anrop. Nästa test gäller återanvändning av gemensamma promptdelar under 128 token.

### Två kontrollpunkter under 128 token

Kör `-Mode shortanchor -Binary <sökväg>`. Bara B sätter `M5_SHORT_ANCHOR=1` tillsammans med befintliga två kontrollpunkter och förgrening. För korta frågor sparas tillståndet efter den första och den andra naturliga gruppen. Ingen ny GPU-buffert behövs. Den sparade tokenföljden och gruppindelningen måste matcha vid återställning.

[76/76 matchande HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/short-anchor.json) med 32 genererade token. Testet använder token från två L32-passager. Under varje profil kan sex ändringar använda 48 i stället för 32 respektive 96 i stället för 64 token. Medel per anrop på just dessa sex fall. Toppminne för hela armen.

| RTX 5090 | Extra punkt | Token/s | Första data ms | Slut ms | Inlästa expertvikter GB | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Av | 148,7 | 94,6 | 305,7 | 0,83 | 30163 | 6438 / 21,52 |
| Full | På | 156,7 | 42,9 | 242,6 | 0,83 | 30054 | 6438 / 21,52 |
| 16 GB | Av | 86,5 | 303,5 | 671,5 | 11,88 | 15252 | 1769 / 5,91 |
| 16 GB | På | 83,0 | 94,6 | 473,6 | 3,17 | 15277 | 1769 / 5,91 |

Tidigare första data i alla tolv par. Övriga tolv fall per arm utan uppvärmning kontrollerade bland annat kortare prefix, identisk upprepning, förkortning, förlängning och ändring före första gränsen. Första data på dessa kontroller tog 173,5 → 166,1 ms med full budget och 343,6 → 344,5 ms vid 16 GB. En körordning och begränsad svarslängd. Behåll tillval tills kontroll mot kall inläsning och fullständiga chattsvar.

### Färdiga chattsvar med korta prefix

Kör `-Mode anchorchat` för [kontrollfrågor](measurements/m5-2026-12-21/codex-longtail/anchor-chat.json) och `anchordeeprev` följt av `anchordeep` för [längre gemensam inledning](measurements/m5-2026-12-21/codex-longtail/anchor-deep.json). Samma binär i alla armar. Kall innebär att promptcachen är avstängd, expertcachen är aktiv. A använder befintliga två kontrollpunkter. B lägger till `M5_SHORT_ANCHOR=1`. Samtliga 180 signaturer matchade inom respektive frågeuppsättning, inklusive första logits och genererade token. 162/162 anrop utöver uppvärmning gav synlig text och naturligt stopp. Alla träfflängder kontrollerades.

[Kontrollfall](measurements/m5-2026-12-21/codex-longtail/anchor-control.json) på 50, 73 och 98 token gav samma prefix i A och B. De sex följdfrågorna gav synlig text efter 151 → 144 ms vid full budget och 372 → 380 ms vid 16 GB. En ordning. Ingen extra träff.

[Längre gemensamma inledningar](measurements/m5-2026-12-21/codex-longtail/anchor-deep-pair.json) på frågor med 57, 88 och 108 token. Träffarna ökade från 32, 64 och 64 till 48, 80 och 96. Medel per anrop på sex följdfrågor i två ordningar, högsta minnesanvändning per arm. Full budget och 16 GB är två profiler på samma RTX 5090.

| Profil | Promptcache | Token/s | Första data ms | Synlig ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Kall | 183,8 | 250,0 | 343,4 | 353,4 | 30077 | 6438 / 21,52 |
| Full | A | 198,3 | 88,3 | 175,7 | 184,5 | 30056 | 6438 / 21,52 |
| Full | B | 195,1 | 41,5 | 129,7 | 139,2 | 30072 | 6438 / 21,52 |
| 16 GB | Kall | 85,9 | 695,5 | 893,3 | 908,1 | 15201 | 1769 / 5,91 |
| 16 GB | A | 86,0 | 290,2 | 487,3 | 502,2 | 15291 | 1769 / 5,91 |
| 16 GB | B | 88,5 | 120,8 | 316,0 | 329,1 | 15169 | 1769 / 5,91 |

B gav tidigare synlig text i 24/24 par mot A. Frågorna ändrar sista delen av samma meddelande. Resultatet gäller denna typ av redigering. Kontrollera även växling över 128 token och mellan olika samtal innan aktivering som standard.

### Samtalsbyten och gränsen vid 128 token

Kör `-Mode anchorcross -Binary <sökväg>`. [114/114 matchande signaturer](measurements/m5-2026-12-21/codex-longtail/anchor-cross.json) mot kall promptinläsning. Varje anrop använde en sekvens av token från L32 och genererade 32 token. Samma fråga före samtalsbytet, efter återgång och vid upprepning gav identiska signaturer. Efter återgång lästes frågan om, vid direkt upprepning återanvändes alla 106 token. Schemat 127 → 128 → 129 → 127 gav 0, 128 och 0 återanvända token vid de tre övergångarna. En förgrening vid 256 följd av en vid 128 återställde rätt tillstånd för båda.

Medel på de fem fallen per arm där B återanvände 96 token och A 64. Kall avser avstängd promptcache. Toppminne gäller hela armen. En körordning på RTX 5090.

| Profil | Cache | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---|
| Full | Kall | 159,6 | 494,0 | 694,4 | 29973 | 6438 / 21,52 |
| Full | A | 166,6 | 152,0 | 341,7 | 30067 | 6438 / 21,52 |
| Full | B | 172,2 | 83,1 | 266,4 | 30064 | 6438 / 21,52 |
| 16 GB | Kall | 93,8 | 947,6 | 1310,3 | 15090 | 1769 / 5,91 |
| 16 GB | A | 93,6 | 480,4 | 840,5 | 15281 | 1769 / 5,91 |
| 16 GB | B | 93,0 | 201,8 | 564,7 | 15264 | 1769 / 5,91 |

Tidigare första data i alla tio par. Behåll tillvalet medan längre redigeringar utvärderas. Qwen4 väljer mellan sparade tillstånd i Keep4. Kontrollera Mistrals verkliga träfflängder vid redigering i mitten av ett längre samtal innan fler kontrollpunkter reserveras.

### Redigeringar vid gränsen för bred inläsning

`-Mode longedit` använder följder av token från L32. [60/60 matchande signaturer](measurements/m5-2026-12-21/codex-longtail/long-edit.json) med 32 genererade token. Kall innebär avstängd promptcache. A använder befintlig cache. Expertcachen är aktiv i båda lägen. Två minnesbudgetar på en RTX 5090.

| Profil | Promptcache | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---|
| Full | Kall | 125,8 | 414,8 | 663,9 | 30086 | 6438 / 21,52 |
| Full | A | 131,0 | 421,3 | 660,0 | 30040 | 6438 / 21,52 |
| 16 GB | Kall | 75,3 | 884,6 | 1302,9 | 15084 | 1769 / 5,91 |
| 16 GB | A | 73,1 | 878,8 | 1307,3 | 15147 | 1769 / 5,91 |

Medel per anrop vid redigering av de sista 16 eller tillägg av 16 token på 384, 1024 och 4096 token. Toppminne för hela armen. Ingen av de sex ändringarna per profil återanvände prompttoken. Vid 383 token återanvändes däremot 256 av 350 gemensamma token. Exakta upprepningar gav full träff vid samtliga tre längder.

| Längd | Full upprepning ms | Full tillägg ms | 16 GB upprepning ms | 16 GB tillägg ms |
|---|---:|---:|---:|---:|
| 384 | 19,0 | 314,0 | 16,0 | 570,6 |
| 1024 | 22,6 | 412,3 | 25,7 | 652,0 |
| 4096 | 3,1 | 553,9 | 3,5 | 1434,4 |

Tider till första data med A. En mätning per kombination. Börja med tillägg på hela åttagrupper i den breda inläsningen. Kontrollera återställning av MTP, första logits, token och cachegränser innan beslut.

### Bred inläsning med 16 nya token

Kör `-Mode widecheck -Binary <sökväg>`. B använder `M5_WIDE_APPEND16=1` med befintliga återanvändningsflaggor. Endast ett tidigare brett prefix i hela grupper om åtta och ett tillägg på exakt 16 token får användas. Den sista sparade dolda raden paras ihop med första nya token för MTP. Den nya slutraden lämnas till genereringen.

[60/60 exakta HTTP-signaturer](measurements/m5-2026-12-21/codex-longtail/wide-check.json) även mot tidigare longedit. Samma antal och kontrollsumma för utkast inklusive sannolikheter i alla armar med fast MTP och kopiering avstängd. 32 genererade token. En mätning per kombination. A läser om hela frågan vid tillägg. B återanvände 384, 1024 respektive 4096 token. Genomsnitt per tillägg och högsta observerade minne för hela armen.

| RTX 5090 | Läge | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---|
| Full | A | 140,8 | 419,0 | 642,5 | 29971 | 6438 / 21,52 |
| Full | B | 140,8 | 73,3 | 297,1 | 29951 | 6438 / 21,52 |
| 16 GB | A | 79,0 | 882,2 | 1286,4 | 15189 | 1769 / 5,91 |
| 16 GB | B | 78,1 | 131,2 | 539,8 | 15088 | 1769 / 5,91 |

Med 4096 sparade token kom första data efter 540,9 → 68,0 ms med full budget och 1445,2 → 124,7 ms vid 16 GB. Tillvalet behöver fler längder, kedjade tillägg, ändrade prefix och adaptiv MTP före bredare användning.

### Kedjade tillägg i hela grupper

`-Mode widechain` prövar fast MTP med utkastkontroll. `-Mode wideauto` kör standardinställningarna i omvänd ordning. A läser om frågan. B använder `M5_WIDE_APPEND=1` tillsammans med upprepnings- och tilläggscache. Tidigare och ny längd måste vara delbara med åtta, prefixets token måste stämma exakt och tillägget måste vara 8–256 token. Tillvalet är av som standard.

Båda serierna gav 84/84 godkända HTTP-anrop. Samma indata, första logiter, utdata-ID och svarskanaler i båda serierna. Även utkastkontrollen matchade inom fast MTP. Varje kedja började vid 384 eller 4096 token och växte med 8, 24, 64, 128 och 256. Efter ett ändrat prefix och sedan tillägg på 7 och 1 läste motorn om frågan alla tre gångerna. Nästa 16 token gav cacheträff igen.

Tabellen visar medel för de tolv möjliga träffarna per variant, 32 genererade token per anrop. Första data avser HTTP-strömmen och kan inkludera resonemang. Toppminne gäller hela körningen. Båda profilerna kördes på samma RTX 5090. 16 GB är en total minnesgräns på 16384 MiB. Varje fall mättes en gång per variant. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-chain.json).

| MTP | Budget | Läge | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---|
| Fast | Full | A | 143,0 | 448,4 | 665,9 | 30059 | 6438 / 21,52 |
| Fast | Full | B | 144,4 | 134,5 | 349,9 | 30058 | 6438 / 21,52 |
| Fast | 16 GB | A | 77,7 | 1016,0 | 1417,5 | 15187 | 1769 / 5,91 |
| Fast | 16 GB | B | 77,8 | 266,6 | 667,0 | 15179 | 1769 / 5,91 |
| Adaptiv | Full | A | 147,8 | 445,2 | 655,6 | 29945 | 6438 / 21,52 |
| Adaptiv | Full | B | 172,3 | 137,1 | 320,7 | 29948 | 6438 / 21,52 |
| Adaptiv | 16 GB | A | 79,4 | 1013,4 | 1404,5 | 15096 | 1769 / 5,91 |
| Adaptiv | 16 GB | B | 78,0 | 268,7 | 666,9 | 15202 | 1769 / 5,91 |

### Ojämna tillägg

`-Mode wideodd` kör fast MTP med utkastkontroll och `-Mode wideoddauto` kör adaptiv MTP i omvänd ordning. B aktiverar `M5_WIDE_TAIL=1` med upprepningscache, tilläggscache och prefixankare. Efter en bred inläsning sparas tillståndet vid sista hela åttagruppen i det befintliga ankaret. Nästa anrop måste förlänga exakt samma tokenföljd. Motorn läser om den gamla resten tillsammans med de nya token om det bildar 1–32 hela grupper. De sista 0–7 token följer samma schema som vid omläsning. Övriga fall använder tidigare beteende.

Två kedjor från 384 och 4096 token växer med 9, 10, 11, 12, 13, 14, 15 och 20 token, följt av en ändring i prefixet och ett tillägg på 18. Alla åtta rester förekommer. 92/92 HTTP-anrop per serie matchade förväntad cachelängd, första logiter, utdata-ID och svarskanaler. Fast MTP matchade även utkastkontrollen.

Medel för 18 möjliga träffar per variant, en mätning per fall och 32 genererade token. Första data kan vara resonemang. Toppminne gäller hela körningen på RTX 5090, inklusive övrig användning. 16 GB simuleras med ett tak på 16384 MiB. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-odd.json).

| MTP | Budget | Läge | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---|
| Fast | Full | A | 150,1 | 455,7 | 663,2 | 29944 | 6438 / 21,52 |
| Fast | Full | B | 150,6 | 96,8 | 303,4 | 30023 | 6438 / 21,52 |
| Fast | 16 GB | A | 77,8 | 1038,0 | 1437,2 | 15069 | 1769 / 5,91 |
| Fast | 16 GB | B | 78,1 | 180,5 | 578,4 | 15230 | 1769 / 5,91 |
| Adaptiv | Full | A | 162,8 | 455,0 | 647,6 | 29950 | 6438 / 21,52 |
| Adaptiv | Full | B | 154,0 | 94,8 | 297,3 | 29951 | 6438 / 21,52 |
| Adaptiv | 16 GB | A | 80,6 | 1043,3 | 1429,1 | 15062 | 1769 / 5,91 |
| Adaptiv | 16 GB | B | 80,7 | 180,0 | 565,3 | 15062 | 1769 / 5,91 |

### Flerturschatt med synlig svarshistorik

`-Mode wideturn` och `-Mode wideturnrev` kör samma två svenska femtursdialoger i motsatt ordning mellan varianterna. Via `/v1/chat/completions` läggs det faktiska synliga svaret in i nästa anrop. Uppgifterna gäller lagerlistor med 32 eller 280 order. Första frågan har 461 respektive 3685 token. A använder befintlig cache, B lägger till `M5_WIDE_TAIL=1`. Adaptiv MTP, temperatur 0, en ström.

88/88 anrop har samma frågehash, första logiter, genererade token och svarskanaler mellan varianterna och båda körningarna. 80 svar nådde naturligt stopp. Åtta uppvärmningar hade en gräns på 32 token. Alla 32 följdfrågor i B återanvände föregående hela grupper. Jämförelsen avser likhet mot A. Faktasvaren har inte betygsatts.

Medel per variant över 16 följdfrågor inklusive upprepning. Första data kan vara resonemang. Synlig text mäts när första textfragmentet når HTTP-klienten. Toppminne gäller hela körningen på RTX 5090. 16 GB innebär en total gräns på 16384 MiB. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-turn.json).

| Budget | Läge | Token/s | Första data ms | Synlig text ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| full | A | 164,4 | 408,3 | 752,5 | 809,5 | 29960 | 6438 / 21,52 |
| full | B | 164,9 | 129,9 | 474,1 | 530,3 | 30083 | 6438 / 21,52 |
| 16 | A | 88,7 | 878,2 | 1506,5 | 1608,1 | 15203 | 1769 / 5,91 |
| 16 | B | 88,2 | 230,6 | 865,2 | 965,0 | 15241 | 1769 / 5,91 |

### Följdfrågor efter långa svar

`-Mode widelimit` och `-Mode widelimitrev` använder samma två svenska orderlistor och verklig svarshistorik. Modellen producerar först en tabell och senare en JSON-lista. Båda varianterna kör `M5_WIDE_TAIL=1`. A har gränsen 256 token i hela grupper och B aktiverar `M5_WIDE_LIMIT=1024`. De fyra berörda följdfrågorna per körning kräver 280 eller 664 token i hela grupper räknat från föregående gruppgräns. Själva taket 1024 prövas inte här.

88/88 anrop inklusive åtta uppvärmningar matchade mellan varianter och körordningar för frågehash, första logiter, genererade token och svarskanaler. Samtliga 80 ordinarie svar nådde naturligt stopp. Tabellen visar medel för de åtta berörda följdfrågorna per variant inklusive upprepning. Toppminne gäller hela körningen på RTX 5090 med 31300 eller 16384 MiB total budget. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-limit.json).

| Budget | Läge | Token/s | Första data ms | Synlig text ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| full | A | 140,0 | 416,3 | 557,1 | 567,5 | 29942 | 6438 / 21,52 |
| full | B | 142,7 | 219,7 | 356,3 | 366,7 | 30027 | 6438 / 21,52 |
| 16 | A | 82,8 | 918,6 | 1162,5 | 1178,6 | 15174 | 1769 / 5,91 |
| 16 | B | 83,3 | 452,5 | 694,7 | 710,9 | 15173 | 1769 / 5,91 |

Synlig text kom tidigare i 16/16 par efter de långa svaren. Över samtliga 20 ordinarie frågor per variant inklusive upprepning sjönk medeltiden till synlig text från 766 till 682 ms vid full budget och från 1399 till 1209 ms vid 16 GB. Tid till avslutad ström sjönk från 1581 till 1523 ms respektive från 3172 till 2982 ms. Genomsnittlig generering var 169,0 → 168,9 respektive 94,2 → 94,4 token/s.

### Cachegräns vid 1024 token

`-Mode wideedge` kör fast MTP med utkastkontroll och `-Mode wideedgeauto` kör adaptiv MTP i omvänd ordning. A läser om frågan. B använder `M5_WIDE_TAIL=1` och `M5_WIDE_LIMIT=1024`. Kedjorna startar vid 384 och 8192 token. Längderna räknas från senast sparade hela åttagrupp.

B återanvände prefixet vid 1024 och 1031 token, läste om vid 1032, återanvände efter omläsningen, läste om vid redigering och återanvände igen vid 1024. Båda körningarna klarade 60/60 anrop med rätt cachelängd, första logiter, utdata-ID och svarskanaler. Fast MTP matchade även utkastkontrollen.

Medel för de sex tilläggen med 1024 eller 1031 token per variant. 32 genererade token. Toppminne gäller hela serien på RTX 5090 med total gräns 31300 eller 16384 MiB. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-edge.json).

| MTP | Budget | Läge | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---|
| Fast | Full | A | 128,8 | 623,6 | 864,7 | 29939 | 6438 / 21,52 |
| Fast | Full | B | 132,3 | 435,1 | 670,2 | 30053 | 6438 / 21,52 |
| Fast | 16 GB | A | 78,8 | 2581,4 | 2976,6 | 15056 | 1769 / 5,91 |
| Fast | 16 GB | B | 79,2 | 708,3 | 1101,5 | 15056 | 1769 / 5,91 |
| Adaptiv | Full | A | 129,2 | 615,7 | 856,2 | 30051 | 6438 / 21,52 |
| Adaptiv | Full | B | 130,2 | 431,1 | 669,9 | 29935 | 6438 / 21,52 |
| Adaptiv | 16 GB | A | 78,8 | 2489,5 | 2884,9 | 15169 | 1769 / 5,91 |
| Adaptiv | 16 GB | B | 79,7 | 704,2 | 1094,3 | 15055 | 1769 / 5,91 |

### Långa tillägg i flera delar

`-Mode widepieces` kör fast MTP med utkastkontroll och `-Mode widepiecesauto` kör adaptiv MTP i omvänd ordning. A läser om hela frågan. B aktiverar `M5_WIDE_TAIL=1` och `M5_WIDE_LIMIT=8192`. Arbetsminnet beräknas utifrån hela historiken för attention och antalet nya rader för matrisoperationerna. Om tillägget behöver delas används befintlig `M5_FIT_PIECES`. Utkastaren ansluter till prefixet en gång.

Kedjan går från 8192 till 23577 token. Tilläggen är 1032, 2048, 4103, 8192 och 17 token räknat från föregående hela grupp. Därför ingår sju tidigare token när motorn läser 8192. Vid 16 GB delades 4096 hela rader i två delar och 8192 i tre delar med fast MTP respektive fyra med adaptiv MTP. Antalet delar beror på hur mycket utrymme expertcachen kan låna ut. Beräkningen i `loan_for` tar hänsyn till expertfördelningen mellan lagren. Testet isolerar inte orsaken till skillnaden mellan körningarna. Vid full budget rymdes varje tillägg i en del. Båda serierna gav 28/28 matchande frågor, första logiter, svarskanaler och utdata-ID. Fast MTP matchade också utkastkontrollen.

Medel för de fyra långa tilläggen per variant. En mätning per fall med 32 genererade token. Toppminne gäller hela serien på RTX 5090 med total gräns 31300 eller 16384 MiB. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-pieces.json).

| MTP | Budget | Läge | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---|
| Fast | Full | A | 122,6 | 941,1 | 1196,8 | 29936 | 6438 / 21,52 |
| Fast | Full | B | 132,2 | 570,1 | 806,5 | 29934 | 6438 / 21,52 |
| Fast | 16 GB | A | 76,6 | 5581,1 | 5988,5 | 15228 | 1769 / 5,91 |
| Fast | 16 GB | B | 76,1 | 1347,6 | 1758,4 | 15227 | 1769 / 5,91 |
| Adaptiv | Full | A | 157,7 | 947,3 | 1155,1 | 29937 | 6438 / 21,52 |
| Adaptiv | Full | B | 172,8 | 569,3 | 761,0 | 29939 | 6438 / 21,52 |
| Adaptiv | 16 GB | A | 74,8 | 5571,6 | 5988,6 | 15096 | 1769 / 5,91 |
| Adaptiv | 16 GB | B | 74,8 | 1492,4 | 1908,8 | 15054 | 1769 / 5,91 |

### Minnesmarginal vid tre delar

Samma två serier med `M5_TRACE_LOANS=1` i B. 56/56 matchade även föregående körning utan loggning för indata, första logiter, utdata-ID och svarskanaler. [Mätvärden och minnesbeslut](measurements/m5-2026-12-21/codex-longtail/wide-loan.json). Medel för fyra långa tillägg. Toppminne inkluderar övrig användning på RTX 5090.

| MTP | Budget | Läge | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---|
| Fast | Full | A | 123,6 | 936,0 | 1188,7 | 29935 | 6438 / 21,52 |
| Fast | Full | B | 132,5 | 576,1 | 811,8 | 29934 | 6438 / 21,52 |
| Fast | 16 GB | A | 76,3 | 5574,2 | 5982,8 | 15228 | 1769 / 5,91 |
| Fast | 16 GB | B | 76,2 | 1344,8 | 1754,6 | 15137 | 1769 / 5,91 |
| Adaptiv | Full | A | 157,1 | 939,4 | 1148,2 | 29937 | 6438 / 21,52 |
| Adaptiv | Full | B | 171,6 | 559,2 | 752,9 | 29938 | 6438 / 21,52 |
| Adaptiv | 16 GB | A | 74,6 | 5580,8 | 5998,9 | 15227 | 1769 / 5,91 |
| Adaptiv | 16 GB | B | 75,3 | 1500,7 | 1914,6 | 15226 | 1769 / 5,91 |

Med 23560 token i kontexten och 8192 rader att läsa fanns 745 platser att låna av 1769 vid 16 GB. En plats motsvarar 3342336 byte. För tre delar med högst 2736 rader behövdes 857284608 byte, avrundat till 257 platser. Mest saknades 487 experter i lager 15 med fast MTP och 489 i lager 22 med adaptiv MTP. Det gav 744 respektive 746 platser totalt. Den andra körningen saknade alltså en plats och valde fyra delar. Detta förklarar beslutet för de två givna cachetillstånden. Det isolerar inte MTP som orsak till hur experterna fördelades.

### Begränsat arbetsminne för GDP

`-Mode widecap` och `-Mode widecapauto` jämför samma långa kedja med återanvändning i båda varianterna. B aktiverar `M5_GQ_CAP=1`. Om första minnesförfrågan misslyckas krymper GDP-bufferten till delens avrundade radantal när det är mindre än 4096. Ett explicit `M5_GQ` har företräde. 56/56 HTTP-anrop matchade referensens frågor, första logiter, genererade token och svarskanaler. Fast MTP matchade även utkastkontrollen.

Medel för sex anrop per variant efter uppvärmning, 32 genererade token. De två 8192-kolumnerna visar första data i ms vid inläsning från början respektive tillägg. Toppminne gäller hela serien på RTX 5090 med total gräns 31300 eller 16384 MiB. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-cap.json).

| MTP | Budget | Läge | Token/s | Första data ms | Slut ms | Start 8192 | Tillägg 8192 | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Fast | Full | A | 126,4 | 513,8 | 761,1 | 703 | 729 | 30139 | 6438 / 21,52 |
| Fast | Full | B | 129,7 | 511,3 | 752,5 | 689 | 719 | 29938 | 6438 / 21,52 |
| Fast | 16 GB | A | 74,7 | 1401,1 | 1818,1 | 2869 | 2336 | 15065 | 1769 / 5,91 |
| Fast | 16 GB | B | 75,2 | 1298,2 | 1712,0 | 2236 | 2329 | 15235 | 1769 / 5,91 |
| Adaptiv | Full | A | 155,5 | 508,0 | 727,5 | 688 | 701 | 29938 | 6438 / 21,52 |
| Adaptiv | Full | B | 155,3 | 509,8 | 729,4 | 713 | 693 | 29940 | 6438 / 21,52 |
| Adaptiv | 16 GB | A | 73,5 | 1499,3 | 1924,0 | 2862 | 2966 | 15056 | 1769 / 5,91 |
| Adaptiv | 16 GB | B | 73,3 | 1289,9 | 1715,3 | 2226 | 2320 | 15057 | 1769 / 5,91 |

Med adaptiv MTP vid 16 GB krävde tre delar 195 arbetsplatser plus 489 expertplatser, vilket lämnade 61 platser lediga. Inläsningen gick från fyra till tre delar både vid start och vid tillägget. Vid full budget rymdes hela tillägget redan i en del. En körning per variant ger inget säkert besked om små skillnader i genereringshastighet.

### Två delar med mindre GDP-grupper

`-Mode widehalf` och `-Mode widehalfauto` jämför samma långa kedja med `M5_GQ_CAP=1` i båda varianterna. B prövar även `M5_GQ_HALF=1`. Om utrymmet fortfarande är otillräckligt körs GDP i grupper om 2048 rader före nästa försök att dela upp inläsningen. Ett explicit `M5_GQ` har företräde. 56/56 HTTP-anrop matchade tidigare referens för indata, första logiter, genererade token och svarskanaler. Fast MTP matchade även utkastkontrollen mellan A och B.

Medel för sex anrop per variant efter uppvärmning, 32 genererade token. De två 8192-kolumnerna visar första data i ms vid inläsning från början respektive tillägg. Toppminne gäller hela serien på RTX 5090 med total gräns 31300 eller 16384 MiB. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-half.json).

| MTP | Budget | Läge | Token/s | Första data ms | Slut ms | Start 8192 | Tillägg 8192 | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Fast | Full | A | 129,0 | 516,2 | 758,5 | 708 | 714 | 30116 | 6438 / 21,52 |
| Fast | Full | B | 129,2 | 510,5 | 752,8 | 707 | 705 | 29937 | 6438 / 21,52 |
| Fast | 16 GB | A | 75,6 | 1301,0 | 1712,8 | 2247 | 2351 | 15059 | 1769 / 5,91 |
| Fast | 16 GB | B | 75,6 | 973,2 | 1384,9 | 1618 | 1664 | 15228 | 1769 / 5,91 |
| Adaptiv | Full | A | 155,9 | 515,9 | 733,4 | 702 | 702 | 29937 | 6438 / 21,52 |
| Adaptiv | Full | B | 158,4 | 502,9 | 713,0 | 706 | 691 | 29935 | 6438 / 21,52 |
| Adaptiv | 16 GB | A | 74,2 | 1293,2 | 1714,3 | 2235 | 2336 | 15052 | 1769 / 5,91 |
| Adaptiv | 16 GB | B | 73,5 | 968,2 | 1392,4 | 1605 | 1673 | 15056 | 1769 / 5,91 |

Vid 16 GB rymdes 4096 hela rader i en del och 8192 i två. Vid full budget rymdes redan hela tillägget. En mätning per variant och fall ger begränsad precision för små skillnader.

### Standardprofil och mindre GDP-grupper vid 32k

`-Mode vram` använder automatisk expertcache. `-VramVariant half` och `-VramVariant halfReverse` låser kapaciteten per profil och kör samma frågor i samma ordning för A och B inom respektive serie. Den andra serien vänder både frågeordningen efter uppvärmning och ordningen mellan varianterna. A är ordinarie inläsning. B lägger till `M5_GQ_CAP=1` och `M5_GQ_HALF=1`. Standard och A har olika kapacitet och ska särredovisas.

60/60 anrop matchade för frågehash, första logiter, utdata-ID, svarskanaler, stoppskäl och svarslängd. Inga cacheträffar för tidigare frågor. Två mätningar per rad efter uppvärmning, 512 genererade token för de korta fallen och 64 efter 32368 inlästa token. Toppminne gäller hela serien inklusive övrig användning på RTX 5090, total gräns 31300 eller 16384 MiB. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/vram-gdp.json).

| Budget | Variant | Fråga | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---|
| full | standard | conv | 170,7 | 165,6 | 3151,1 | 30761 | 6670 / 22,29 |
| full | standard | prose | 171,3 | 170,1 | 3140,9 | 30761 | 6670 / 22,29 |
| full | standard | struct | 206,1 | 449,1 | 2916,6 | 30761 | 6670 / 22,29 |
| full | standard | 32k | 105,1 | 1884,4 | 2483,8 | 30761 | 6670 / 22,29 |
| full | a | conv | 169,8 | 166,1 | 3165,8 | 29845 | 6438 / 21,52 |
| full | a | prose | 174,4 | 183,1 | 3100,8 | 29845 | 6438 / 21,52 |
| full | a | struct | 196,9 | 465,2 | 3048,5 | 29845 | 6438 / 21,52 |
| full | a | 32k | 101,3 | 1875,8 | 2497,8 | 29845 | 6438 / 21,52 |
| full | b | conv | 177,3 | 169,9 | 3042,5 | 30018 | 6438 / 21,52 |
| full | b | prose | 173,4 | 182,3 | 3116,5 | 30018 | 6438 / 21,52 |
| full | b | struct | 212,0 | 448,3 | 2848,8 | 30018 | 6438 / 21,52 |
| full | b | 32k | 105,8 | 1872,8 | 2468,3 | 30018 | 6438 / 21,52 |
| 16 | standard | conv | 96,2 | 398,4 | 5688,4 | 15705 | 2001 / 6,69 |
| 16 | standard | prose | 105,9 | 247,1 | 5050,7 | 15705 | 2001 / 6,69 |
| 16 | standard | struct | 100,8 | 757,3 | 5803,7 | 15705 | 2001 / 6,69 |
| 16 | standard | 32k | 70,2 | 3012,2 | 3909,8 | 15705 | 2001 / 6,69 |
| 16 | a | conv | 92,1 | 406,7 | 5934,4 | 15140 | 1769 / 5,91 |
| 16 | a | prose | 102,3 | 257,0 | 5232,5 | 15140 | 1769 / 5,91 |
| 16 | a | struct | 97,5 | 768,5 | 5983,5 | 15140 | 1769 / 5,91 |
| 16 | a | 32k | 68,0 | 11187,1 | 12112,6 | 15140 | 1769 / 5,91 |
| 16 | b | conv | 91,4 | 408,0 | 5976,9 | 15142 | 1769 / 5,91 |
| 16 | b | prose | 100,2 | 248,4 | 5326,2 | 15142 | 1769 / 5,91 |
| 16 | b | struct | 95,8 | 765,4 | 6076,0 | 15142 | 1769 / 5,91 |
| 16 | b | 32k | 68,1 | 6315,5 | 7240,2 | 15142 | 1769 / 5,91 |

### GDP vid standardens uppmätta kapacitet

`-Mode vram -VramVariant matched` och `matchedReverse` håller 2001 respektive 6670 expertplatser konstanta, samma som vid föregående standardmätning. A använder standardens inläsning och B lägger till `M5_GQ_CAP=1` och `M5_GQ_HALF=1`. Samma RTX 5090 med total gräns 16384 eller 31300 MiB. Två mätningar per rad med omvänd ordning mellan serierna. Två ofullständiga serier uteslöts när tillgänglig kapacitet ändrades. Inför sista körningen fick testskriptet möjlighet att starta om en server vid kapacitetsfel före mätning. Binär, indata och mätkod var desamma. 40/40 anrop matchade även föregående standardtest för indata, första logiter, utdata-ID, svarskanaler, stoppskäl och svarslängd. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/vram-matched.json).

| Budget | Variant | Fråga | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---|
| full | a | conv | 173,1 | 159,3 | 3103,1 | 30601 | 6670 / 22,29 |
| full | a | prose | 176,6 | 160,1 | 3042,1 | 30601 | 6670 / 22,29 |
| full | a | struct | 213,8 | 455,4 | 2837,6 | 30601 | 6670 / 22,29 |
| full | a | 32k | 101,1 | 1887,0 | 2513,0 | 30601 | 6670 / 22,29 |
| full | b | conv | 174,5 | 158,9 | 3078,7 | 30599 | 6670 / 22,29 |
| full | b | prose | 176,1 | 169,9 | 3061,4 | 30599 | 6670 / 22,29 |
| full | b | struct | 203,2 | 468,8 | 2971,4 | 30599 | 6670 / 22,29 |
| full | b | 32k | 103,9 | 1895,6 | 2501,6 | 30599 | 6670 / 22,29 |
| 16 | a | conv | 96,7 | 384,8 | 5647,7 | 15721 | 2001 / 6,69 |
| 16 | a | prose | 105,1 | 249,6 | 5092,5 | 15721 | 2001 / 6,69 |
| 16 | a | struct | 100,5 | 775,4 | 5832,6 | 15721 | 2001 / 6,69 |
| 16 | a | 32k | 68,3 | 3023,4 | 3946,1 | 15721 | 2001 / 6,69 |
| 16 | b | conv | 95,2 | 400,2 | 5746,1 | 15898 | 2001 / 6,69 |
| 16 | b | prose | 104,8 | 253,0 | 5106,4 | 15898 | 2001 / 6,69 |
| 16 | b | struct | 100,8 | 765,2 | 5808,1 | 15898 | 2001 / 6,69 |
| 16 | b | 32k | 69,5 | 3032,3 | 3938,6 | 15898 | 2001 / 6,69 |

Med 32368 token behövde båda varianterna tre delar vid 16 GB och en del vid full budget. För två delar på 16184 rader krävdes 1913581568 byte arbetsminne även med mindre GDP-grupper. Det motsvarar 573 expertplatser före bufferten för saknade experter. Ingen påvisad tidsvinst vid dessa kapaciteter.

### Tillfälligt lån av fler expertplatser

`-Mode vram -VramVariant matchedLoan` och `matchedLoanReverse` jämför standarden A mot B med `M5_EXTRA_LOAN=1`. När den vanliga gränsen inte räcker får inläsning med en buffert och `AS_NEEDED` tillfälligt låna upp till 128 extra platser. Motorn kontrollerar att antalet platser återställs före generering. Innehållet i de lånade platserna hämtas vid behov.

Två mätningar per rad med omvänd ordning mellan serierna. RTX 5090 med total gräns 16384 eller 31300 MiB. 40/40 anrop matchade även föregående standardtest för indata, första logiter, utdata-ID, svarskanaler, stoppskäl och svarslängd. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/vram-loan.json).

| Budget | Variant | Fråga | Token/s | Första data ms | Slut ms | Topp MiB | Platser / GB |
|---|---|---|---:|---:|---:|---:|---|
| full | a | conv | 171,1 | 162,9 | 3140,9 | 30594 | 6670 / 22,29 |
| full | a | prose | 176,9 | 165,5 | 3042,6 | 30594 | 6670 / 22,29 |
| full | a | struct | 215,6 | 454,1 | 2817,6 | 30594 | 6670 / 22,29 |
| full | a | 32k | 105,3 | 1877,0 | 2475,2 | 30594 | 6670 / 22,29 |
| full | b | conv | 173,9 | 162,3 | 3095,2 | 30701 | 6670 / 22,29 |
| full | b | prose | 175,5 | 166,6 | 3066,8 | 30701 | 6670 / 22,29 |
| full | b | struct | 205,9 | 458,1 | 2927,7 | 30701 | 6670 / 22,29 |
| full | b | 32k | 101,3 | 1868,0 | 2491,4 | 30701 | 6670 / 22,29 |
| 16 | a | conv | 95,8 | 382,0 | 5697,8 | 15826 | 2001 / 6,69 |
| 16 | a | prose | 105,2 | 241,7 | 5077,5 | 15826 | 2001 / 6,69 |
| 16 | a | struct | 100,4 | 752,8 | 5819,5 | 15826 | 2001 / 6,69 |
| 16 | a | 32k | 70,2 | 3034,6 | 3931,5 | 15826 | 2001 / 6,69 |
| 16 | b | conv | 98,9 | 377,9 | 5523,1 | 15820 | 2001 / 6,69 |
| 16 | b | prose | 105,1 | 247,5 | 5092,9 | 15820 | 2001 / 6,69 |
| 16 | b | struct | 101,2 | 750,7 | 5776,0 | 15820 | 2001 / 6,69 |
| 16 | b | 32k | 68,2 | 2346,8 | 3271,4 | 15820 | 2001 / 6,69 |

Med 32368 token gick inläsningen vid 16 GB från tre delar till två. Vid full budget rymdes hela frågan redan i en del. Endast 64 token genererades efter den långa frågan. Ett längre svar behövs för att bedöma effekten av att tidigare lagrade experter kan behöva hämtas igen.

### Längre svar efter 32k

`-Mode vram -VramVariant matchedLoan384` och `matchedLoan384Reverse` jämför standarden A mot B med `M5_EXTRA_LOAN=1`. Samma 32368 token som i förra testet följs av 384 genererade token. 40/40 anrop matchade mellan varianter och körordningar för indata, första logiter, utdata-ID, svarskanaler, stoppskäl och svarslängd. Varje långt svar kontrollerades för 384 tidsstämplar i rätt ordning. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/vram-loan384.json).

Medel över två långa svar per rad. Första data och slut mäts vid HTTP-klienten. Intervallen mellan token mäts i motorn. Expertdata avser räknade hämtningar under generering multiplicerade med expertstorleken. Toppminne gäller hela serien på RTX 5090 med total gräns 31300 eller 16384 MiB.

| Profil | Token/s | Första data ms | Slut ms | 1–64 ms | 64–384 ms | Expertdata GB | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| full-a | 130,8 | 1884,7 | 4814,1 | 602,6 | 2326,8 | 29,62 | 30595 | 6670 / 22,29 |
| full-b | 133,3 | 1861,7 | 4733,5 | 601,1 | 2270,7 | 29,70 | 30693 | 6670 / 22,29 |
| 16-a | 82,3 | 3026,1 | 7677,7 | 890,7 | 3760,7 | 123,75 | 15724 | 2001 / 6,69 |
| 16-b | 82,5 | 2343,9 | 6984,1 | 885,7 | 3754,4 | 127,68 | 15787 | 2001 / 6,69 |

Vid 16 GB använde första paret 233 rundor och 128400 expertval vardera. Antalet hämtningar var 38237 respektive 38245. I omvänd ordning använde A 268 rundor och 120390 val mot B:s 233 rundor och 128400 val. Skillnaden i experttrafik går därför inte att tillskriva lånet ensamt. Vid full budget aktiverades inget utökat lån.

### Fast MTP efter 32k

`-Mode vram -VramVariant matchedLoan384Fixed` och `matchedLoan384FixedReverse` upprepar föregående jämförelse med `--spec-fixed 1 --copy-min 0` och `M5_DRAFT_CHECK=1`. B har `M5_EXTRA_LOAN=1`. Alla 40 anrop matchade tidigare referenssignaturer. Utkasten matchade mellan profiler, varianter och ordningar med fast MTP. Samtliga åtta långa svar gav 384 token på 225 rundor med 128250 expertval. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/vram-loan384fixed.json).

16 GB gav 38054 hämtningar i båda fallen i första paret. I omvänd ordning gav B cirka 0,10 GB mer experttrafik under generering. Första data kom 689 respektive 677 ms tidigare och hela svaret blev klart 650 respektive 673 ms tidigare. Vinsten kommer från inläsningen i två delar i stället för tre. Behåll som tillval tills kombinationen med konversationscache är mätt.

Medel för två långa svar per rad, toppminne för hela serien. Samma enheter och mätpunkter som ovan.

| Profil | Token/s | Första data ms | Slut ms | 1–64 ms | 64–384 ms | Expertdata GB | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| full-a | 134,8 | 1869,3 | 4710,8 | 570,2 | 2271,2 | 29,17 | 30586 | 6670 / 22,29 |
| full-b | 134,6 | 1865,3 | 4709,5 | 575,0 | 2269,2 | 29,17 | 30732 | 6670 / 22,29 |
| 16-a | 85,2 | 3027,5 | 7526,7 | 825,8 | 3673,5 | 126,97 | 15705 | 2001 / 6,69 |
| 16-b | 84,7 | 2344,6 | 6865,6 | 832,4 | 3688,6 | 127,02 | 15850 | 2001 / 6,69 |

### Expertlån med konversationscache

`-Mode widehalf -VramVariant extraLoan` och `-Mode widehalfauto -VramVariant extraLoan` kör fast respektive adaptiv MTP i motsatt ordning. Både A och B använder `M5_WIDE_TAIL=1`, gräns 8192, `M5_GQ_CAP=1` och `M5_GQ_HALF=1`. B får dessutom `M5_EXTRA_LOAN=1`. 56/56 HTTP-anrop inklusive uppvärmning matchade tidigare referenssignaturer. Varje svar stoppades efter 32 token. [Mätvärden och minnesplaner](measurements/m5-2026-12-21/codex-longtail/wide-extra-loan.json).

Medel över de två MTP-lägena. Start, tillägg och nästa anger ms till första data för första 8192 token, ytterligare 8192 efter 15368 återanvända och 17 efter 23560 återanvända. Slut och token/s gäller tillägget. Topp avser hela serien på RTX 5090.

| Profil | Start ms | Tillägg ms | Slut ms | Token/s | Nästa ms | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---|
| full-a | 694,5 | 704,6 | 997,5 | 106,2 | 89,4 | 29938 | 6438 / 21,52 |
| full-b | 696,5 | 714,7 | 1007,7 | 106,0 | 88,8 | 29938 | 6438 / 21,52 |
| 16-a | 1618,1 | 1662,7 | 2134,7 | 65,7 | 151,4 | 15204 | 1769 / 5,91 |
| 16-b | 961,0 | 982,3 | 1460,6 | 64,8 | 165,9 | 15056 | 1769 / 5,91 |

Med 1769 platser fick B plats med 8192 rader i en del i båda lägena. A behövde två. Första data för tillägget kom 41 % tidigare. Den korta följdfrågan tog i snitt 14,5 ms längre. Full budget behövde bara en del redan i A. Urvalet är för litet för att avgöra små skillnader. Behåll tillvalet och kontrollera större expertcache innan beslut om standard.

### Expertlån med större expertcache och historik

`-Mode widehalf` och `-Mode widehalfauto` med `-VramVariant matchedExtraLoan` upprepar föregående jämförelse med större expertcache. Fyra starter med historik gav 6641 av 6670 begärda platser före mätning. Därför används 6612 respektive 1943 platser. En start med 1914 platser gjordes om före mätning. 56/56 anrop matchade tidigare referens. Samma enheter och två MTP-lägen som ovan. [Mätvärden och minnesplaner](measurements/m5-2026-12-21/codex-longtail/wide-matched-extra-loan.json).

| Profil | Start ms | Tillägg ms | Slut ms | Token/s | Nästa ms | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---|
| full-a | 692,5 | 708,2 | 1000,0 | 106,5 | 83,1 | 30608 | 6612 / 22,1 |
| full-b | 676,8 | 697,5 | 973,4 | 112,3 | 79,2 | 30494 | 6612 / 22,1 |
| 16-a | 950,8 | 973,7 | 1432,4 | 67,6 | 160,1 | 15784 | 1943 / 6,49 |
| 16-b | 948,6 | 970,9 | 1432,1 | 67,2 | 154,7 | 15612 | 1943 / 6,49 |

Båda 8192-läsningarna rymdes i en del i alla åtta processer. Loggarna visar ordinarie gräns för lån även i B. Tidsskillnaderna kan därför inte tillskrivas ett större lån. Vinsten på 41 % i föregående test gäller den mindre cachen. Behåll tillvalet.

### Redigering vid cachegränsen

`-Mode wideedit` och `-Mode wideeditauto` kör fast och adaptiv MTP i motsatt ordning med samma binär. B lägger till `M5_WIDE_EDIT=1` till A:s `M5_WIDE_TAIL=1` med aktiverad prefix- och grencache. Sparat tillstånd täcker hela grupper om åtta. B jämför alla token fram till gränsen och läser om allt efter den när minst en ny hel grupp kan behandlas. Qwen4 jämför också hela den sparade nyckeln i Keep4. Mistrals gruppgräns och återanslutning av utkastaren är modellspecifika.

200/200 HTTP-anrop inklusive uppvärmning matchade för indata, första logiter, utdata-ID, svarskanaler, längd och stopp. Utkasten matchade med fast MTP. Ändringar i det sparade prefixet gav noll återanvändning. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-edit-boundary.json).

Medel över 16 riktade ändringar per rad, åtta per MTP-läge. De ersätter 1–7 token efter gränsen och förlänger indata. Första data och slut mäts vid HTTP-klienten, svaren begränsas till 32 token. Toppminne gäller hela serien på RTX 5090.

| Profil | Starthistorik | Första data ms | Slut ms | Token/s | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---|
| full-a | 384 | 330,6 | 534,4 | 153,2 | 30060 | 6438 / 21,52 |
| full-a | 8192 | 670,3 | 889,0 | 144,0 | 30060 | 6438 / 21,52 |
| full-b | 384 | 91,0 | 297,2 | 151,1 | 30061 | 6438 / 21,52 |
| full-b | 8192 | 105,7 | 319,1 | 146,3 | 30061 | 6438 / 21,52 |
| 16-a | 384 | 605,1 | 1007,2 | 77,3 | 15177 | 1769 / 5,91 |
| 16-a | 8192 | 3215,0 | 3616,3 | 77,4 | 15177 | 1769 / 5,91 |
| 16-b | 384 | 185,0 | 592,7 | 76,4 | 15179 | 1769 / 5,91 |
| 16-b | 8192 | 200,3 | 603,4 | 77,2 | 15179 | 1769 / 5,91 |

Alla 64 par gav både första data och slut tidigare med B. Vid 16 GB delades flera omläsningar av den långa historiken upp i fem delar med 1769 platser. Referensen använder varken utökat lån eller mindre GDP-grupper. Resultatet gäller dessa riktade redigeringar. Frekvensen i vanlig chatt är ännu inte mätt.

### Svenska chattredigeringar

`-Mode editchat` och `-Mode editchatrev` använder samma binär i motsatt ordning med adaptiv MTP och `M5_WIDE_TAIL=1`. B aktiverar `M5_WIDE_EDIT=1`. `M5_TRACE_PREFIX=1` loggar längderna före och efter formateringens första avvikelse utan att skriva ut innehåll. Fyra listor med 32, 81, 158 och 270 ordrar ger vardera en fråga, ett tillägg, en omskrivning, ett nytt tillägg och en följdfråga med det faktiska svaret i historiken.

168/168 HTTP-anrop inklusive uppvärmning matchade för indata, första logiter, utdata-ID, svarskanaler, längd och stopp. Alla 160 mätfrågor gav synlig text och naturligt stopp. Medel per anrop, tider i ms. Första data kan vara resonemang. Toppminne gäller hela serien på RTX 5090. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-edit-chat.json).

| Profil | Urval | Träffar | Första data | Synlig text | Slut | Token/s | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---|
| full-a | Förtydliganden | 0/16 | 396,5 | 527,4 | 537,2 | 157,1 | 30063 | 6438 / 21,52 |
| full-a | Alla | 8/40 | 341,7 | 508,6 | 529,5 | 164,1 | 30063 | 6438 / 21,52 |
| full-b | Förtydliganden | 12/16 | 164,7 | 295,1 | 305,0 | 157,3 | 30067 | 6438 / 21,52 |
| full-b | Alla | 20/40 | 247,5 | 414,3 | 435,4 | 163,9 | 30067 | 6438 / 21,52 |
| 16-a | Förtydliganden | 0/16 | 752,0 | 998,4 | 1012,7 | 85,4 | 15068 | 1769 / 5,91 |
| 16-a | Alla | 8/40 | 646,0 | 976,5 | 1012,4 | 85,7 | 15068 | 1769 / 5,91 |
| 16-b | Förtydliganden | 12/16 | 286,9 | 527,7 | 545,5 | 86,0 | 15179 | 1769 / 5,91 |
| 16-b | Alla | 20/40 | 460,9 | 782,9 | 822,2 | 86,7 | 15179 | 1769 / 5,91 |

I sex av åtta olika förtydliganden ändrades bara en avslutande token utanför sparad gräns. I två låg den i det sparade prefixet. Samtliga fyra omskrivningar skilde sig från och med den 29:e token räknat från slutet. Följdfrågorna gav träff i båda varianterna. Det här är ett konstruerat arbetsflöde med korta svar. Träffandelen beskriver just detta urval.

### Tidigare kontrollpunkt för omskrivningar

`-Mode branchchatrev` och `-Mode branchchat` upprepar orderfrågorna med `M5_WIDE_EDIT=1` i båda varianterna. B använder dessutom `M5_WIDE_BRANCH=1`. Motorn sparar tillståndet 32 token före den sista hela gruppens slut vid en ny lång läsning om den sista GDP-delen har minst 40 rader. Bara den sista GDP-beräkningen delas. Historiken för konvolutionen, GDP-tillståndet och den dolda raden för utkastaren lagras i den redan reserverade bufferten för en andra kontrollpunkt. Detta kräver `M5_TWO_ANCHORS=1`, grencache och `M5_WIDE_TAIL=1`. En träff kräver ett identiskt prefix och att tillägget ryms inom gränsen. Den senaste användbara kontrollpunkten prioriteras.

168/168 HTTP-anrop inklusive uppvärmning matchade föregående signaturer. Alla 160 mätfrågor gav synlig text och naturligt stopp. Tider i ms per anrop på RTX 5090. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-branch-chat.json).

| Profil | Urval | Träffar | Första data | Synlig text | Slut | Token/s | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---|
| full-a | Första fråga | 0/8 | 405,4 | 578,9 | 609,2 | 161,4 | 30063 | 6438 / 21,52 |
| full-a | Omskrivning | 0/8 | 408,8 | 596,6 | 640,8 | 163,7 | 30063 | 6438 / 21,52 |
| full-a | Alla | 20/40 | 252,4 | 419,6 | 440,3 | 164,0 | 30063 | 6438 / 21,52 |
| full-b | Första fråga | 0/8 | 401,1 | 574,0 | 602,7 | 163,2 | 29949 | 6438 / 21,52 |
| full-b | Omskrivning | 8/8 | 174,4 | 360,9 | 405,5 | 164,1 | 29949 | 6438 / 21,52 |
| full-b | Alla | 32/40 | 190,8 | 357,0 | 377,3 | 165,0 | 29949 | 6438 / 21,52 |
| 16-a | Första fråga | 0/8 | 754,9 | 1075,6 | 1136,4 | 86,3 | 15177 | 1769 / 5,91 |
| 16-a | Omskrivning | 0/8 | 748,4 | 1108,3 | 1197,4 | 85,1 | 15177 | 1769 / 5,91 |
| 16-a | Alla | 20/40 | 458,1 | 779,6 | 819,7 | 86,6 | 15177 | 1769 / 5,91 |
| 16-b | Första fråga | 0/8 | 755,9 | 1081,9 | 1135,9 | 86,6 | 15137 | 1769 / 5,91 |
| 16-b | Omskrivning | 8/8 | 289,9 | 654,0 | 742,8 | 84,5 | 15137 | 1769 / 5,91 |
| 16-b | Alla | 32/40 | 345,6 | 670,8 | 709,2 | 86,3 | 15137 | 1769 / 5,91 |

I båda ordningarna fick B sex ytterligare träffar på 20 frågor. De fyra omskrivningarna och de två tidigare missade förtydligandena återanvände 424–3512 token. För den första frågan ändrades tiden till synlig text med +6,3 ms vid 16 GB och −4,9 ms vid full budget. Åtta första frågor per rad är för få för att dra slutsatser om små skillnader. Behåll som tillval.

### Långa gränsfall för tidigare kontrollpunkt

`-Mode widebranch` och `-Mode widebranchauto` jämför fast och adaptiv MTP i motsatt ordning. B lägger till `M5_WIDE_BRANCH=1`. Båda använder `M5_WIDE_TAIL=1`, `M5_WIDE_EDIT=1`, `M5_GQ_CAP=1`, `M5_GQ_HALF=1` och `M5_EXTRA_LOAN=1`. 248/248 HTTP-anrop inklusive uppvärmning matchade för indata, första logiter, utdata-ID, svarskanaler, längd och stopp. Utkasten matchade också med fast MTP. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/wide-branch-boundary.json).

Fyra startlängder på 512, 4096, 8192 och 24000 hela token plus fem per start. Vid träff förkortas frågan, utökas till 256 hela token och sju till, eller redigeras igen efter en omläsning. En ändring i sista sparade token, ett tillägg på 264 token och en för kort sista GDP-del gav alla omläsning. Fyra av sju fall per startlängd fick träff i B. A läste om samtliga. Tider i ms per anrop på RTX 5090 med 32 svarstoken. Toppminne gäller hela serien. Urvalet 24k avser de fyra fallen med träff i B. Alla omfattar även missar och nya starter, utom uppvärmningen.

| Profil | Urval | Träffar | Första data | Slut | Token/s | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---|
| full-a | 24k träffar | 0/8 | 1431,3 | 1683,1 | 123,9 | 30058 | 6438 / 21,52 |
| full-a | Alla | 0/60 | 747,3 | 983,6 | 132,3 | 30058 | 6438 / 21,52 |
| full-b | 24k träffar | 8/8 | 155,2 | 379,5 | 147,3 | 30059 | 6438 / 21,52 |
| full-b | Alla | 32/60 | 421,5 | 641,9 | 146,2 | 30059 | 6438 / 21,52 |
| 16-a | 24k träffar | 0/8 | 2841,9 | 3264,7 | 73,6 | 15172 | 1769 / 5,91 |
| 16-a | Alla | 0/60 | 1292,7 | 1701,9 | 76,3 | 15172 | 1769 / 5,91 |
| 16-b | 24k träffar | 8/8 | 296,8 | 717,2 | 74,0 | 15172 | 1769 / 5,91 |
| 16-b | Alla | 32/60 | 735,8 | 1145,3 | 76,2 | 15172 | 1769 / 5,91 |

64 förväntade träffar och inga felaktiga träffar. Vid 16 GB lästes 24000 hela token i tre delar i referensen. Den tidigare kontrollpunkten fungerade även efter denna uppdelning. Måttet token/s gäller korta svar och varierar med MTP-läge. Behåll tillvalet och mät den samlade effekten vid större expertcache.

### Samlad chattmätning med större expertcache

`-Mode branchchat` och `-Mode branchchatrev` med `-VramVariant matchedChat` kör samma svenska orderfrågor i två ordningar. A använder standardinställningarna för en ström utan sparad historik. B använder `matched_chat` i `bench/m5_vram.py` med två kontrollpunkter, korta prefix, tillägg på upp till 1024 hela token, redigeringar, tidigare GDP-tillstånd, anpassad GDP-grupp och utökat lån vid behov. Båda använder adaptiv MTP och samma expertkapacitet. Resultatet visar den samlade effekten. Alla tillval behöver inte aktiveras av just dessa indata.

168/168 HTTP-anrop inklusive uppvärmning matchade tidigare signaturer. Alla 160 mätfrågor gav synlig text och naturligt stopp. Tider i ms per anrop på RTX 5090. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/matched-branchchat.json).

| Profil | Urval | Träffar | Första data | Synlig text | Slut | Token/s | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full-a | Start | 0/8 | 396,2 | 567,8 | 597,9 | 162,9 | 30519 | 6612 / 22,1 |
| full-a | Ändring | 0/24 | 390,2 | 539,5 | 560,8 | 159,4 | 30519 | 6612 / 22,1 |
| full-a | Följdfråga | 0/8 | 385,9 | 598,5 | 607,5 | 180,6 | 30519 | 6612 / 22,1 |
| full-a | Alla | 0/40 | 390,5 | 556,9 | 577,5 | 164,3 | 30519 | 6612 / 22,1 |
| full-b | Start | 2/8 | 383,4 | 555,4 | 583,2 | 164,3 | 30504 | 6612 / 22,1 |
| full-b | Ändring | 24/24 | 157,5 | 306,6 | 327,7 | 160,1 | 30504 | 6612 / 22,1 |
| full-b | Följdfråga | 8/8 | 118,8 | 329,4 | 338,3 | 182,5 | 30504 | 6612 / 22,1 |
| full-b | Alla | 34/40 | 194,9 | 360,9 | 380,9 | 165,4 | 30504 | 6612 / 22,1 |
| 16-a | Start | 0/8 | 636,7 | 952,3 | 1002,5 | 90,0 | 15528 | 1943 / 6,49 |
| 16-a | Ändring | 0/24 | 624,6 | 899,9 | 937,4 | 88,2 | 15528 | 1943 / 6,49 |
| 16-a | Följdfråga | 0/8 | 633,3 | 1077,2 | 1089,8 | 90,5 | 15528 | 1943 / 6,49 |
| 16-a | Alla | 0/40 | 628,7 | 945,9 | 980,9 | 89,0 | 15528 | 1943 / 6,49 |
| 16-b | Start | 2/8 | 613,6 | 935,8 | 982,2 | 89,2 | 15728 | 1943 / 6,49 |
| 16-b | Ändring | 24/24 | 262,2 | 539,5 | 575,9 | 88,1 | 15728 | 1943 / 6,49 |
| 16-b | Följdfråga | 8/8 | 212,9 | 658,2 | 673,0 | 89,9 | 15728 | 1943 / 6,49 |
| 16-b | Alla | 34/40 | 322,6 | 642,5 | 676,6 | 88,7 | 15728 | 1943 / 6,49 |

I vardera profilen kom synlig text tidigare för 36 av 40 frågor. Alla 34 träffar per profil gav både tidigare synlig text och tidigare slut. Första frågan om 81 ordrar återanvände 424 token från föregående lista. De 20 frågorna upprepades i motsatt ordning mellan varianterna, med identisk ordning inom varje samtal. Vinsten är uppmätt för ett redigeringstungt frågeurval.

### Samlad chattmätning utan redigeringar

`-Mode wideturn` och `-Mode wideturnrev` med `-VramVariant matchedChat` använder samma två varianter som ovan. Två samtal om fem frågor med 32 respektive 280 ordrar. Varje följdfråga innehåller historiken med det faktiska synliga svaret. 88/88 anrop inklusive uppvärmning matchade tidigare signaturer. Alla 80 mätfrågor avslutades naturligt med synlig text. Medel per anrop i ms, toppminne för hela serien på RTX 5090. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/matched-wideturn.json).

| Profil | Samtal | Träffar | Första data | Synlig text | Slut | Token/s | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---|
| full-a | Kort | 0/10 | 304,0 | 532,0 | 573,0 | 176,1 | 30406 | 6612 / 22,1 |
| full-a | Lång | 0/10 | 499,4 | 870,0 | 921,3 | 151,5 | 30406 | 6612 / 22,1 |
| full-a | Alla | 0/20 | 401,7 | 701,0 | 747,2 | 163,8 | 30406 | 6612 / 22,1 |
| full-b | Kort | 8/10 | 168,2 | 398,4 | 441,4 | 173,6 | 30503 | 6612 / 22,1 |
| full-b | Lång | 8/10 | 205,9 | 572,2 | 623,5 | 152,4 | 30503 | 6612 / 22,1 |
| full-b | Alla | 16/20 | 187,0 | 485,3 | 532,4 | 163,0 | 30503 | 6612 / 22,1 |
| 16-a | Kort | 0/10 | 537,2 | 965,8 | 1036,4 | 95,0 | 15524 | 1943 / 6,49 |
| 16-a | Lång | 0/10 | 751,2 | 1398,1 | 1480,2 | 87,5 | 15524 | 1943 / 6,49 |
| 16-a | Alla | 0/20 | 644,2 | 1182,0 | 1258,3 | 91,2 | 15524 | 1943 / 6,49 |
| 16-b | Kort | 8/10 | 282,3 | 707,0 | 778,2 | 96,0 | 15621 | 1943 / 6,49 |
| 16-b | Lång | 8/10 | 332,6 | 973,0 | 1054,9 | 88,5 | 15621 | 1943 / 6,49 |
| 16-b | Alla | 16/20 | 307,5 | 840,0 | 916,5 | 92,2 | 15621 | 1943 / 6,49 |

Samtliga 32 följdfrågor gav tidigare första data, synlig text och slut. För följdfrågor kom synlig text vid 16 GB efter 1254,6 → 828,4 ms och vid full budget efter 739,6 → 469,8 ms. För de fyra första frågorna per profil var motsvarande tider 891,4 → 886,3 och 546,5 → 547,4 ms. Efter cacheträff återstod i snitt 608 respektive 339 ms mellan första data och synlig text.

### Samlad chattmätning med tabeller och JSON

`-Mode widelimit` och `-Mode widelimitrev` med `-VramVariant matchedChat` kör två samtal med fem frågor vardera. Modellen får skapa en tabell och en JSON-array med korta frågor däremellan. Referensen läser om historiken. B använder samma tillval som i föregående jämförelse. 88/88 HTTP-anrop inklusive uppvärmning matchade tidigare signaturer. Alla 80 mätfrågor avslutades naturligt med synlig text. Jämförelsen gäller exakt överensstämmelse med referensen. Den utvärderar inte innehållets sakriktighet. Medel per anrop i ms, toppminne för hela serien på RTX 5090. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/matched-widelimit.json).

| Profil | Samtal | Träffar | Första data | Synlig text | Slut | Token/s | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---|
| full-a | Kort | 0/10 | 337,9 | 749,2 | 1554,1 | 178,0 | 30484 | 6612 / 22,1 |
| full-a | Lång | 0/10 | 502,3 | 994,2 | 1903,4 | 157,8 | 30484 | 6612 / 22,1 |
| full-a | Alla | 0/20 | 420,1 | 871,7 | 1728,7 | 167,9 | 30484 | 6612 / 22,1 |
| full-b | Kort | 8/10 | 204,9 | 624,7 | 1427,9 | 175,5 | 30497 | 6612 / 22,1 |
| full-b | Lång | 8/10 | 236,4 | 727,6 | 1582,8 | 161,6 | 30497 | 6612 / 22,1 |
| full-b | Alla | 16/20 | 220,7 | 676,2 | 1505,3 | 168,6 | 30497 | 6612 / 22,1 |
| 16-a | Kort | 0/10 | 598,1 | 1285,3 | 2946,2 | 100,5 | 15631 | 1943 / 6,49 |
| 16-a | Lång | 0/10 | 766,3 | 1544,4 | 3258,8 | 94,9 | 15631 | 1943 / 6,49 |
| 16-a | Alla | 0/20 | 682,2 | 1414,8 | 3102,5 | 97,7 | 15631 | 1943 / 6,49 |
| 16-b | Kort | 8/10 | 378,2 | 1067,2 | 2731,3 | 100,5 | 15732 | 1943 / 6,49 |
| 16-b | Lång | 8/10 | 423,6 | 1195,4 | 2909,8 | 95,5 | 15732 | 1943 / 6,49 |
| 16-b | Alla | 16/20 | 400,9 | 1131,3 | 2820,6 | 98,0 | 15732 | 1943 / 6,49 |

Alla 32 följdfrågor gav tidigare första data, synlig text och slut. För frågorna direkt efter tabell eller JSON kom synlig text vid 16 GB efter 907,6 → 685,9 ms och vid full budget efter 553,1 → 350,3 ms. Själva JSON-svaren gav med tillvalen första data efter 254,3 respektive 153,2 ms och synlig text efter 2206,7 respektive 1425,4 ms. Tiden mellan dessa mätpunkter behöver profileras separat.

### Experttrafik före synlig text

`-Mode widelimit` och `-Mode widelimitrev` med `-VramVariant matchedVisible` kör samma tabeller och JSON som `matchedChat`. `M5_PROFILE_VISIBLE=1` med `--fetch-stats` fungerar även för långa chattfrågor. 88/88 anrop inklusive uppvärmning matchade tidigare signaturer. Alla 80 mätfrågor gav synlig text och naturligt stopp. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/visible-widelimit.json).

Tider i ms per anrop. HTTP mäter från första innehåll till synlig text. Motor mäter från första genererade token till token som ger synlig text. Sändkö är tiden från första genererade token till första strömmade innehåll i kön. När den tiden dras från motorintervallet blir den absoluta skillnaden mot HTTP i snitt 0,10 ms och högst 0,17 ms. Token och rundor avser positionen vid första synliga text. GB räknar hämtade experter under genereringen multiplicerat med expertstorleken. Avläsning sker efter att första synliga texten köats och kan omfatta några extra token i samma verifieringsrunda. MB per runda är medel av kvoten per fråga. Toppminne gäller hela serien på RTX 5090.

| Profil | Urval | Första data | Synlig text | HTTP | Motor | Sändkö | Slut | Token/s | Token | Rundor | GB | MB/runda | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full-a | JSON | 424,8 | 1680,8 | 1256,1 | 1272,7 | 16,6 | 4667,9 | 209,6 | 247,0 | 127,5 | 8,5 | 66,5 | 30517 | 6612 / 22,1 |
| full-a | Alla | 417,7 | 869,3 | 451,6 | 469,9 | 18,2 | 1733,7 | 167,2 | 81,9 | 43,3 | 5,1 | 173,6 | 30517 | 6612 / 22,1 |
| full-b | JSON | 158,4 | 1418,9 | 1260,5 | 1277,1 | 16,5 | 4277,5 | 215,5 | 247,0 | 126,8 | 8,6 | 67,9 | 30610 | 6612 / 22,1 |
| full-b | Alla | 225,9 | 674,7 | 448,8 | 466,5 | 17,6 | 1504,8 | 171,7 | 81,9 | 42,9 | 5,1 | 173,1 | 30610 | 6612 / 22,1 |
| 16-a | JSON | 689,4 | 2629,4 | 1940,0 | 1964,2 | 24,1 | 9070,5 | 105,7 | 247,0 | 130,0 | 48,9 | 376,4 | 15633 | 1943 / 6,49 |
| 16-a | Alla | 679,8 | 1415,5 | 735,8 | 758,2 | 22,3 | 3106,0 | 97,2 | 81,9 | 45,9 | 21,1 | 529,4 | 15633 | 1943 / 6,49 |
| 16-b | JSON | 254,4 | 2204,3 | 1949,9 | 1973,9 | 23,9 | 8636,1 | 105,7 | 247,0 | 130,2 | 48,9 | 375,7 | 15729 | 1943 / 6,49 |
| 16-b | Alla | 397,6 | 1132,6 | 735,0 | 758,2 | 23,1 | 2824,1 | 97,6 | 81,9 | 45,8 | 21,1 | 534,1 | 15729 | 1943 / 6,49 |

Med konversationscache i JSON-uppgifterna hämtades i snitt 48,9 GB vid 16 GB och 8,6 GB vid full budget. Volymerna visar trafik.

### GPU-väntan före synlig text

Med `-VramVariant matchedFork` kör båda armarna med konversationscache och räknar experttrafik fram till första synliga text. B lägger till `M5_TIME_FORKS=1`. Samma GPU-klocka som Qwen4:s `k4_stamp` tidsstämplar hämtningen och när respektive gren är klar. Sen är förseningen när grenen med valda experter blir färdig efter huvudgrenen, annars noll. Exponerad är summan av det mindre av hämtning och försening per lager, ett övre estimat av möjlig tidsvinst vid oförändrade övriga tider. Mätningen kan omfatta extra token från samma verifieringsrunda. Andel avser exponerad tid delad med motorintervallet från första genererade token till första synliga text. Tider i ms, medel över båda körordningarna. Toppminne gäller hela serien på RTX 5090.

`widelimitrev` och `widelimit` gav 88/88 identiska signaturer mot tidigare referens, 80/80 naturliga avslut utöver uppvärmning. 28 lager per verifieringsrunda kontrollerades. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/fork-visible-widelimit.json).

| Profil | Urval | Första data | Synlig text | Motor | Slut | Token/s | Hämtning ms | Sen ms | Exponerad ms | Andel % | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full-a | JSON | 142,1 | 1400,0 | 1274,5 | 4117,7 | 222,4 | – | – | – | – | 30498 | 6612 / 22,1 |
| full-a | Alla | 221,4 | 670,2 | 466,4 | 1476,9 | 172,2 | – | – | – | – | 30498 | 6612 / 22,1 |
| full-b | JSON | 146,0 | 1420,3 | 1290,8 | 4172,6 | 219,7 | 174,7 | 43,3 | 42,8 | 3,3 | 30633 | 6612 / 22,1 |
| full-b | Alla | 218,6 | 671,8 | 470,7 | 1485,4 | 171,5 | 97,8 | 32,9 | 32,7 | 6,9 | 30633 | 6612 / 22,1 |
| 16-a | JSON | 260,6 | 2204,5 | 1968,0 | 8599,1 | 106,2 | – | – | – | – | 15796 | 1943 / 6,49 |
| 16-a | Alla | 401,1 | 1132,6 | 755,5 | 2815,8 | 98,0 | – | – | – | – | 15796 | 1943 / 6,49 |
| 16-b | JSON | 256,2 | 2212,9 | 1981,0 | 8725,2 | 104,7 | 943,3 | 473,8 | 471,7 | 23,8 | 15850 | 1943 / 6,49 |
| 16-b | Alla | 398,0 | 1134,1 | 759,3 | 2841,4 | 97,4 | 399,6 | 215,4 | 214,5 | 28,2 | 15850 | 1943 / 6,49 |

För JSON återstår uppskattningsvis högst 471,7 ms vid 16 GB och 42,8 ms vid full budget. Över hela serien flyttade tidmätningen medeltiden till synlig text med 1,5 respektive 1,6 ms. Hela svaret tog 25,6 respektive 8,5 ms längre. Begränsat urval och adaptiv verifiering gör att skillnaderna även inkluderar körvariation. Behåll mätningen avstängd normalt.

### GPU-väntan vid korta chattsvar

Samma metod med `wideturnrev` och `wideturn`, samma 88/88 signaturer som tidigare, 80/80 naturliga avslut utöver uppvärmning. 64 följdfrågor med återanvändning. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/fork-visible-wideturn.json).

| Profil | Urval | Första data | Synlig text | Motor | Slut | Token/s | Hämtning ms | Sen ms | Exponerad ms | Andel % | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full-a | Följdfrågor | 124,2 | 461,8 | 351,9 | 518,2 | 166,5 | – | – | – | – | 30503 | 6612 / 22,1 |
| full-a | Alla | 180,6 | 478,2 | 311,9 | 525,5 | 163,4 | – | – | – | – | 30503 | 6612 / 22,1 |
| full-b | Följdfrågor | 126,2 | 467,3 | 355,7 | 524,6 | 164,9 | 64,7 | 16,8 | 16,6 | 4,7 | 30530 | 6612 / 22,1 |
| full-b | Alla | 183,0 | 483,5 | 315,1 | 531,6 | 161,8 | 58,4 | 15,4 | 15,2 | 4,8 | 30530 | 6612 / 22,1 |
| 16-a | Följdfrågor | 221,1 | 828,5 | 628,9 | 920,8 | 92,7 | – | – | – | – | 15621 | 1943 / 6,49 |
| 16-a | Alla | 307,5 | 840,1 | 554,4 | 917,6 | 92,0 | – | – | – | – | 15621 | 1943 / 6,49 |
| 16-b | Följdfrågor | 225,9 | 831,9 | 626,9 | 925,9 | 92,8 | 346,0 | 189,4 | 188,6 | 30,1 | 15648 | 1943 / 6,49 |
| 16-b | Alla | 312,4 | 843,6 | 552,8 | 922,5 | 92,1 | 305,8 | 167,3 | 166,6 | 30,1 | 15648 | 1943 / 6,49 |

För följdfrågor uppskattas högst 188,6 ms vid 16 GB och 16,6 ms vid full budget. Tidtagningen flyttade snittet för synlig text i hela serien med 3,5 respektive 5,3 ms. Det motiverar ett separat HTTP-test av blockantalet för hämtning utan extra GPU-tidtagning.

### Blockantal för experthämtning

`-Mode wideturnrev` och `-Mode wideturn` med `-VramVariant matchedBlocks` kör konversationscache i båda armarna och kontrollerar att servern använder 128 respektive 64 block utan extra GPU-tidtagning. `M5_FORK_FETCH_BLOCKS=64` ändrar bara kopieringen av valda experter på sidoströmmen. Varje tråd kopierar 16 byte åt gången med steglängd lika med hela trådantalet. Samma binär i båda armarna. Samma 88/88 signaturer som tidigare, 80/80 naturliga avslut utöver uppvärmning. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/fetch-blocks-wideturn.json).

Tider i ms per fråga. Motor avser intervallet från första genererade token till första synliga text. Rundor och GB avser verifiering och hämtade expertvikter fram till rundan med synlig text. Medel över båda körordningarna på RTX 5090, topp avser högsta uppmätta totalminne.

| Profil | Block | Första data | Synlig text | Motor | Slut | Token/s | Rundor | GB | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 128 | 182,92 | 481,58 | 313,19 | 528,64 | 162,95 | 27,90 | 2,99 | 30620 | 6612 / 22,1 |
| full | 64 | 180,47 | 473,18 | 306,91 | 518,77 | 165,56 | 28,15 | 2,96 | 30585 | 6612 / 22,1 |
| 16 | 128 | 307,67 | 840,09 | 554,40 | 917,64 | 92,02 | 30,80 | 16,52 | 15622 | 1943 / 6,49 |
| 16 | 64 | 307,75 | 829,45 | 543,81 | 904,33 | 93,58 | 30,55 | 16,62 | 15624 | 1943 / 6,49 |

Med 64 block ökade hastigheten i 16/20 par i vardera profilen. Hela svaret kom tidigare i 13/20 vid 16 GB och 15/20 vid full budget. Båda körordningarna gav kortare svarstid i snitt. Adaptiv verifiering gav delvis olika antal rundor.

### Blockantal med fast MTP

`-VramVariant matchedBlocksFixed` lägger till `--spec-fixed 1 --copy-min 0` i båda armarna. Samma korta chattfrågor och mätmetod som ovan. 88/88 signaturer matchade, inklusive uppvärmning. 80/80 naturliga avslut. Antalet fönster per storlek matchade per fråga. Inom varje minnesprofil stämde alla räknare vid synlig text i båda ordningarna, inklusive antal hämtade byte och rundor. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/fetch-blocks-fixed-wideturn.json).

| Profil | Block | Första data | Synlig text | Motor | Slut | Token/s | Rundor | GB | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 128 | 181,35 | 481,57 | 314,58 | 528,14 | 161,73 | 28,60 | 2,88 | 30616 | 6612 / 22,1 |
| full | 64 | 182,34 | 477,13 | 308,79 | 522,24 | 164,47 | 28,60 | 2,88 | 30587 | 6612 / 22,1 |
| 16 | 128 | 307,65 | 840,77 | 555,62 | 915,35 | 91,38 | 28,60 | 16,99 | 15733 | 1943 / 6,49 |
| 16 | 64 | 307,49 | 829,95 | 544,78 | 902,37 | 93,00 | 28,60 | 16,99 | 15620 | 1943 / 6,49 |

Med 64 block kom hela svaret tidigare i 14/20 par i vardera profilen. Motorintervallet blev kortare i 18/20 vid 16 GB och 17/20 vid full budget. Första data ändrades mindre än 1 ms i snitt. Behåll 128 som standard tills fler uppgifter och kort har provats.

### Blockantal vid längre svar

`-Mode widelimitrev` och `-Mode widelimit` med `-VramVariant matchedBlocks` och adaptiv MTP. Samma enheter och mätmetod som för korta svar. 88/88 signaturer matchade tidigare referens. 80/80 naturliga avslut utöver uppvärmning. [Mätvärden](measurements/m5-2026-12-21/codex-longtail/fetch-blocks-widelimit.json).

| Profil | Block | Första data | Synlig text | Motor | Slut | Token/s | Rundor | GB | Topp MiB | Platser / GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 128 | 221,10 | 666,31 | 462,73 | 1504,52 | 172,00 | 42,50 | 5,04 | 30497 | 6612 / 22,1 |
| full | 64 | 218,52 | 664,48 | 463,43 | 1491,72 | 171,72 | 43,25 | 5,05 | 30498 | 6612 / 22,1 |
| 16 | 128 | 399,51 | 1132,92 | 757,56 | 2825,25 | 97,55 | 45,30 | 21,11 | 15731 | 1943 / 6,49 |
| 16 | 64 | 400,13 | 1116,09 | 739,68 | 2784,77 | 100,09 | 45,15 | 20,98 | 15728 | 1943 / 6,49 |

Med 64 block vid 16 GB ökade hastigheten i 19/20 par och 17/20 svar blev klara tidigare. JSON-svaren tog 8638 → 8522 ms i snitt. Med full budget blev 16/20 svar klara tidigare och JSON tog 4268 → 4222 ms. Där bytte snittskillnaden i token/s tecken mellan körordningarna (+1,86 och −2,42). Korta följdfrågor väger lika mycket som långa svar i snittet av token/s. Behåll 64 block som tillval för 16 GB på RTX 5090. Ingen ändrad standard för andra kort eller Qwen4.

### Slutkontroll av standardläget 22 december

`-Mode vram -VramVariant standard` med senaste servern utan inställningen för 64 block. [Tidigare mätning 04.24](measurements/m5-2026-12-21/codex-longtail/vram-gdp.json) jämförs med [slutkontrollen 06.42](measurements/m5-2026-12-21/codex-longtail/vram-night.json). Samma frågehash, första logiter, utdata-ID, kanaler, längd och stopp i 20/20 anrop inklusive fyra uppvärmningar. Två mätningar per rad med omvänd frågeordning. 512 genererade token för de korta fallen och 64 för 32k. Tid i ms, topp i MiB för hela serien. RTX 5090 med totalgränser på 31300 respektive 16384 MiB.

| Profil | Fall | Tidigare tok/s | Första | Slut | Topp | Platser / GB | Nu tok/s | Första | Slut | Topp | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | conv | 170,7 | 165,6 | 3151,1 | 30761 | 6670 / 22,29 | 178,8 | 162,6 | 3011,3 | 30497 | 6641 / 22,2 |
| full | prose | 171,3 | 170,1 | 3140,9 | 30761 | 6670 / 22,29 | 176,1 | 176,8 | 3069,4 | 30497 | 6641 / 22,2 |
| full | struct | 206,1 | 449,1 | 2916,6 | 30761 | 6670 / 22,29 | 207,3 | 441,8 | 2895,1 | 30497 | 6641 / 22,2 |
| full | 32k | 105,1 | 1884,4 | 2483,8 | 30761 | 6670 / 22,29 | 105,7 | 1878,5 | 2474,9 | 30497 | 6641 / 22,2 |
| 16 | conv | 96,2 | 398,4 | 5688,4 | 15705 | 2001 / 6,69 | 97,4 | 385,2 | 5609,0 | 15819 | 2001 / 6,69 |
| 16 | prose | 105,9 | 247,1 | 5050,7 | 15705 | 2001 / 6,69 | 106,4 | 243,9 | 5027,0 | 15819 | 2001 / 6,69 |
| 16 | struct | 100,8 | 757,3 | 5803,7 | 15705 | 2001 / 6,69 | 101,5 | 758,0 | 5768,8 | 15819 | 2001 / 6,69 |
| 16 | 32k | 70,2 | 3012,2 | 3909,8 | 15705 | 2001 / 6,69 | 70,7 | 3025,2 | 3916,1 | 15819 | 2001 / 6,69 |

Med full budget varierade antalet platser mellan tidpunkterna. Skillnader i hastighet kan inte tillskrivas någon enskild ändring. Vid 16 GB var expertkapaciteten densamma. Tiden till första data efter 32k ökade 13 ms, under en halv procent. Ingen tydlig försämring i det lilla urvalet.

### När första texten visas i Chrome

Kör `python -I bench/m5_ui_frame.py <ny-resultatfil.json>` tre gånger med Chrome på Windows. Varje omgång kör den riktiga chattkoden i tillfälliga profiler på en lokal HTTP-server. Servern skickar samma simulerade resonemang och svar via separata kanaler till båda modellernas gränssnitt. Inga modellvikter används. Testet växlar ABBA och BAAB inom varje omgång. B skriver första svarstexten direkt och avbryter eventuell köad uppdatering. Ändringen finns bara i testsidans minneskopia.

Median i ms från att gränssnittet läser första svarstexten. DOM mäts med MutationObserver. Bildruta är första requestAnimationFrame efter schemalagd uppdatering. Dubbel callback är två requestAnimationFrame efter DOM-ändringen. Rendering är Chromes PerformanceElementTiming.renderTime för det första stycket. Klar räknar anrop där texten redan fanns vid bildrutans kontroll. Alla 96 strömmar gav exakt väntat svar och resonemang i samtalet samt rätt sluttext på sidan. [Tre omgångar](measurements/m5-2026-12-21/codex-longtail/ui-render.json).

| Gränssnitt | Variant | DOM | Bildruta | Dubbel callback | Rendering | Klar |
|---|---|---:|---:|---:|---:|---:|
| mistral5 | Standard | 7,85 | 7,85 | 39,95 | 12,90 | 24/24 |
| mistral5 | Direkt | 0,50 | 8,15 | 25,15 | 15,65 | 24/24 |
| qwen4 | Standard | 8,00 | 8,00 | 40,60 | 13,35 | 24/24 |
| qwen4 | Direkt | 0,40 | 7,10 | 24,15 | 13,30 | 24/24 |

Behåll nuvarande schemaläggning. Direkt uppdatering flyttar DOM-ändringen till före bildrutans callback. Det gör att dubbel callback kan se en hel bildruta snabbare ut även när båda varianterna kan visas i samma bildruta. Ingen stabil förbättring av rendering uppmättes. Testet använder Chrome utan GPU-rendering och mäter varken fysisk skärm, mobilnät eller modellhastighet.

### Samlad kontroll av konversationscachen 22 december

Kör `python -I bench/m5_chat_audit.py` utan modell. Skriptet läser tre sparade jämförelser med `-VramVariant matchedChat` i båda ordningarna. [Redigeringar](measurements/m5-2026-12-21/codex-longtail/matched-branchchat.json), [växande historik](measurements/m5-2026-12-21/codex-longtail/matched-wideturn.json) och [tabeller och JSON](measurements/m5-2026-12-21/codex-longtail/matched-widelimit.json) använde samma binär och expertrankning. A läser hela frågan och B använder alla tillval i `matched_chat` med högst 1024 nya token i hela grupper. Expertkapaciteten är lika inom varje profil. Resultaten gäller kombinationen av tillval. Separata försök med 64 GPU-block eller extra tidsstämplar ingår inte.

344/344 signaturer stämde mot tidigare mätningar inklusive 24 uppvärmningar. De 320 återstående svaren avslutades naturligt och gav synlig text. Varje profil har 80 jämförelsepar för 40 svenska testfall i två ordningar. Redigeringarna står för hälften av paren. Denna fördelning är konstruerad. Upprepade körningar är beroende av samma frågeunderlag. En matchande signatur visar överensstämmelse med referensen. Den avgör inte om modellen hade sakligt rätt.

Medel per fråga från HTTP-klienten i ms utom hastighet och minne. Synlig text är första innehåll i svarskanalen. P95 är värde 76 i sorterad ordning av 80 observationer. Toppminne inkluderar övrig användning på en RTX 5090.

| Budget MiB | Läge | Första data | Synlig text | P95 synlig | Slut | Token/s | Topp MiB | Platser / GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16384 | A | 646,0 | 1122,1 | 1887,3 | 1580,7 | 91,74 | 15631 | 1943 / 6,49 |
| 16384 | B | 338,4 | 814,1 | 1387,1 | 1272,6 | 91,92 | 15732 | 1943 / 6,49 |
| 31300 | A | 400,7 | 671,6 | 1160,8 | 907,7 | 165,07 | 30519 | 6612 / 22,10 |
| 31300 | B | 199,4 | 470,8 | 869,1 | 699,9 | 165,62 | 30504 | 6612 / 22,10 |

Vid alla 132 träffar kom första data, synlig text och hela svaret tidigare. Tiden till synlig text vid träff gick från 1142 till 768 ms vid 16 GB och från 681 till 438 ms med full budget. Vid de 14 missarna per profil blev motsvarande tider 1028 → 1034 och 626 → 627 ms. Över samtliga par vann B i 72/80 per profil till första synliga text. Den största vinsten följer av att läsningen av tidigare text kan hoppas över. Den genomsnittliga genereringshastigheten var nära oförändrad.

### Efter första synliga texten

Kör `python -I bench/m5_visible_split.py KATALOG` på en verifierad körning av
`widelimit` eller `widelimitrev` med `-VramVariant matchedFork`. A saknar
tidsstämplar för hämtning men räknar experttrafik. B mäter även GPU-grenarna.
`post_tps` räknar alla motortoken efter första synliga token inklusive
styrtoken. `e2e_chars_s` räknar bara svarstext, delat med hela klienttiden.
`first_visible_ms` mäts hos klienten. En verifieringsrunda som korsar gränsen
till synlig text bokförs på den tidiga sidan när räknarna redan uppdaterats.

Tre körningar med samma svarssignaturer (44 anrop per körning inklusive
uppvärmning) gav följande andelar efter första synliga token. Varje andel är
summan av exponerad hämtning i B delad med summan av återstående avkodningstid
för tio svar. Det är en uppskattad övre gräns vid oförändrat övrigt arbete.

| Expertlager | Omvänd ordning | Normal ordning | Normal med bildkapabel server |
| --- | ---: | ---: | ---: |
| 6,49 GB | 33,71 % | 33,68 % | 34,59 % |
| 22,1 GB | 1,64 % | 1,84 % | 1,46 % |

Alla frågor var text på RTX 5090. Den senaste körningens A-arm gav i snitt
96,0 respektive 163,6 motortoken/s efter första synliga token. För hela
avkodningen var motsvarande värden 100,0 och 167,6. Topparna i A var
15 496 och 30 368 MiB inklusive skrivbord. Testa minskad experttrafik först
med liten cache och mät verifieringskostnad per accepterad token med stor cache.

### MTP per verifieringsbredd

Sätt `$env:M5_PROFILE_WINDOWS='1'` och kör `bench/m5_e2e_run.ps1 -Mode vram -Binary <server>`.
Kör sedan `python -I bench/m5_windows.py KATALOG` och ta bort miljövariabeln
före tidsjämförelser. Servern summerar befintliga rundmätningar efter svaret
utan ytterligare GPU-synkronisering. `copy` skiljer kopierade förslag från
MTP. `probe` anger schemalagda prov eller ommätningar. Bredden omfattar
ankartoken. I varje grupp är `words - rounds` antalet godtagna förslag.
Räkna även bortsorterade utkast i nämnaren `drafts` och uteslut kopiering
vid beräkning av MTP-utbyte. Den sista verifieringsrundan kan gå förbi
klientens tokengräns. Använd HTTP-mätningen för levererad hastighet.

RTX 5090, två körordningar med 512 genererade token per fall och 64 efter
32k. Alla 20 signaturer matchade, inklusive tidigare referens. Andel batch
är summan av tid i målmodellens beräkningssteg delad med total rundtid,
inklusive väntan. Sista kolumnen visar hur ofta verifieringen enbart körde
ankartoken. Adaptiv styrning väljer olika bredd för olika svåra positioner,
så dessa grupper kan inte direkt användas som ett A/B-test.

| Budget | Fall | Batch % | MTP-utbyte % | Bredd 1 % |
| --- | --- | ---: | ---: | ---: |
| Full | Chatt | 81,1 | 53,1 | 45,8 |
| Full | Prosa | 77,4 | 49,8 | 20,3 |
| Full | Struktur | 80,6 | 80,5 | 4,1 |
| Full | 32k | 79,1 | 62,0 | 11,8 |
| 16 GB | Chatt | 89,6 | 55,5 | 70,5 |
| 16 GB | Prosa | 86,6 | 54,4 | 42,3 |
| 16 GB | Struktur | 89,0 | 72,3 | 38,7 |
| 16 GB | 32k | 84,6 | 54,8 | 27,5 |

### Adaptiv styrning jämfört med ett fast utkast

Kör samma kommando utan fönsterprofilering med `-VramVariant matchedOne`
och sedan `matchedOneReverse`. B använder `--spec-fixed 1 --copy-min 0`.
Både kopiering och breddval ändras. Expertlagret är låst till 22,29 respektive
6,69 GB. Topp inklusive skrivbord var 30 247 respektive 15 363 MiB. Alla
40 HTTP-signaturer matchade profileringen. Tabellen visar medelvärden för
två ordningar, adaptiv / fast, med standardräknare för experttrafik.

| Budget | Fall | Motortoken/s | Hela anropet ms |
| --- | --- | ---: | ---: |
| Full | Chatt | 177,6 / 176,3 | 3039 / 3062 |
| Full | Prosa | 175,5 / 177,2 | 3065 / 3047 |
| Full | Struktur | 205,8 / 197,8 | 2923 / 3031 |
| Full | 32k | 104,0 / 109,2 | 2490 / 2463 |
| 16 GB | Chatt | 97,1 / 95,3 | 5637 / 5738 |
| 16 GB | Prosa | 104,7 / 104,8 | 5117 / 5112 |
| 16 GB | Struktur | 100,9 / 100,7 | 5801 / 5813 |
| 16 GB | 32k | 68,4 / 75,7 | 3961 / 3866 |

Fast läge vann i båda ordningarna efter 32k men provet omfattar bara 64
genererade token per svar. Kontrollera 384 token och fler indata innan
en automatisk växling övervägs. Behåll adaptiv styrning som standard.

### Håller vinsten efter 384 token?

Kör `-Mode vram` med `-VramVariant matchedOne384` och `matchedOne384Reverse`
utan fönsterprofilering. Jämför med
`python -I bench/m5_one_compare.py KATALOG_A KATALOG_B`. Samma server,
expertkapacitet, 32 800 positioner och GPU i båda körordningarna. Den
alternativa 32k-frågan är de första 32 368 token ur L64. L16 har 15 984
token. Alla långa svar nådde gränsen 384. De tre korta fallen kördes med
512 token. Alla 56 HTTP-anrop inklusive uppvärmning matchade mellan
varianterna och båda ordningarna. Topparna på RTX 5090 var 30 248 och
15 363 MiB. Tabellen visar medelvärden för adaptiv / fast, där fast
även stänger av kopiering. Hastighet anges i motortoken/s och tider i ms.

| Budget | Fall | Hela avkodningen | Sista 320 | Första text | Hela anropet |
| --- | --- | ---: | ---: | ---: | ---: |
| Full | 16k | 130,3 / 138,8 | 137,9 / 147,2 | 983 / 964 | 3929 / 3725 |
| Full | 32k | 132,8 / 134,4 | 139,1 / 139,6 | 1878 / 1890 | 4762 / 4740 |
| Full | 32k alt | 212,4 / 160,6 | 232,1 / 171,2 | 1887 / 1887 | 3720 / 4271 |
| 16 GB | 16k | 76,9 / 83,5 | 79,3 / 87,2 | 1853 / 1861 | 6831 / 6448 |
| 16 GB | 32k | 81,8 / 84,2 | 84,4 / 86,4 | 3029 / 3030 | 7714 / 7575 |
| 16 GB | 32k alt | 87,7 / 85,1 | 89,9 / 86,0 | 3080 / 3080 | 7452 / 7581 |

På full budget gav adaptiv styrning 185,4 respektive 239,3 token/s på
32k alt, med 38 respektive 93 kopieringsrundor. Fast läge gav 161,2 och
160,1. Vid 16 GB och 16k pausade utkastaren 128 rundor i båda adaptiva
körningarna. Flera faktorer varierar samtidigt. Behåll adaptiv styrning
och testa en ändring som bevarar kopiering. Längden ensam räcker inte för
att välja strategi.

### Isolerad ändring av MTP-pausen

Kör samma 384-test med `matchedPause384` och `matchedPause384Reverse`.
Båda armarna behåller adaptiv verifiering och kopiering. A använder
`--mtp-pause-rounds 64` och B använder 16. Kör `bench/m5_one_compare.py`
med båda katalogerna. Alla 56 anrop matchade över båda ordningarna.
VRAM-topparna var 30 248 och 15 364 MiB inklusive skrivbord. Tabellen
visar medelvärden för A / B på samma RTX 5090.

| Budget | Fall | Pausade rundor | Motortoken/s | Första text ms | Hela anropet ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Full | Chatt | 64 / 16 | 172,3 / 178,4 | 167 / 171 | 3123 / 3026 |
| Full | 16k | 0 / 8 | 133,4 / 130,6 | 973 / 975 | 3848 / 3914 |
| Full | 32k | 0 / 0 | 130,8 / 133,2 | 1896 / 1886 | 4824 / 4761 |
| Full | 32k alt | 0 / 0 | 239,8 / 237,9 | 1884 / 1877 | 3481 / 3487 |
| 16 GB | Chatt | 192 / 88 | 97,7 / 97,7 | 398 / 399 | 5608 / 5611 |
| 16 GB | 16k | 128 / 60 | 78,9 / 78,5 | 1851 / 1845 | 6707 / 6722 |
| 16 GB | 32k | 181,5 / 0 | 76,9 / 82,5 | 3034 / 3023 | 8012 / 7665 |
| 16 GB | 32k alt | 0 / 0 | 85,4 / 85,4 | 3084 / 3080 | 7568 / 7566 |

På 16k med liten budget halverades antalet pausade rundor utan lägre
svarstid. På 32k med samma budget utlöstes ingen paus i B. Där kan
skillnaden inte tillskrivas pauslängden eftersom beslutet att pausa
beror på observerade rundtider. Behåll 64 som standard.

### Warp-reduktion för expertval

Vi provade Qwens DFlash-princip för sortering av flyttal med heltalsnycklar.
Varje warp valde högsta nyckeln och lägsta expertindex vid lika värden.
10 241 rader matchade referensens index och vikter. Två positioner i ett
isolerat CUDA-test tog i snitt 12,65 respektive 9,37 mikrosekunder.

Vi upprepade 384-sviten i båda ordningarna med ett fast utkast och utan
kopiering i båda armarna. Alla 56 anrop matchade på svar, initiala logits,
utkast och fönsterfördelning. Summerad klienttid utan uppvärmning minskade
bara 0,02 % vid full budget och 0,07 % vid 16 GB. Genomsnittlig avkodning
ändrades med +0,01 % respektive +0,04 %. Vi behöll befintlig kernel.

### Nedre gräns för antal experthämtningar

`python -I bench/m5_decode_replay.py KATALOG` rapporterar nu
`offline_minimum` i replay.json. Beräkningen använder hela den framtida
sekvensen och väljer bort experten vars nästa användning ligger längst fram.
Alla experter i den aktuella gruppen måste finnas samtidigt. Startinnehåll,
kapacitet, expertstorlek och anropsföljd hålls fasta. Kontrollera mot
uttömmande sökning med `python -B -m unittest discover -s bench -p test_m5_decode_replay.py`.

| Budget | Fall | Uppmätta hämtningar | Minst med känd framtid |
| --- | --- | ---: | ---: |
| 16 GB | Prosa | 134 518 | 67 825 |
| 16 GB | Redigering | 69 366 | 35 353 |
| Full | Prosa | 19 273 | 7 941 |
| Full | Redigering | 10 454 | 4 352 |

Baslinjen återgav GPU:ns placeringar och hämtningar per lager i samtliga
sex sparade spår inklusive uppvärmning. Tabellen beskriver endast trafik.
En körande motor saknar framtida expertval och vissa hämtningar sker
parallellt med beräkning. Nästa steg är att pröva strategier som bara
använder tidigare val och räkna både missar och kostnaden för urvalet.

### Expertcache med tidigare träffar

Kompilera servern med `-DM5_TRACE_DECODE`, sätt `$env:M5_PROFILE_ROUTES='1'`
och kör `-Mode vram -VramVariant matchedOne384`. Ta bort miljövariabeln
före tidsmätning. Kör `python -B bench/m5_route_compare.py KATALOG` med
körningens katalog. Behåll råa spår lokalt. Varje jämförelse utgår från
samma GPU-innehåll precis före avkodning, med alla experter i en grupp
låsta under bytet. Referensen måste återge varje lagers antal hämtningar,
alla ägare och tidsstämplar i slutläget.

Vi valde inställningarna på ett tidigare prosaspår. En placering av en
grupp i ett lager ökar klockan ett steg. Vid lika prioritet väljs lägsta
platsnummer. Samma expert räknas en gång per grupp.

- `single_hit` lägger 348 steg till tidsstämpeln vid träff.
- `slot` lägger till 116 steg per träff, högst fyra träffar. Räknaren
  nollställs när en ny expert tar platsen.
- `history` behåller historik även efter utbyte. För varje besök minskar
  räknaren med ett per 174 hela steg sedan senaste besöket, lägst till
  noll, och ökar sedan med ett till högst sex. För varje enhet över ett
  tillkommer 116 steg, högst 464. Befintliga experter börjar på ett.

Tabellen summerar hämtningar på sex separata testfall utan uppvärmning
per rad. Båda MTP-lägena kördes med samma 16k- och 32k-underlag, chatt,
prosa och struktur. LRU kördes på GPU. Övriga kolumner är simuleringar
av samma val. Samtliga 28 svar matchade den tidigare 384-körningen.

| Budget | MTP | LRU | single_hit | slot | history |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 GB | Adaptiv | 251 655 | 230 147 | 227 910 | 224 644 |
| 16 GB | Fast | 258 146 | 238 035 | 234 783 | 233 089 |
| Full | Adaptiv | 43 670 | 43 415 | 43 312 | 43 569 |
| Full | Fast | 43 728 | 43 446 | 43 308 | 43 609 |

Vid 16 GB minskade `slot` antalet hämtningar i samtliga tolv fall.
Vid full budget var den sammanlagda minskningen under en procent.
Hämtningar kan överlappa annat arbete. Kör separata tidsprov utan
spårning innan en strategi väljs för produktion.

Ett separat experiment med `slot` i CUDA gav exakt samma slutlägen och
hämtningar per lager som simuleringen för alla 28 anrop. På dessa nya
spår skulle LRU ha krävt 250 562 respektive 258 111 hämtningar vid
16 GB. GPU:n gjorde 227 975 respektive 234 768, cirka 9 % färre.
Alla kontrollsvar matchade. CUDA-varianten kräver ett särskilt
testbygge. Ingen ändring av standardpolicyn.

### Träffräknare på GPU med ett fast utkast

Testbygget kräver `-DM5_REUSE_EXPERIMENT`. Kör `-Mode vram` med
`-VramVariant matchedSlot384Fixed` och `matchedSlot384FixedReverse`.
Jämför körningarna med `python -I bench/m5_one_compare.py KATALOG_A KATALOG_B`.
A använder LRU och B får `M5_DECODE_BONUS=116`. B höjer prioriteten för en
plats med 116 klocksteg per träff, högst fyra. Flera token som väljer samma
expert i gruppen ger en träff. Räknaren nollställs vid byte av expert och
före avkodningen av varje nytt svar. Testet behåller ett fast MTP-utkast
och stänger av kopiering i båda fallen.

Alla 56 anrop matchade på svar, initiala logits och utkastens kontrollsummor.
Samma testbinär i båda armarna, ingen spårning av expertval eller
fönsterprofilering. Tabellen anger medelvärden över två ordningar med
16 GB-budget på RTX 5090. Toppen var 15 363 MiB inklusive skrivbord.

| Fall | Motortoken/s A / B | Första text ms A / B | Hela anropet ms A / B |
| --- | ---: | ---: | ---: |
| Chatt | 95,2 / 99,0 | 394 / 394 | 5740 / 5536 |
| Struktur | 100,5 / 107,5 | 761 / 780 | 5819 / 5509 |
| Prosa | 104,8 / 107,8 | 254 / 261 | 5110 / 4980 |
| 16k | 83,3 / 84,5 | 1858 / 1855 | 6455 / 6386 |
| 32k | 84,2 / 86,5 | 3019 / 3030 | 7568 / 7458 |
| 32k alt | 85,0 / 94,4 | 3079 / 3080 | 7589 / 7136 |

Utan uppvärmning minskade experttrafiken 9,07 % och summerad klienttid
3,33 % vid 16 GB. Medelvärdet av svarens avkodningshastighet ökade
4,83 %. Första synliga text tog i snitt 0,35 % längre tid. Med full
budget (topp 30 248 MiB) sjönk avkodningshastigheten 0,57 % och
klienttiden steg 0,47 %. Behåll LRU vid full budget. Resultaten gäller
den fasta testschemaläggningen. Standardbygget använder fortfarande LRU.

### Träffräknare med adaptiv MTP och kopiering

`matchedSlot384` och `matchedSlot384Reverse` kör samma test med adaptiv
styrning. Alla 56 anrop matchade tidigare svar och initiala logits.
MTP kan välja olika verifieringsbredder när rundtiderna ändras.
Tabellen visar medelvärden för 16 GB-budget, LRU / träffräknare. Toppen
var 15 548 MiB inklusive skrivbord. Båda armarna använde samma binär
med experträknare, utan spårning av enskilda expertval.

| Fall | Motortoken/s | Första text ms | Hela anropet ms |
| --- | ---: | ---: | ---: |
| Chatt | 98,2 / 100,3 | 390 / 378 | 5573 / 5448 |
| Struktur | 103,5 / 108,6 | 756 / 782 | 5672 / 5464 |
| Prosa | 108,0 / 107,4 | 250 / 260 | 4967 / 5000 |
| 16k | 79,7 / 80,2 | 1843 / 1845 | 6648 / 6619 |
| 32k | 83,9 / 84,0 | 3002 / 3015 | 7568 / 7576 |
| 32k alt | 87,2 / 95,7 | 3068 / 3068 | 7462 / 7069 |

Med liten budget minskade experttrafiken i 12 av 12 par, totalt 8,25 %.
Klienttiden sjönk i 9 av 12 par, totalt 1,89 %. Medelvärdet av svarens
avkodningshastighet ökade 2,82 %. Första synliga text tog i snitt
0,41 % längre tid. Den alternativa 32k-frågan tog 184 verifieringsrundor
i alla fyra körningarna och stod för drygt hälften av tidsvinsten.

Vid full budget (topp 30 249 MiB) blev 6 av 12 anrop snabbare. Summerad
klienttid minskade 0,14 %. Behåll LRU vid full budget.

### Jämförelse med main utan experträknare

Använd `-Mode vram -VramVariant matchedSlot384Release` och därefter
`matchedSlot384ReleaseReverse`. Ange `-Reference` för servern från
main (2661441) och `-Binary` för testbygget med `-DM5_REUSE_EXPERIMENT`.
Jämför körningarna med `python -I bench/m5_one_compare.py KATALOG_A KATALOG_B`.
B använder träffräknare enbart med liten budget. Båda använder adaptiv MTP
och kopiering. Inga tidsstämplar per token eller räknare för experttrafik.
Kontrollsummor för första logits och genererade token är aktiva.
Samtliga 56 anrop matchade tidigare referens.

| 16 GB-budget | Motortoken/s main / B | Första text ms main / B | Hela anropet ms main / B |
| --- | ---: | ---: | ---: |
| Chatt | 96,2 / 99,5 | 398 / 404 | 5688 / 5518 |
| Struktur | 101,0 / 109,9 | 771 / 758 | 5804 / 5379 |
| Prosa | 104,8 / 107,8 | 252 / 255 | 5106 / 4977 |
| 16k | 78,2 / 80,2 | 1852 / 1850 | 6752 / 6627 |
| 32k | 82,2 / 82,8 | 3031 / 3030 | 7693 / 7652 |
| 32k alt | 85,5 / 95,2 | 3087 / 3087 | 7569 / 7110 |

Vid 16 GB blev alla tolv anrop efter uppvärmning snabbare. Summerad
klienttid minskade 3,49 % och medelvärdet av svarens avkodningshastighet
ökade 5,03 %. Genomsnittlig tid till första text ändrades mindre än 0,1 %.
Toppen var 15 365 MiB inklusive skrivbord på RTX 5090. Detta är en
jämförelse mellan två byggen. Testerna ovan med samma binär isolerar
cachevalet bättre.

Med full budget (30 249 MiB) använde båda LRU. Även där varierade antalet
verifieringsrundor. På 32k alt tog main 173,6 respektive 239,8 token/s.
Resultaten vid full budget kan därför inte tillskrivas cachebytet.

### Svensk flerturschatt mot main

Kör `-Mode widelimit` och `-Mode widelimitrev` med
`-VramVariant matchedSlotChat`, `-Reference` för main (2661441) och
`-Binary` för bygget med `-DM5_REUSE_EXPERIMENT`. Granska med
`python -B bench/m5_chat_audit.py KATALOG_A KATALOG_B`. Samma återanvändning
av konversationen i båda armarna. Bara B vid 16 GB fick
`M5_DECODE_BONUS=116`. Ingen expertspårning eller motorloggning per token.

Två svenska orderlistor med fem turer vardera gav 20 par per budget
över de två körordningarna. Uppvärmningen ingår bara i kontrollerna.
Alla 88 HTTP-anrop matchade de tidigare signaturerna för frågor, svar,
token och initiala logits. Båda armarna återanvände samma antal prompttoken.
Motortoken/s inkluderar resonemang. Synliga tecken/s räknar endast
svarstext, dividerat med hela klienttiden inklusive väntan.

| Mått | 16 GB main / B | Full main / B |
| --- | ---: | ---: |
| Medel av motortoken/s | 96,78 / 102,21 | 166,88 / 168,71 |
| Första synliga text, medel ms | 1146 / 1124 | 681 / 674 |
| Hela anropet, median ms | 881 / 862 | 503 / 496 |
| Alla anrop, summa s | 56,73 / 51,89 | 31,00 / 30,81 |
| Synliga tecken/s | 127,19 / 139,06 | 232,74 / 234,21 |
| Topp inklusive skrivbord, MiB | 15 276 / 15 274 | 30 158 / 30 155 |

Vid 16 GB avslutades 16 av 20 anrop tidigare. Summerad tid minskade
8,53 %. Fyra JSON-svar stod för 4,30 av de 4,84 sparade sekunderna.
För övriga 16 svar var minskningen 2,47 %. Vid full budget använde båda
LRU. Mätningarna gäller samma RTX 5090 med två budgetar och en enda
samtidig ström. De beskriver de här två konversationerna.

### Oanvända kopieringsförslag i Mistral, isolerat försök

När historiken matchade minst åtta token och den adaptiva väljaren valde
bort kopiering fick B ändå uppdatera sin träffskattning. Jämför högst tre
förslag med de token som faktiskt accepterades, inklusive eventuell bonus.
Avsluta vid första avvikelsen. Ingen extra modellkörning krävs. A och B
använde samma försöksbinär, med cachebonus 116 enbart vid 16 GB. Samma
fall som i `matchedSlot384Release`, två ordningar, utan hämtstatistik
eller tidsstämplar per token. Alla 56 HTTP-anrop inklusive uppvärmning
matchade referensens signaturer.

| RTX 5090, A → B | Motorns tok/s, medel | Hela anropet, ms | Första synliga text, ms |
| --- | ---: | ---: | ---: |
| 16 GB, 32k-alt | 95,60 → 119,95 | 7090 → 6265 | 3084 → 3072 |
| 16 GB, fem övriga fall | 95,89 → 95,96 | 6042 → 6036 | 1261 → 1256 |
| Full budget, alla sex fall | 178,41 → 176,23 | 3518 → 3559 | 924 → 928 |

I 32k-alt vid 16 GB steg antalet kopieringsrundor från 6 i båda
körningarna till 90 respektive 91. Hela anropet blev 11,6 % kortare.
Vid full budget valde A redan kopiering 90 respektive 93 gånger.
VRAM-toppen inklusive skrivbord var 15 515 respektive 30 393 MiB.
Vinsten är koncentrerad till en enda fortsättning. Behåll försöket
utanför standardmotorn tills fler texter visar en upprepbar förbättring.

### Skrivhastighet efter första synliga text i svensk chatt

Kör `python -I bench/m5_chat_pair.py PROFIL NORMAL OMVÄND` med katalogerna
för en verifierad `matchedFork` i läget `widelimit` och två vanliga mätningar
i lägena `widelimit` och `widelimitrev`. Verktyget hämtar enbart positionen
för första synliga text från profilen. Indata, utdata inklusive tokenföljd
och längd på återanvänt prefix måste matcha. Tiderna kommer från HTTP-klienten
i de vanliga körningarna.

För varje svar räknar vi genererade token efter första synliga text fram
till och med sista token före EOS. Vi delar summan med sammanlagd tid från
första synliga text tills anropet avslutas. Kontrolltoken och buffring av
UTF-8 kan påverka måttet. Tecken/s räknar enbart synlig text men inkluderar
hela väntetiden. Varje kolumn bygger på 20 svar per arm.

| Jämförelse, A → B | Token/s efter första text | Synliga tecken/s | Första text, ms |
| --- | ---: | ---: | ---: |
| Cachebonus mot main, 16 GB | 106,25 → 122,11 | 127,19 → 139,06 | 1146 → 1124 |
| Samma jämförelse, full budget, LRU i båda | 206,62 → 207,27 | 232,74 → 234,21 | 681 → 674 |
| Oanvända kopieringsförslag, 16 GB | 125,18 → 123,56 | 142,26 → 140,67 | 1101 → 1111 |
| Oanvända kopieringsförslag, full budget | 213,80 → 214,23 | 237,33 → 238,81 | 680 → 672 |

I kopieringsförsöket användes samma binär i A och B med cachebonus
enbart vid 16 GB. Endast sista svaret i varje konversation gav extra
observationer till väljaren. Alla 88 signaturer inklusive uppvärmning
matchade. Ingen tydlig chattvinst. Jämför A och B inom varje rad.

### Kopiering efter sex verifierade förslag

Tre nya avbrottspunkter i samma L64-text prövades med två körordningar.
Prefixen överlappar och är därför inga oberoende dokument. Vid 15 984
och 30 320 token avslutade modellen själv svaret efter 363 respektive
190 token. Första körningens längdkontroll förväntade 384 i båda fallen.
Vi kontrollerade därför de sparade svaren igen med exakta stopporsaker
och längder från referensarmen. Samma krav gällde i följande körningar.

Med uppdatering av träffskattningen för oanvända förslag tappade
16 GB-profilen fart vid 15 984 token i båda ordningarna. Trots 267
träffar på 268 oanvända förslag valde motorn kopiering i bara 17 rundor
mot 80 för referensen. I nästa försök behöll vi den ursprungliga
skattningen. Efter sex rätt i följd vid minst 32 matchande historiska
token fick kopiering förtur. Fel, saknat förslag eller en runda för
omkalibrering nollställde räknaren. Motorn verifierade fortfarande
varje förslag med huvudmodellen.

| 16 GB på RTX 5090, ordinarie väljare → försöket | Motorns tok/s | Hela anropet, ms |
| --- | ---: | ---: |
| 15 984 token | 105,95 → 107,65 | 5303 → 5262 |
| 24 176 token | 104,40 → 107,25 | 5805 → 5706 |
| 30 320 token | 93,35 → 118,60 | 5045 → 4626 |
| Chatt, struktur och prosa i medel | 105,15 → 105,07 | 5320 → 5323 |

Båda försöken matchade referensens signaturer i 56 av 56 anrop vardera.
Vid 30 320 token steg antalet kopieringsrundor från 3 till 43 i båda
ordningarna vid 16 GB. Tiden till första synliga text gick från 3021
till 3032 ms. Vid full budget varierade referensen mellan 9 och 43
kopieringsrundor på samma text. Försöket nådde 46 i båda ordningarna.
VRAM-toppen för försöket var 15 366 respektive 30 250 MiB. Nästa kontroll
behöver andra dokument med både exakta och avbrutna upprepningar.

### Hur mycket väntan på experter återstår med träffräknaren?

Kör `bench/m5_e2e_run.ps1` med `-VramVariant matchedForkSlot` i lägena
`widelimit` och `widelimitrev`. Använd samma binär byggd med
`-DM5_REUSE_EXPERIMENT` i båda körningarna. Kör sedan
`python -I bench/m5_visible_split.py KATALOG` för varje resultatkatalog.
Båda armarna mäter GPU-tider. Endast 16-b ger 116 i bonus per cacheträff.
Vid full budget använder båda LRU för att visa variationen mellan körningar.
Behåll `matchedFork` för jämförelsen med och utan GPU-tidmätning.

Alla 88 HTTP-anrop inklusive uppvärmning matchade tidigare `matchedFork`.
Tabellen summerar perioden efter första synliga text över 20 svar per arm.
Väntan är den del av experthämtningen som inte överlappade annat GPU-arbete.
Andelen beräknas på summerad tid. Trafiken avser hämtade expertvikter.

| Profil | Tid efter första text | Väntan | Andel | Trafik | MB/runda | Topp MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 GB A | 33,44 s | 11,57 s | 34,60 % | 1 022 GB | 564 | 15 425 |
| 16 GB B | 28,85 s | 7,97 s | 27,64 % | 766 GB | 428 | 15 300 |
| Full A | 17,30 s | 0,27 s | 1,57 % | 77 GB | 45 | 30 183 |
| Full B | 16,19 s | 0,27 s | 1,64 % | 78 GB | 49 | 30 308 |

Vid 16 GB minskade väntan med 31,1 % och trafiken med 25,1 %.
JSON-svaren stod för 3,30 av de 3,60 sekunderna i minskad väntan.
Antalet rundor ändrades från 1 814 till 1 791. Även vid full budget
varierade rundorna, från 1 712 till 1 578 med samma policy.
Använd de separata körningarna utan profilering för upplevd hastighet.

### MTP-djup per svar och snabbare skattning

Lägg till `--by-case` till `bench/m5_chat_pair.py` för att se varje
svars två körningar i ordningen normal, omvänd. Fälten `single`, `mtp1`,
`mtp3` och `copy3` räknar verifieringsrundor med noll förslag, ett eller
tre MTP-förslag respektive tre kopierade förslag. De mäter valda bredder.
Hur många förslag som godkändes kräver separata räknare. Verktyget
kontrollerar summan mot antalet rundor, kopplar serverloggen till
HTTP-anropet och kontrollerar indatans och utdatatokens signaturer.

Ett separat försök gav varje ny observation av andra och tredje
MTP-förslaget vikten 1/6 i stället för 1/50 i beslutet att fortsätta
efter första förslaget. Den snabbare skattningen användes bara när
första förslagets skattade acceptans var minst 90 %. Båda armarna
körde samma binär utan tidsprofilering. För att ge skrivbordet mer
utrymme minskade vi expertcachen lika för A och B. Vid 16 GB hade
båda träffbonus 116. Alla 88 HTTP-signaturer inklusive uppvärmning
matchade den tidigare profilen.

| 20 svar per arm, A → B | 16 GB, 1 624 platser | Full, 6 293 platser |
| --- | ---: | ---: |
| Verifieringsrundor | 2 700 → 2 469 | 2 426 → 2 270 |
| Token/s efter första text, utan EOS | 110,20 → 111,15 | 218,55 → 224,95 |
| Första text, ms | 1 151 → 1 167 | 690 → 684 |
| Tid för alla anrop, s | 55,61 → 55,66 | 30,23 → 29,64 |
| Topp inklusive skrivbord, MiB | 14 780 → 14 752 | 29 715 → 29 605 |

Vid 16 GB sparade B 231 rundor utan att spara tid. Med full budget
tog B 136 ms längre i ena ordningen och 721 ms kortare i den andra.
Vi behåller ordinarie skattning. Nästa jämförelse bör väga in vad
en extra verifierad position kostar i hämtade expertvikter.

### Kopieringskontroll med en annan källtext

Tre separata avsnitt på 4 096 token ur L32 fick syntetiska upprepningar.
I första fallet upprepades början exakt, i andra ersattes slutet av
upprepningen. I tredje fallet fanns två tidigare versioner med olika
fortsättningar. Vi jämförde ordinarie val med försöket som ger kopiering
förtur efter sex träffar i följd vid minst 32 matchande token.

| RTX 5090 med 16 GB-budget, två ordningar | Motorns tok/s | Hela anropet, ms |
| --- | ---: | ---: |
| Exakt upprepning | 91,50 → 105,90 | 5046 → 4481 |
| Avbruten upprepning | 85,10 → 80,45 | 5364 → 5617 |
| Två möjliga fortsättningar | 90,45 → 94,40 | 5250 → 5069 |
| Chatt, struktur och prosa i medel | 105,83 → 106,37 | 5289 → 5270 |

Alla 56 svar inklusive uppvärmning matchade mellan armar och ordningar.
Två avbrutna körningar uteslöts. Den första nådde 16 414 MiB, den andra
fick för få expertplatser. Omkörningen behöll exakt samma kapacitet
som första ordningen. Högsta uppmätta minne i de godkända körningarna
var 15 502 respektive 31 268 MiB. Med full budget minskade medeltiden
för alla sex fall med 0,42 %. I det avbrutna upprepningsfallet med
16 GB pausade MTP i 192 rundor i båda försöken mot 64 och 0 i
referensen. Försämringen behöver undersökas före ett standardbyte.

### Experttrafik per verifieringsbredd

Kör `python -I bench/m5_fork_width.py KATALOG` efter en verifierad
`matchedForkSlot` med den nya servern. Samma GPU-kärna som summerar
tider vid återföreningen av strömmarna räknar nu även hur många
experter de 28 verifieringslagren hämtade vid respektive bredd.
Räknarna används när `M5_TIME_FORKS=1`. Ingen ny synkronisering krävs.
Verktyget kontrollerar antal lager mot antalet rundor, samt hämtningstid
och exponerad väntan mot totalsummorna. Hämtningar utanför de 28 lagren
ingår bara i serverns övergripande statistik.

Resultat per runda för två svenska konversationer i två ordningar.
Alla 88 HTTP-signaturer inklusive uppvärmning matchade referensen.
Uppvärmningen ingår inte i tabellen. Mätningen avser hela avkodningen.

| Profil | Bredd | Rundor | Expertvikter, MB | Exponerad väntan, ms |
| --- | ---: | ---: | ---: | ---: |
| 16 GB LRU | 2 | 2 398 | 514 | 5,79 |
| 16 GB LRU | 4 | 103 | 1 140 | 16,41 |
| 16 GB bonus 116 | 2 | 2 364 | 408 | 4,30 |
| 16 GB bonus 116 | 4 | 107 | 946 | 13,17 |
| Full LRU A | 2 | 2 084 | 66 | 0,36 |
| Full LRU A | 4 | 302 | 87 | 0,42 |

Bredd två verifierar ett MTP-förslag tillsammans med starttoken.
Bredd fyra kan verifiera tre MTP-förslag eller tre kopierade token.
Vid 16 GB med bonus var 30 av 107 breda rundor kopiering.
Den adaptiva väljaren använde olika bredder vid olika positioner.
För att isolera effekten av MTP-djup behöver båda djupen därför
även köras separat på samma svar med kopiering avstängd.

### Fast MTP-djup och experttrafik

Kör `-VramVariant matchedForkDepth` i lägena `widelimit` och
`widelimitrev` med samma server byggd med `-DM5_REUSE_EXPERIMENT`.
A använder ett förslag och B tre. Kopiering är avstängd, båda har
träffbonus 116 vid 16 GB och LRU vid full budget. Läs varje resultat
med `python -I bench/m5_fork_width.py KATALOG`.

Alla 88 HTTP-signaturer inklusive uppvärmning matchade referensprofilen.
Varje arm genererade 5 250 token över 20 svar efter uppvärmning. Tabellen
summerar de 28 verifieringslagren under avkodningen.

| Mått, ett → tre förslag | 16 GB | Full budget |
| --- | ---: | ---: |
| Rundor | 2 664 → 1 606 | 2 664 → 1 606 |
| Hämtade expertvikter, GB | 1 117 → 1 371 | 166 → 205 |
| Exponerad väntan, s | 11,81 → 18,58 | 0,87 → 1,37 |

Tre förslag sparade 39,7 % av rundorna. Vid 16 GB ökade samtidigt
väntan med 6,77 s, vid full budget med 0,50 s. Det motiverar separata
hastighetsprov per minnesbudget utan profilering.

### Ett eller tre MTP-förslag utan profilering

`-VramVariant matchedDepth13` i lägena `widelimit` och `widelimitrev`
behåller inställningarna från `matchedForkDepth` utan GPU-tidmätning,
hämtstatistik eller tidsstämplar för enskilda token. En binär i alla
armar, kopiering avstängd, bonus 116 bara vid 16 GB. Kör
`bench/m5_chat_pair.py` med tidigare `matchedFork` som profil och
de två vanliga körningarna. Alla 88 signaturer matchade.

| 20 svar per arm, ett → tre förslag | 16 GB | Full budget |
| --- | ---: | ---: |
| Token/s efter första text, utan EOS | 124,79 → 122,56 | 208,26 → 243,25 |
| Synliga tecken/s inklusive väntan | 142,53 → 133,20 | 236,31 → 250,58 |
| Första synliga text, ms | 1 092 → 1 243 | 664 → 702 |
| Hela anropen, summa s | 50,63 → 54,18 | 30,54 → 28,80 |
| Topp inklusive skrivbord, MiB | 15 515 → 15 846 | 30 398 → 30 334 |

Vid 16 GB gick ett förslag snabbast i båda ordningarna. Vid full budget
gav tre förslag 16,8 % högre takt efter första text och 5,7 % kortare
total tid. Första text kom dock 37 ms senare i medel. De fyra JSON-svaren
sparade 1,82 s medan de tolv korta svaren tillsammans tog 0,50 s längre.
Jämförelsen gäller två fasta djup. Den visar ännu ingen vinst mot
den adaptiva väljaren.

### Ett eller två MTP-förslag utan profilering

`-VramVariant matchedDepth12` byter B till två förslag. Samma upplägg
som ovan, med nya mätningar för båda armarna. Alla 88 signaturer matchade.
Med `--by-case` visar `m5_chat_pair.py` även `mtp2`, antalet rundor
med två förslag och tre verifierade positioner.

| 20 svar per arm, ett → två förslag | 16 GB | Full budget |
| --- | ---: | ---: |
| Token/s efter första text, utan EOS | 124,31 → 133,50 | 207,11 → 244,37 |
| Synliga tecken/s inklusive väntan | 141,88 → 144,79 | 234,53 → 257,03 |
| Första synliga text, ms | 1 098 → 1 147 | 671 → 669 |
| Hela anropen, summa s | 50,86 → 49,84 | 30,77 → 28,07 |
| Topp inklusive skrivbord, MiB | 15 541 → 15 540 | 30 296 → 30 313 |

Två förslag minskade totaltiden i båda körordningarna vid båda
budgetarna. Med 16 GB tog de tolv korta svaren tillsammans 457 ms
längre och första text kom i medel 48 ms senare över alla svar.
Med full budget minskade totaltiden 8,8 %. Nästa test börjar med
ett förslag och byter till två när första synliga text skickats.
Referensen är då den adaptiva väljaren.

### Byte av MTP-djup vid första synliga text

Försöket började med ett förslag och gick över till två från nästa
verifieringsrunda efter första synliga text. A använde ordinarie
adaptivt val, B det fasta bytet. Samma binär i båda armarna med bonus
116 vid 16 GB, utan tidsprofilering. Två ordningar per test.

| Uppgift, adaptivt → fast byte | 16 GB, summa s | Full budget, summa s |
| --- | ---: | ---: |
| Två orderchattar, 20 svar | 51,96 → 49,06 | 29,92 → 28,43 |
| Svensk förklarande text och följdfrågor, 10 svar | 54,99 → 57,48 | 30,77 → 31,64 |
| Python med följdfrågor, 10 svar | 32,20 → 31,45 | 17,13 → 17,02 |

I orderchatt ökade takten efter första text från 122,32 till 133,09
token/s vid 16 GB och från 220,59 till 241,46 vid full budget. Första
text kom i medel 26 respektive 4 ms tidigare. I de två nya samtalen
tillsammans blev totaltiden däremot 2,0 respektive 1,6 % längre.
Det fasta bytet lämnas utanför standardmotorn.

Alla 88 signaturer för orderchatt matchade referensprofilen. De 88
anropen för de nya samtalen matchade mellan armar och ordningar.
Första körningen av de nya samtalen underkändes först av kontrollen
för långa orderlistor. Den förutsatte att 48 av 51 token i den korta
första frågan skulle återanvändas. Vi kontrollerade därför sparade
anrop mot referensarmens exakta indatasignaturer, frågelängder och
uppmätta cachelängder. Samma värden krävdes i omvänd ordning.

### Acceptansstyrd MTP i den integrerade servern

Tillvalet `M5_VISIBLE_GATE=1` gäller strömmande chatt med `--spec` i
adaptivt läge utan `--exp-tile`. Det är avstängt som standard.
När första synliga text har skickats följer väljaren hela rundor
från nästa fönster. Flera token i samma runda räknas bara en gång.
Om minst 15 av 16 första förslag godkändes får nästa fönster två förslag.
För att fortsätta krävs dessutom minst 43 behållna positioner på 16
rundor inklusive starttoken. Paus, kopiering eller en runda utan utkast
nollställer observationerna. Tillståndet tillhör ett enskilt svar.

Kör `-VramVariant matchedGate` med `widelimit` och `widelimitrev` i
`bench/m5_e2e_run.ps1`. I jämförelsen krävs ett serverbygge med
`-DM5_REUSE_EXPERIMENT` för träffbonus 116 på båda armar vid 16 GB.
Båda armar använder LRU med full budget. Bara B får den nya väljaren.
Mätningen saknar GPU-tidmätning och tokenstämplar. Kontrollera per svar
med `m5_chat_pair.py --by-case` och en verifierad `matchedFork` som
referens. CPU-testet `bench/m5_visible_gate_test.cpp` kan byggas med en
C++17-kompilator utan CUDA. Kör med aktiverade assert-kontroller.

| Orderchatt, 20 svar per arm, A → B | 16 GB | Full budget |
| --- | ---: | ---: |
| Token/s efter första text, utan EOS | 122,96 → 134,48 | 212,75 → 234,41 |
| Synliga tecken/s inklusive väntan | 139,92 → 146,10 | 237,30 → 248,82 |
| Första synliga text, ms | 1 118 → 1 134 | 676 → 684 |
| Tid för alla anrop, s | 51,57 → 49,39 | 30,41 → 29,00 |
| Topp inklusive skrivbord, MiB | 15 556 → 15 696 | 30 495 → 30 561 |

Samtliga 88 signaturer inklusive uppvärmning matchade referensprofilen.
Totaltiden sjönk i båda ordningarna, men första text kom i medel
16 respektive 8 ms senare. Förbättringen gällde främst tabeller och JSON.

Oberoende kontroll med samma svenska prosa- och Python-samtal som
i försöket med fast byte, två ordningar. Alla 88 signaturer matchade
tidigare referenssvar, med samma cachade prefix. Totaltiden för de
20 svaren gick från 87,34 till 87,06 s vid 16 GB och från 47,76 till
47,38 s vid full budget. Python vid 16 GB tog 0,14 s längre över tio
svar. Skillnaderna är små och ordningarna gav olika utfall med full
budget. Väljaren använde två förslag i bara 85 respektive 87 rundor i
kontrollen, mot 1 117 respektive 1 089 rundor i orderchatten.
Ingen generell hastighetsvinst för prosa eller kod är belagd.

### Profil av den integrerade väljaren, 22 december 17.00

Kör `-VramVariant matchedForkGate` med `-Mode widelimit` och
`widelimitrev`. Samma villkor som för matchedGate med synlighetsräknare
och GPU-tider aktiverade i båda armarna. Använd `m5_visible_split.py`
för delen efter första text och `m5_fork_width.py` för hela svarets
fördelning per bredd. Bredd tre innebär ett ankare och två förslag.
88/88 signaturer matchade referensen inklusive uppvärmning.

Summor efter första text för 20 svar per arm i orderchatten.
Profileringens tider ska hållas isär från vanlig körning ovan.

| Budget | Rundor A → B | Hämtade GB | Exponerad väntan, s | Tid efter första text, s |
| --- | ---: | ---: | ---: | ---: |
| 16 GB | 1 793 → 1 277 | 764,78 → 756,13 | 8,001 → 8,199 | 29,31 → 26,79 |
| Full | 1 475 → 1 254 | 78,82 → 76,47 | 0,284 → 0,265 | 16,27 → 15,01 |

Vid 16 GB sjönk antalet rundor med 28,8 % medan trafikvolymen bara
sjönk med 1,1 %. Väntan ökade i båda ordningarna. Två strukturerade
svar per ordning stod för 6,58 av 8,20 s väntan i B. Med full budget
stod väntan för 1,8 % av tiden i B. Profilera härnäst produkterna vid
bredd tre separat. Väljaren aktiveras selektivt, så ett medelvärde
per bredd innehåller också skillnader mellan uppgifterna.

### Isolerade matrisprodukter vid bredd tre

`--bench-window` mäter nu även tre positioner. Produkter i samma
GPU-start fick tidigare samma utdataadress. Nu har de egna ytor.
Jämför endast inom den nya mätningen. Median av tre processer på
RTX 5090, där varje deltest tar bästa tiden av tre CUDA-grafkörningar
med 200 upprepningar. Nollindata och inga expertöverföringar.

| Tid i µs | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| Delad expert | 760,9 | 793,0 | 967,1 | 821,9 |
| Attention | 258,0 | 277,1 | 337,0 | 297,6 |
| Alla uppmätta matrisprodukter | 3 077,3 | 3 209,9 | 3 645,2 | 3 646,8 |

Den delade experten tog längre tid vid tre än vid fyra positioner
i alla tre körningarna. Nästa test är att ändra arbetets fördelning
i just den kärnan och jämföra utdata bit för bit. Mätningen säger
inget om hur mycket snabbare en hel chatt skulle bli.

### FP8 med tre positioner, 22 december 17.12

`--fp8-three` väljer fyrfaldig looputrullning för en ensam E4M3-matris
med tre positioner, fast bredd och PDL av. Ordningen på summeringen
är oförändrad. Tillvalet är avstängt som standard.

I ett lokalt isolerat försök jämfördes 64, 128 och 256 trådar per
block och utrullning 1, 2 och 4 på den delade expertens 56 matriser.
Alla nio kombinationerna gav bitvis identiska utdata på samma
deterministiska vektor per position, totalt 602 112 flyttal per variant.
Separat kontroll av den integrerade varianten med 256 trådar och
utrullning 4 gav samma bitar. Median av 50 alternerande GPU-mätningar
per variant med CUDA-händelser var 1 027 mot 868 µs. Här användes
direkta float-indata utan att mäta aktiveringskvantisering.

`-VramVariant matchedFp8Three` med `widelimit` och `widelimitrev`
aktiverar MTP-väljaren i båda armarna och FP8-tillvalet bara i B.
88/88 signaturer matchade, inklusive uppvärmning. 20 mätta svar per
arm och budget. Ingen instrumentering av expertväntan i dessa körningar.

| Mått A → B | 16 GB | Full budget |
| --- | ---: | ---: |
| Tid för alla svar, s | 48,871 → 48,814 | 28,259 → 28,113 |
| Första text, ms | 1 112 → 1 114 | 671 → 674 |
| Token/s efter första text, utan EOS | 134,87 → 135,35 | 242,02 → 245,58 |
| Synliga tecken/s inklusive väntan | 147,65 → 147,83 | 255,35 → 256,68 |
| Topp inklusive skrivbord, MiB | 15 244 → 15 244 | 30 127 → 30 126 |
| Rundor med tre positioner | 1 118 → 1 117 | 1 063 → 1 080 |

Full budget gav 98 respektive 49 ms kortare tid i de två ordningarna.
Vid 16 GB bytte skillnaden tecken. Den adaptiva väljaren tog delvis
olika beslut trots samma svar. Den isolerade vinsten på 15,5 % kan
därför inte överföras till chatt. Kontrollera härnäst en fast sekvens
av verifieringar och hur mycket av arbetet som överlappar experthämtning.

### Samtidig experthämtning och beräkning, 22 december 17.20

`-VramVariant matchedForkFp8` med `widelimit` och `widelimitrev`
låser båda armarna till två MTP-förslag utan kopiering. Bara B har
`--fp8-three`. Bonus 116 vid 16 GB. Samtliga 88 signaturer inklusive
uppvärmning matchade tidigare referens. Kontrollsummor för utkastens
token-ID och konfidens samt antalet utkast matchade mellan armar,
budgetar och ordningar. Inom varje budget matchade även hämtade byte
och antal rundor per svar.

Med `M5_TIME_FORKS=1` mäter motorn nu även start och slut för den
delade experten på huvudströmmen. `m5_visible_split.py` redovisar
överlappet med hämtningen som tidsintervallens skärning. `tail_ns`
är delen av den delade expertens arbete som återstår när den routade
grenen är klar. `late_ns` är väntan i andra riktningen. Överlapp
är inte samma sak som sparad tid. Båda grenarna kan använda samma
GPU-resurser och mätpunkterna har egen kostnad.

Summor efter första text, 20 svar och 34 440 lager per arm och budget.
Profilerade körningar med fast djup, avsedda att förklara tidsåtgången.

| Mått A → B | 16 GB | Full budget |
| --- | ---: | ---: |
| Hämtade GB | 777,23 → 777,23 | 76,06 → 76,06 |
| Delad expert, ms | 3 786 → 3 794 | 1 816 → 1 671 |
| Samtidigt med hämtning, ms | 3 235 → 3 281 | 227 → 224 |
| Delad expert kvar efter routad gren, ms | 176 → 150 | 952 → 820 |
| Routad gren sist, andel lager | 81,55 → 81,57 % | 10,78 → 10,80 % |
| Väntan på routad gren, ms | 8 316 → 8 270 | 200 → 208 |
| Hela tiden efter första text, ms | 26 788 → 26 693 | 14 727 → 14 541 |

I 16 GB-profilen överlappade 85,4 % av den delade expertens tid
med hämtning i A. Hela den delade expertens intervall krympte inte.
Vid full budget överlappade bara 12,5 % och intervallet krympte med
145 ms. Fokusera vid 16 GB på hämtade byte och väntan på den routade
grenen. Vid full budget är matrisprodukterna fortsatt relevanta.

### Längre experthistorik vid 16 GB, lokal simulering

`m5_route_compare.py` redovisar också `history232`. Samma regel som
`history`, med ett avdrag per 232 placeringssteg i stället för 174.
Historiken följer experten även efter utbyte. Körningen på de två
tidigare matchedOne384-spåren reproducerade GPU:ns referensplacering
inklusive uppvärmning. Tabellen utesluter uppvärmning. Varje rad
omfattar sex fall med både adaptiv och fast MTP.

| Ursprungligt spår | Budget | slot | history | history232 |
| --- | --- | ---: | ---: | ---: |
| 14.18 | 16 GB | 462 693 | 457 733 | 451 475 |
| 14.23 | 16 GB | 462 743 | 459 224 | 448 727 |
| 14.18 | Full | 86 620 | 87 178 | 87 106 |
| 14.23 | Full | 86 602 | 87 124 | 87 034 |

Vid 16 GB sjönk hämtningarna mot slot i 24 av 24 jämförelser,
sammanlagt 2,7 %. Vid full budget blev summan sämre. Parametrarna
valdes på dessa spår, som återanvänder samma frågor. Detta är ett
urval inför nya GPU-test och säger inget om faktisk tidsvinst.

### Experthistorik på GPU, 22 december 17.30

Prototyp bakom `-DM5_REUSE_EXPERIMENT`. `M5_DECODE_BONUS=232`
väljer historik per expert. En träff ger 116 steg i bonus, upp till
fyra enheter. Räknaren tappar en enhet per 232 hela steg sedan senaste
besök och överlever utbyte. Vid varje ny avkodning börjar bara redan
inlästa experter på ett, med sina befintliga tidsstämplar. Varje unik
expert får ett besök per grupp, även om flera positioner väljer den.

För kontroll av placeringen, bygg även med `-DM5_TRACE_DECODE`, sätt
`M5_PROFILE_ROUTES=1` och `M5_PROFILE_HISTORY=1`, kör `-Mode vram`
med `-VramVariant matchedOne384` och jämför med `m5_route_compare.py`.
Endast 16 GB använder historik. Full budget kör LRU. Alla 28 svar
inklusive uppvärmning matchade tidigare referens. Simuleringen
återskapade GPU:ns ägare och tidsstämplar för varje plats samt antalet
hämtningar per lager i samtliga fall.

Utan uppvärmning hämtade historik på GPU 221 078 experter med adaptiv
MTP och 227 559 med ett fast förslag vid 16 GB. Med träffräknaren
skulle samma val ha krävt 227 246 respektive 234 732 hämtningar enligt
simuleringen. Det motsvarar 2,9 % mindre trafik totalt.

Separat tidsprov byggt utan spårning. Ta bort båda profilvariablerna
och kör `-Mode vram` med `matchedSlot384History` respektive
`matchedSlot384HistoryReverse`. Jämför katalogerna med
`m5_one_compare.py`. Samma binär i båda armar, vid 16 GB träffräknare
116 i A och historik 232 i B. Full budget kör LRU i båda som kontroll.
56/56 signaturer matchade spårningsprovet. Sex fall per ordning,
512 genererade token för korta och 384 för långa frågor.

| 16 GB, två ordningar | Träffräknare | Historik |
| --- | ---: | ---: |
| Tid för 12 svar, s | 73,533 | 72,676 |
| Första text i medel, ms | 1 547 | 1 546 |
| Synliga tecken/s inklusive väntan | 257,52 | 260,55 |
| Chatt, motorns token/s | 100,35 | 101,55 |
| Prosa, motorns token/s | 109,70 | 109,55 |
| Struktur, motorns token/s | 110,35 | 114,00 |
| Topp inklusive skrivbord, MiB | 15 463 | 15 452 |

Totaltiden sjönk med 483 respektive 374 ms i de två ordningarna,
1,17 % sammantaget. Prosa tog 12 ms längre totalt. Full budget
gav 41,723 mot 41,709 s och 30 329 MiB som mest i båda armarna.
Detta är samma frågefamilj som i den tidigare simuleringen.
Behåll historiken som tillval tills oberoende samtal har testats.

### Experthistorik med MTP-väljaren i chatt, 22 december 17.43

`-VramVariant matchedHistoryChat` med `widelimit` och `widelimitrev`.
Samma experimentbygge utan spårning i båda armarna och
`M5_VISIBLE_GATE=1` i båda. Vid 16 GB jämförs träffräknare 116 i A
med historik 232 i B. Full budget kör LRU i båda som kontroll.
Orderchatten gav 88/88 matchande signaturer inklusive uppvärmning.
20 mätta svar per arm och profil.

| Orderchatt A → B | 16 GB | Full budget, kontroll |
| --- | ---: | ---: |
| Tid för alla svar, s | 48,650 → 47,612 | 28,215 → 28,199 |
| Första text, ms | 1 111 → 1 109 | 670 → 671 |
| Token/s efter första text, utan EOS | 135,95 → 141,22 | 242,37 → 243,19 |
| Synliga tecken/s inklusive väntan | 148,33 → 151,56 | 255,75 → 255,89 |
| Topp inklusive skrivbord, MiB | 15 369 → 15 376 | 30 251 → 30 252 |

Vid 16 GB minskade totaltiden med 2,1 % och båda ordningarna vann tid.
Båda armarna använde tre positioner i 1 117 rundor. Tabell- och
JSON-svaren stod för 782 av totalt 1 038 ms i tidsvinst.

Separat lokal kontroll med tidigare prosa- och Python-samtal.
Första ordningens summering använde först orderchattens prefixregel.
Efter återställning av den tidigare referenskontrollen granskades samma
rådata på nytt. Enda ändringen mellan körskriptens kontrollsummor var
valideringen av frågehash, frågelängd och cachat prefix. Båda
ordningarna matchade tidigare referens i 88/88 anrop. Vid 16 GB gick
totaltiden från 87,09 till 86,48 s och första text från 3 527 till
3 512 ms. Kontrollarmarna med oförändrad full budget skilde mer
(47,49 mot 46,63 s). Ingen säker vinst för prosa eller Python.

### Var går tiden före första synliga texten? 22 december 17.58

Kör `-VramVariant matchedForkHistory` med `widelimit` och
`widelimitrev`. Samma cacheval och MTP-väljare som matchedHistoryChat.
Båda armarna profileras. Vid första synliga text sparas antalet redan
verifierade rundor. Efter svaret summerar servern deras befintliga
tider per bredd, kopiering och provrunda. Inga nya GPU-synkroniseringar
behövs för denna uppdelning. `m5_visible_split.py` kontrollerar
rundor, kopieringar och antal godkända positioner mot gränsen.
En runda kan även omfatta någon position efter första synliga token.

88/88 signaturer för orderchatt och 88/88 i den separata lokala
kontrollen med prosa och Python matchade tidigare referenser, inklusive
uppvärmning. Tabellen gäller B, med historik vid 16 GB och LRU vid
full budget. Summor i sekunder över 20 mätta svar per rad. Kolumnen
för verifiering ingår i genereringstiden. Väntan på experter är ett
övre estimat inom verifieringen och ska inte adderas separat.

| Uppgift | Budget | Till första motortoken | Generering därifrån till synlig text | Varav verifiering | Varav expertväntan | Till första synliga text, klient |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prosa och Python | 16 GB | 15,08 | 55,45 | 48,46 | 14,98 | 70,76 |
| Prosa och Python | Full | 7,64 | 32,14 | 25,60 | 1,29 | 40,01 |
| Orderchatt | 16 GB | 7,29 | 14,76 | 12,80 | 4,04 | 22,27 |
| Orderchatt | Full | 3,87 | 9,38 | 7,66 | 0,62 | 13,48 |

Före synlig text i prosa och Python vid 16 GB var alla 106
MTP-rundor med tre förslag tvingade prov. De tog 3,35 s för 209
godkända positioner inklusive ankare. Samtidigt skapade motorn
1 267 utkast i rundor där bara ankaret verifierades. I orderchatten
var 27 av 31 breda MTP-rundor tvingade prov. När ett förslag
verifierades utanför provrundor i orderchatten godkändes 646 av 674.
Detta är ett selekterat urval. Nästa jämförelse bör pröva glesare
breda prov före första text, med oförändrad kalibrering och
kontroll av eventuella förluster efter första text.

### Smalare prov före synlig text, lokal prototyp 22 december 18.14

A använder vanliga provrundor. B ersätter de extra breda MTP-proven
med ett förslag i runda 32, 96, 160 och så vidare fram till första
synliga text. Ordinarie kostnadskalibrering var 128:e runda bevaras.
Båda armarna använder den synliga MTP-väljaren, historik 232 vid
16 GB och LRU vid full budget. Samma binär per jämförelse, utan
tidsprofilering. Två ordningar, 20 svar per arm och profil.
176/176 signaturer och cachade prefix matchade referensproven
inklusive uppvärmning. Token/s efter första text beräknades från
referensens tokengräns och exkluderar EOS.

| A → B | Ändrade prov | Första text, ms | Token/s efter första text | Totaltid, s | Topp B, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prosa och Python, 16 GB | 63 | 3 502 → 3 463 | 112,78 → 111,69 | 86,47 → 85,87 | 15 387 |
| Prosa och Python, full | 57 | 1 982 → 1 964 | 228,45 → 230,63 | 47,76 → 47,33 | 30 269 |
| Orderchatt, 16 GB | 16 | 1 105 → 1 103 | 141,97 → 141,62 | 47,40 → 47,42 | 15 376 |
| Orderchatt, full | 12 | 666 → 662 | 242,40 → 243,89 | 28,14 → 27,97 | 30 251 |

För prosa och Python kom första text tidigare i båda ordningarna.
Vid full budget bytte skillnaden i totaltid tecken mellan ordningarna.
Vid 16 GB sjönk skrivhastigheten något i båda uppgiftsgrupperna.
Vi behåller ordinarie provschema och låter prototypen stanna lokalt.

### Separat MTP-val före första text, lokal prototyp 22 december 18.28

B kör en extra instans av samma acceptansregel med 16 rundor
redan före synlig text. När första texten skickas börjar den
ordinarie väljaren med tom historik i båda armarna. Samma inställningar
och kontroll som i föregående prov med ordinarie provschema i båda.
176/176 signaturer och cachade prefix matchade referenserna.

| A → B | Svar med två tidiga förslag | Första text, ms | Token/s efter första text | Totaltid, s | Topp B, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prosa och Python, 16 GB | 1/20 | 3 567 → 3 520 | 112,94 → 112,63 | 87,75 → 86,86 | 15 465 |
| Prosa och Python, full | 4/20 | 2 017 → 1 999 | 224,32 → 232,47 | 48,60 → 47,95 | 30 349 |
| Orderchatt, 16 GB | 4/20 | 1 112 → 1 114 | 141,33 → 141,47 | 47,65 → 47,67 | 15 695 |
| Orderchatt, full | 4/20 | 676 → 668 | 241,60 → 239,90 | 28,39 → 28,34 | 30 792 |

Prosa och Python vid 16 GB såg ut att vinna 887 ms, men 782 ms av
skillnaden kom i de 19 svar där B aldrig växlade till två tidiga
förslag. Vid full budget tog de fyra svar där B växlade 78 ms längre
sammanlagt. Orderchatten gav olika tecken på skillnaden i totaltid
beroende på ordning. Resultaten räcker inte för att ändra motorn.

### Väntan före tokenval, lokal prototyp 22 december 18.44

A väntar på GPU:n efter utkastarens steg och efter verifieringen.
B köar tokenvalet direkt på samma CUDA-ström och väntar fortfarande
före läsning på CPU. Den separata profilen använder två markörer
med GPU:ns globala klocka runt respektive vänteställe i båda armarna.
44/44 signaturer matchade. Summan av intervallen över tio orderchattsvar
gick från 77,09 till 5,95 ms vid 16 GB och från 79,49 till 5,73 ms vid
full budget. Intervallen inkluderar markörkostnad. I B kan värdtid för
beräkning flytta till nästa delmoment. Jämför därför hela svar.

Utan markörer matchade 176/176 signaturer och cachade prefix i de
godkända körningarna. Två ordningar, 20 svar per arm och profil.
Första försöket med prosa och Python uteslöts före jämförelsen då
16 GB gav 1 856 av begärda 1 943 expertplatser. Dessa samtal kördes
sedan i båda ordningarna med 1 769 respektive 6 438 platser i båda
armarna. Orderchatten behöll sin tidigare kapacitet.

| A → B | Första text, ms | Token/s efter första text | Totaltid, s | Topp A → B, MiB |
| --- | ---: | ---: | ---: | ---: |
| Orderchatt, 16 GB | 1 146 → 1 129 | 136,24 → 138,78 | 49,28 → 48,46 | 15 921 → 15 458 |
| Orderchatt, full | 682 → 681 | 237,05 → 238,24 | 28,80 → 28,70 | 30 632 → 30 346 |
| Prosa och Python, 16 GB | 3 610 → 3 616 | 110,54 → 110,30 | 88,98 → 89,13 | 16 121 → 15 712 |
| Prosa och Python, full | 2 022 → 1 993 | 225,28 → 248,85 | 48,66 → 47,30 | 30 472 → 30 187 |

Prosa och Python krävde 4 400 → 4 265 rundor vid full budget och
4 920 → 5 169 vid 16 GB. Orderchatten vid 16 GB krävde 2 195 i
båda armarna. Vissa tidsskillnader överstiger de uppmätta intervallen.
Kontrollera med fast MTP-djup och jämför utkastens kontrollsummor
innan någon ändring av ordinarie motor.

### Väntan före tokenval med låst utkastare, 22 december 19.06

Samma lokala prototyp, utan GPU-markörer. Ett fast MTP-förslag per
runda, ingen kopiering eller synlighetsstyrning. Båda uppgiftsgrupperna
använde 1 769 platser vid 16 GB och 6 438 vid full budget, med historik
232 respektive LRU. Två ordningar, 20 svar per arm och profil.
176/176 signaturer och cachade prefix matchade referensen inklusive
uppvärmning. Utkastens ID- och konfidenskontrollsummor var identiska
mellan armar, profiler och ordningar. Varje arm verifierade 2 664
rundor i orderchatten och 4 288 i prosa och Python utan uppvärmning.

| A → B | Första text, ms | Token/s efter första text | Totaltid, s | Topp A → B, MiB |
| --- | ---: | ---: | ---: | ---: |
| Orderchatt, 16 GB | 1 116 → 1 116 | 126,52 → 127,34 | 50,70 → 50,53 | 15 356 → 15 609 |
| Orderchatt, full | 666 → 656 | 212,43 → 215,48 | 30,24 → 29,79 | 30 198 → 29 713 |
| Prosa och Python, 16 GB | 3 581 → 3 599 | 113,12 → 112,80 | 88,01 → 88,41 | 14 785 → 15 383 |
| Prosa och Python, full | 1 949 → 1 933 | 208,09 → 210,06 | 47,88 → 47,49 | 29 659 → 29 616 |

Med full budget vann B i båda ordningarna i båda uppgiftsgrupperna,
1,07 % kortare totaltid sammantaget. Vid 16 GB förlorade prosa och
Python i båda ordningarna. Behåll ordinarie väntan som standard.
Prova direkt köning av tokenval som tillval vid full budget. Håll
isär profilering och tidsprov eftersom värdens delmätningar annars
kan hänföra återstående GPU-arbete till nästa moment.

### Kedjat tokenval med adaptiv väljare, 22 december

Försöket med fast djup ovan räckte inte för att ändra motorn. I en lokal
serverversion fick GPU:n köa tokenval på samma CUDA-ström direkt efter
utkast och verifiering. Värden väntade fortfarande innan den läste resultat.
Bara full B använde ändringen. Båda 16 GB-armarna körde samma kontroll
med historik 232. Alla fyra använde adaptivt djup med synlighetsvillkoret.
1 769 respektive 6 438 expertplatser. Två ordningar per uppgiftsgrupp,
176/176 matchande signaturer och cachelängder inklusive uppvärmning.
Tider utan uppvärmning, 20 svar per rad och arm. Första text är medelvärde
i ms. Efter första text räknas återstående token utan EOS per sekund.

| Uppgift | Budget | Första text A → B | Token/s A → B | Totalt s A → B | Max MiB |
|---|---|---:|---:|---:|---:|
| Orderchatt | Full | 666 → 668 | 249,14 → 245,89 | 27,734 → 27,966 | 29 522 |
| Prosa och Python | Full | 1 987 → 1 991 | 245,08 → 214,69 | 47,296 → 48,455 | 30 019 |
| Orderchatt | 16 GB | 1 122 → 1 125 | 128,91 → 128,51 | 50,313 → 50,454 | 14 661 |
| Prosa och Python | 16 GB | 3 563 → 3 585 | 113,01 → 107,94 | 87,660 → 88,881 | 15 129 |

Full budget tog sammanlagt 1,85 % längre tid. Prosa och Python krävde
4 210 → 4 416 rundor, men även den oförändrade 16 GB-kontrollen varierade
från 4 970 till 5 189. På full budget låg nästan hela tidstappet för
prosa och Python i första ordningen (+1 175 ms mot −16 ms i andra).
Det går därför inte att tillskriva hela skillnaden de borttagna väntetiderna.
Första prosasvaret krävde fler rundor i båda ordningarna (696 → 722
och 696 → 730). Behåll ordinarie synkronisering. Nästa kontroll är att
skilja variation i väljarens beslut från tid per verifieringsrunda.

### Varför antalet rundor ändras vid identiska svar

Lokal diagnostik på samma prosa och Python som ovan. A använde ordinarie
tidsmätning. B låste väljarens uppskattningar för fönster 1/2/4 och per
utkast till 6,25/7,7/11/0,8 ms respektive 10/16/24/1 ms vid 16 GB.
Pausregeln i B använde fönsterkostnad plus antalet utförda utkast gånger
utkastkostnaden. Sannolikhetstabeller och verifiering var fortsatt aktiva.
Besluten sparades i minnet och skrevs till loggen efter genereringen.

88/88 anrop matchade referensens signatur och cachelängd. Vid omvänd
körordning ändrades beslutssekvensen för 19 av 20 uppgifter med A och
0 av 20 med B, exklusive uppvärmning. Första skillnaden med A var 18
gånger ett annat verifieringsfönster och en gång ett annat antal utkast.
På första prosasvaret vid 16 GB skilde sig redan runda två. Samma
konfidens 0,85215 gav uppskattad träffsannolikhet 0,70. För att verifiera
ett utkast måste den överstiga kostnadskvoten fönster 2 / fönster 1
minus ett. Gränsen var 0,787 i ena körningen och 0,633 i den andra.
Resultatet blev 862 respektive 769 rundor, varav 256 respektive 64
med paus. Med låsta kostnader blev det 812 rundor och 128 med paus båda gångerna.

| Budget | Första text ms A → B | Token/s efter första text A → B | Totalt s A → B | Max MiB |
|---|---:|---:|---:|---:|
| Full | 2 014 → 1 990 | 225,13 → 234,64 | 48,507 → 47,702 | 29 692 |
| 16 GB | 3 638 → 3 598 | 110,20 → 110,45 | 89,575 → 88,752 | 14 818 |

Det här isolerar effekten av tidsberoende beslut. Profileringen omfattar
loggning och två körordningar på ett kort. Kostnaderna är valda för
diagnostik och saknar validering på annan hårdvara. Nästa test bör
stabilisera kvoten med flera mätningar per fönster och behålla möjligheten
att anpassa sig till minnestryck. Ingen ändring i motorns standardläge.

### Rullande median i den adaptiva väljaren, 22 december

Lokal prototyp B ersatte de glesa kostnadsproven med medianen av upp till
nio senaste verifieringstider per fönster (1, 2 och 4 positioner). Varje
svar började med tre kopior av startkalibreringen. A använde ordinarie
kostnadsprov. Båda använde synlighetsvillkoret, historik 232 vid 16 GB och
LRU vid full budget. Utan profilering i två ordningar. 176/176 signaturer
och cachelängder matchade referensen, inklusive uppvärmning. 20 mätta
svar per arm och rad efter uppvärmning.

| Uppgift | Budget | Första text ms A → B | Token/s efter första text A → B | Totalt s A → B | Max MiB |
|---|---|---:|---:|---:|---:|
| Orderchatt | 16 GB | 1 133 → 1 150 | 126,54 → 123,81 | 51,043 → 52,015 | 14 764 |
| Orderchatt | Full | 675 → 683 | 243,89 → 239,51 | 28,218 → 28,660 | 29 643 |
| Prosa och Python | 16 GB | 3 580 → 3 603 | 114,28 → 109,83 | 87,830 → 88,948 | 14 799 |
| Prosa och Python | Full | 1 996 → 1 982 | 225,56 → 227,86 | 48,141 → 47,771 | 29 677 |

Orderchatt tog längre tid i båda körordningarna på båda budgetarna.
Fönster med fyra positioner ökade från 38 till 79 vid 16 GB och från
72 till 96 vid full budget. På prosa och Python vid 16 GB ökade antalet
rundor med pausad utkastare från 877 till 1 659. Summan av de absoluta
skillnaderna i antal rundor per uppgift mellan körordningarna steg där
från 61 till 144. På full budget sjönk samma mått från 75 till 59 men
tidsvinsten höll bara i en körordning. Försöket väljs bort. Separera
nästa gång valet mellan en och två positioner från kostnaderna som styr
pauser, kopiering och bredare fönster.

### Val efter ett enda beräknat utkast, 22 december

Lokal prototyp B ändrar bara beslutet att verifiera en eller två positioner
när ett utkast redan har beräknats i en vanlig adaptiv runda. Den jämför
förväntade token per ms utifrån hela rundans tid. Startvärdet är
kalibrerad verifieringstid plus ett utkast. Två separata glidande medelvärden
uppdateras med vikt 1/8, där en observation begränsas till ±25 % av
nuvarande medelvärde. Pauser, kopiering, tvingade prov och bredare fönster
bidrar inte till dessa värden. De ordinarie kostnaderna finns kvar för
övriga beslut. A använder ordinarie val. Samma inställningar som i
medianprovet ovan. Utan profilering, två ordningar, 176/176 signaturer
och cachelängder matchade. Uppvärmningen ingår inte i tiderna.

| Uppgift | Budget | Första text ms A → B | Token/s efter första text A → B | Totalt s A → B | Max MiB för serien |
|---|---|---:|---:|---:|---:|
| Orderchatt | 16 GB | 1 144 → 1 153 | 125,32 → 124,46 | 51,552 → 51,926 | 14 761 |
| Orderchatt | Full | 680 → 689 | 241,75 → 240,26 | 28,465 → 28,723 | 29 650 |
| Prosa | 16 GB | 4 645 → 4 589 | 110,76 → 122,03 | 57,795 → 56,178 | 14 869 |
| Python | 16 GB | 2 691 → 2 677 | 99,92 → 98,83 | 32,900 → 32,822 | 14 869 |
| Prosa | Full | 2 619 → 2 590 | 241,66 → 242,00 | 31,392 → 31,089 | 29 778 |
| Python | Full | 1 446 → 1 444 | 187,23 → 200,76 | 17,657 → 17,421 | 29 778 |

Tio svar per arm för prosa respektive Python, tjugo för orderchatt.
På 16 GB stod prosa för 1,62 av 1,69 s kortare totaltid i den kombinerade
serien och vann i båda ordningarna. Samtidigt ökade summan av absoluta
rundskillnader mellan ordningarna för prosa och Python från 109 till 185.
Orderchatt tog längre tid på båda budgetarna. Behåll försöket lokalt tills
en upprepning visar om vinsten på prosa är stabil. Ingen ändring av standard.

Omprov med omvänd serieordning och samma frågor, 88/88 signaturer och
cachelängder matchade. Prosa vid 16 GB gick nu från 113,38 till 112,29
token/s efter första text, med 56,372 → 56,409 s totalt. För prosa och
Python tillsammans var totaltiden 88,793 → 88,838 s vid 16 GB och
48,500 → 48,470 s vid full budget. Högsta minnesanvändning var 14 902
respektive 29 742 MiB. Python med full budget vann i alla fyra körningar
men en skillnad var bara 4 ms på nästan nio sekunder. Den stora vinsten
på prosa upprepades inte. Avstå från att integrera ändringen och gå
vidare till att fördela verifieringstiden på GPU-arbetet i varje runda.

### GPU-tid med aktiva CUDA-grafer, 22 december

Nsight Systems 2026.5.2 med CUDA-spårning per grafnod i en separat
lokal version. Två markörkärnor avgränsar step_batch i verify_pick,
runda 24 till 31 räknat från noll. Åtta rundor per fall, 1 000 körda
grafnoder per runda. Fast ett eller två MTP-utkast, ingen kopiering.
Samma 22 token långa prosaprompt via --ids och 96 genererade token.
Alla fyra körningar gav samma hash för initiala logits och genererade
token. Positionerna matchade mellan minnesbudgetarna för samma bredd.
Olika bredder tog olika steg genom texten. Ett första spår utan
serverlogg uteslöts och togs om med separat loggfil.

Medelvärden i ms per verifieringsfönster. För en namngiven kärna
räknas bara tiden då ingen annan CUDA-kärna kördes samtidigt.
Överlapp räknas en gång oavsett antal kärnor. Övriga kärnor och luckor
ingår i hela fönstret. Ensamtid är inte en garanterad tidsbesparing.

| Budget | Positioner | Hela fönstret | Överlapp | k_fetchl | k_linsbt | k_exp1 + k_exp2 | k_rms | Max MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 2 | 7,380 | 3,230 | 0,121 | 1,855 | 0,979 | 0,487 | 29 758 |
| Full | 3 | 9,288 | 3,813 | 0,397 | 2,121 | 1,635 | 0,487 | 29 740 |
| 16 GB | 2 | 12,995 | 5,396 | 3,477 | 1,532 | 1,458 | 0,472 | 14 857 |
| 16 GB | 3 | 19,628 | 7,049 | 7,387 | 1,809 | 2,176 | 0,469 | 14 852 |

Med full budget står matrisprodukterna i k_linsbt för mest ensamtid.
Grid X 2 316 står för 0,749 respektive 0,898 ms av denna tid. Vid
16 GB står experthämtningen ensam för 27 respektive 38 procent av
fönstret. Det är en annan prioritering än på full budget. Båda har
cirka 0,48 ms ensamtid i RMS-normalisering med två eller tre block.
Profilen avser kort kontext och saknar utkast, slutligt tokenval och
HTTP. Använd separata försök utan spårning för beslut om skrivhastighet.

### Lokal jämförelse med Basalt, 22 december 2026

Första mätningen på samma RTX 5090 med 600 W effektgräns. En körning
per konfiguration, en förfrågan i taget, ordning conv, struct, prose.
Samma ursprungliga Mistral 5 Nano-vikter med respektive motors packning,
32 768 positioner och matchande prompt-ID:n (39, 97, 22). Temperatur
0,6 för conv och prose, 0 för struct. Seed 1, top-k 20 och top-p 0,95
vid sampling. Basalt 99e5a4d20 kördes med basalt-bench, int8 KV, 3 456 MiB
reserverade och --spec 0 respektive 4. Slipstream adab8fd byggdes med
M5_REUSE_EXPERIMENT och kördes via HTTP med 21,60 GB expertcache,
--soft-bits och --mix-group, utan respektive med --spec. Inga extra
väljarregler. Samtliga siffror avser rapporterad genereringshastighet,
inte tid till första text eller total svarstid.

| Uppgift | Slipstream utan / med | Basalt utan / med | Ökning som krävs från Slipstream med utkast |
|---|---:|---:|---:|
| Konversation | 149,2 / 159,4 | 192,6 / 223,3 | 40,1 % |
| Struktur | 136,4 / 240,6 | 209,2 / 463,9 | 92,8 % |
| Prosa | 158,9 / 171,5 | 197,2 / 217,7 | 26,9 % |

Toppminne inklusive skrivbord för Slipstream 29 442 / 29 838 MiB och för
Basalt 29 530 / 29 502 MiB. Basalt varnade om att expertcachen inte fick
tillbaka allt utlånat minne. Reservationen var högre än standard för att
hålla totalen under 31 300 MiB. Ingen separat mätning på ett 16 GB-kort.

Slipstream gav byte-identiska svar med och utan utkast. Struktur gav
6 640 token, inklusive text före JSON-listan. Listans 200 objekt klarade
fältkontrollen, hela svaret var inte ren JSON. Basalt gav 7 447 respektive
7 450 token på struktur. Övriga svar var 1 200 token. Det finns ingen
kontroll av identisk uttext mellan motorerna. Körverktyg, KV-format,
expertutrymme och samplingsimplementation skiljer sig. Det här är en
första mätpunkt för prioritering, inte en rangordning vid lika kvalitet.

För att kontrollera en serie används python bench/m5_decode_compare.py
med --basalt och --slipstream följt av vardera två loggfiler (utan, med),
--texts följt av två kataloger med Slipstreams svar (utan, med), och
--prompts följt av båda katalogerna med .ids-filer. Verktyget läser
enbart lokala filer. Testas med python -I bench/test_m5_decode_compare.py.

### Från matrisprodukter till återkommande rader, 22 december

Första försöket var en specialisering av de sex samtidiga INT8-produkterna
i GDP med samma indata, 3 072 kolumner och fyra delsteg per slinga.
Alla 32 block matchade bit för bit vid bredd 2, 3 och 4. Enbart bredd fyra
vann isolerat, 1 600 → 1 462 µs. I servern A/B/B/A med specialisering
enbart vid bredd fyra gav struktur 253,0 / 252,9 / 251,1 / 253,4 token/s.
Ingen påvisad vinst. Koden stannade lokalt.

### Periodiska utkast i Mistrals server

M5_PERIODIC_DRAFT=1 aktiverar ett frivilligt tillval för adaptiv
spekulation med ett enda tokenval, aktiverad kopiering och textindata.
Standard är av. Perioden söks i redan kända token. Tre rader på 8–128
positioner ska överensstämma på minst tre fjärdedelar av positionerna.
Konstanta fält kopieras. Heltal med samma differens i de två föregående
stegen kan räknas fram om resultatet är en enskild token för 0–999.
För varierande fält kan en cykel på 2–8 rader upprepas när två tidigare
cykler stämmer överens. Huvudmodellen verifierar upp till tre förslag i
samma fönster som för befintlig kopiering. Periodiska förslag räknas
inte in i skattningen av träffar per suffixlängd.

Bygg bench/m5_periodic_test.cpp och bench/m5_periodic_replay.cpp separat
med C++17 och aktiverade assert-kontroller. Replay tar tok.bin, en
kommaseparerad fil med prompt och svar samt antalet prompttoken.
På det sparade struktursvaret med samma ID-hash som serverns gick
simulerad återspelning vid bredd fyra från 3 668 till 1 890 rundor.
Denna CPU-kontroll jämför mot suffixkopiering utan MTP. Bredd 8, 16
och 32 är enbart simulering. De körs inte i servern.

#### Serverprov med och utan tillvalet

Samma serverbinär i ordningen A/B/B/A, omstart mellan varje körning.
Samma tre prompt-ID-serier som i den lokala jämförelsen. Slipstream
med --spec i båda fallen, endast B sätter M5_PERIODIC_DRAFT=1.
Full budget med 21,60 GB expertcache. Begränsad profil på samma 5090
med 6,00 GB expertcache och M5_DECODE_BONUS=232 i experimentbygget.
24/24 svar matchade uttext, initial logithash och utdata-ID-hash.
Struktur gav samma 6 640 token inklusive texten före JSON i alla fall.
Hastigheterna är totalt antal token delat med sammanlagd genereringstid
beräknad från serverns avrundade värden. Första textstycke mäts av
HTTP-klienten och kan omfatta resonemang.

| Budget | Struktur A → B, token/s | Förändring | Första stycke A → B, ms | Rundor totalt A → B | Max MiB |
|---|---:|---:|---:|---:|---:|
| Full | 247,95 → 315,13 | +27,1 % | 429 → 440 | 4 563 → 3 583 | 29 866 |
| 16 GB | 115,01 → 123,28 | +7,2 % | 766,5 → 761 | 5 790 → 3 707 | 15 181 |

Full budget gav 244,4 / 312,7 / 317,6 / 251,6 token/s på struktur,
16 GB gav 117,2 / 121,9 / 124,7 / 112,9. Vid 16 GB blev varje
runda dyrare. I första paret steg den från 18,96 till 28,82 ms.
Samplad konversation och prosa gick utanför den nya vägen. Som kontroll
gav de 169,30 → 165,38 och 177,58 → 179,83 med full budget, respektive
91,00 → 89,70 och 101,93 → 101,47 med 16 GB.

Begränsning: en enda repetitiv strukturuppgift, två körningar per arm
och budget. En start avbröts av minneskontrollen innan modellstart och
kördes om. Tillvalet förblir avstängt som standard. Kontrollera andra
radformat, avbrutna mönster och varierande kontext innan bredare bruk.

### Oberoende kontroll av periodiska utkast i chatt, 22 december

Fyra nya frågor med temperatur noll, låg resonemangsnivå, en ström och
ordningen A/B/B/A för varje minnesbudget. Samma inställningar som i
föregående serverprov. 40/40 anrop inklusive uppvärmning matchade på
indata, cachad längd, hash för initiala logits och utdata-ID samt alla
svarskanaler. CSV-rader och JSON-värden jämfördes även mot facit.
Ingen bedömning av sakinnehållet i fritext. Total topp 30 163 respektive
15 131 MiB. Kolumnen token/s omfattar även resonemang. Synliga tecken/s
inkluderar väntetiden. Millisekunderna är medelvärden för två svar per arm.

| Fråga | Budget | Token/s A → B | Synliga tecken/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---|---:|---:|---:|---:|
| CSV | Full | 202,0 → 201,4 | 177,3 → 177,6 | 2 869 → 2 863 | 4 597 → 4 589 |
| JSON med undantag | Full | 235,8 → 277,0 | 402,4 → 467,0 | 2 897 → 2 888 | 7 104 → 6 121 |
| Oregelbunden tabell | Full | 177,4 → 182,3 | 183,2 → 188,0 | 3 483 → 3 352 | 6 072 → 5 916 |
| Prosa | Full | 175,8 → 186,4 | 151,4 → 160,2 | 4 257 → 4 084 | 5 046 → 4 770 |
| CSV | 16 GB | 132,4 → 128,3 | 114,8 → 111,3 | 4 238 → 4 404 | 7 102 → 7 322 |
| JSON med undantag | 16 GB | 124,8 → 123,8 | 212,7 → 210,8 | 4 933 → 5 069 | 13 443 → 13 560 |
| Oregelbunden tabell | 16 GB | 107,4 → 107,5 | 111,7 → 111,8 | 5 773 → 5 786 | 9 957 → 9 948 |
| Prosa | 16 GB | 96,9 → 96,7 | 83,5 → 83,3 | 7 599 → 7 569 | 9 145 → 9 177 |

Med full budget vann JSON i båda ordningarna, cirka 0,98 s per svar.
Vid 16 GB minskade antalet rundor från 1 626 till 1 188 för JSON men
totaltiden ökade. CSV tog längre tid i båda ordningarna vid 16 GB.
Enbart två svar per arm och en fråga per typ ger begränsad säkerhet.
Behåll tillvalet avstängt som standard. Undersök bredare verifiering
med full budget först och profilera experttrafiken separat vid 16 GB.

Frågorna och kontrollen finns i bench/m5_periodic_holdout.py. Kör collect
från en bevakad lokal serverkörning med M5_LOGIT_CHECK=1. Jämför fyra
kataloger med python -I bench/m5_periodic_holdout.py A1 B1 B2 A2.
Varje katalog innehåller engine.log och rows.jsonl. Inga svarstexter behövs.

### Åtta positioner vid repetition, full budget 2026-12-22

Samma serverbinär med M5_PERIODIC_DRAFT=1 i båda armar. A verifierar
fyra positioner. B har även M5_PERIODIC_EIGHT=1 och kan verifiera sju
förslag efter ankaret vid greedy adaptiv avkodning. Modellen kontrollerar
varje förslag. Nära kontextgränsen används det mindre fönstret. Förstorade
GPU-buffertar kräver tillvalet. Vanlig MTP och suffixkopiering är oförändrade.

B/A/A/B på samma tre ID-serier som ovan, två svar per arm. Alla 12 texter
och 24 signaturer matchade referensen. Total topp 29 723 MiB. Serverns
token/s väger samman båda körningarnas avkodningstid. Första delen kan
innehålla resonemang.

| Serie | Token/s A → B | Första delen ms A → B |
|---|---:|---:|
| Chatt | 164,85 → 164,74 | 219,5 → 219,5 |
| Struktur | 310,50 → 392,55 | 442,5 → 441,5 |
| Prosa | 175,99 → 175,55 | 156 → 156,5 |

Struktur gav +26,4 % vid 6 640 token. Antalet rundor gick från 1 803 i
båda A till 1 031 och 1 036 i B. I 1 527 av 1 623 breda rundor accepterades
alla sju förslag. Övriga behöll mellan en och sju positioner inklusive
ankaret. Chatt och prosa hade noll breda rundor. Den tidigare lokala
Basalt-mätningen gav 463,9 token/s med ett annat svar på 7 450 token.
Det observerade gapet på 15,4 % gäller därför olika utdata.

Oberoende kontroll med python -I bench/m5_periodic_holdout.py --eight A1 B1 B2 A2.
20/20 anrop inklusive uppvärmning matchade. CSV och JSON klarade facit.

| Fråga | Token/s A → B | Synliga tecken/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---:|---:|---:|---:|
| CSV | 208,23 → 205,17 | 182,86 → 180,91 | 2 753 → 2 780 | 4 457 → 4 505 |
| JSON med undantag | 276,47 → 308,75 | 466,95 → 517,48 | 2 888 → 2 883 | 6 123 → 5 525 |
| Oregelbunden tabell | 180,70 → 182,81 | 186,42 → 188,81 | 3 403 → 3 343 | 5 965 → 5 889 |
| Prosa | 179,88 → 178,36 | 154,69 → 153,36 | 4 140 → 4 225 | 4 939 → 4 982 |

JSON sparade 598 ms i snitt. CSV och prosa tog något längre tid utan
breda rundor. Två svar per arm räcker inte för slutsatser om små skillnader.
Behåll tillvalet avstängt som standard.

### Åtta positioner med 16 GB och separata profiler, 2026-12-22

RTX 5090 med totalgräns 16 384 MiB inklusive skrivbordet, expertcache
6,00 GB och M5_DECODE_BONUS=232. Samma B/A/A/B som ovan. Alla 12 texter
och 24 signaturer matchade. Toppen var 15 344 MiB i sista B.

| Serie | Token/s A → B | Första delen ms A → B |
|---|---:|---:|
| Chatt | 90,40 → 90,49 | 404,5 → 409,5 |
| Struktur | 124,65 → 123,10 | 757 → 751,5 |
| Prosa | 102,44 → 102,30 | 242 → 241 |

Struktur blev 1,24 % långsammare trots att alla sju förslag gick igenom
i 1 507 av 1 587 breda rundor. Fyra positioner var snabbare i båda paren.

Separat A/B med --fetch-stats och M5_TIME_FORKS=1 per budget, samma
texter och signaturer. Topp 30 265 respektive 14 957 MiB. Tabellen
gäller enbart struktur. Trafik räknas som hämtningar i verifierarens
28 expertlager gånger 3 342 336 byte. Väntan är ett övre estimat
för exponerad hämtning och ingår redan i tiden per runda.

| Budget | Positioner | Rundor | Hämtningar | GB | Väntan s | Summa rundtid s, cirka |
|---|---:|---:|---:|---:|---:|---:|
| Full | 4 | 1 803 | 28 749 | 96,09 | 0,280 | 21,67 |
| Full | 8 | 1 031 | 28 869 | 96,49 | 0,256 | 17,14 |
| 16 GB | 4 | 1 886 | 557 460 | 1 863,22 | 25,729 | 52,90 |
| 16 GB | 8 | 1 079 | 629 502 | 2 104,01 | 32,395 | 53,65 |

Med 16 GB krävdes cirka 241 GB mer experttrafik för samma svar.
Väntan ökade med 6,67 s, tillräckligt för att förklara varför färre
rundor inte gav kortare svarstid. Profilen är ett enskilt par.
Prioritera färre hämtningar vid begränsad budget. Behåll bredd åtta
som separat tillval.

Bredd åtta har nu en egen räknare i fork-width. m5_fork_width.py
kontrollerar histogrammet, antal kopieringar och lagersummorna.
Fyra tidigare matchedForkHistory-körningar med totalt 27 268 rundor
klarade kontrollen. Den gamla okända bredden noll avvisas vid analys.

### Oberoende kontroll av åtta positioner vid 16 GB, 2026-12-22

A/B/B/A med samma fyra frågor och inställningar som vid full budget,
men 6,00 GB expertcache och historik 232. 20/20 anrop inklusive
uppvärmning matchade med --eight. CSV och JSON klarade facit.
Total topp 16 211 MiB på en RTX 5090 med gränsen 16 384 MiB.

| Fråga | Token/s A → B | Synliga tecken/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---:|---:|---:|---:|
| CSV | 132,52 → 132,52 | 114,90 → 114,67 | 4 246 → 4 293 | 7 093 → 7 107 |
| JSON med undantag | 128,51 → 125,19 | 218,73 → 213,11 | 4 905 → 5 004 | 13 071 → 13 416 |
| Oregelbunden tabell | 110,68 → 109,13 | 115,02 → 113,52 | 5 591 → 5 735 | 9 668 → 9 795 |
| Prosa | 97,84 → 96,43 | 84,33 → 83,13 | 7 410 → 7 535 | 9 060 → 9 190 |

JSON tog omkring 345 ms längre tid med åtta positioner. Även prosa
utan breda rundor tog längre tid. Denna lilla serie ger inget stöd
för att öka bredden vid 16 GB. Nästa jämförelse behåller fyra.

### Logaritmisk experthistorik, begränsad budget 2026-12-22

Tillval i bygge med -DM5_REUSE_EXPERIMENT. M5_DECODE_BONUS=512
lagrar en logaritmisk besöksräknare per expert. Ett besök per distinkt
expert och placering, även när flera rader väljer samma expert.
Halveringstiden är 512 placeringar. Tiden avrundas till 16 steg och
en tabell summerar tidigare värde och nytt besök. Varje enhet över
grundvärdet ger åtta stegs förtur när en plats ska ersättas.
Aktiva platser skyddas som tidigare. Valet är manuellt.

Urval på sex lokala spår från chatt, struktur och prosa vid bredd
fyra och åtta. 15 kombinationer av halveringstid och prioritet prövades
i simulering. Valet 512 med halv prioritet höll antalet hämtningar i
chatt nära referensen och sänkte det på struktur. Dessa data ingår i
urvalet och utgör därför ingen oberoende kontroll.

Separat GPU-spår med den nya policyn, bredd åtta, 1 769 platser.
m5_decode_replay.simulate med policy och gpu_policy satta till
history512 reproducerade ägare, tidsstämplar, klocka och hämtningar
per lager i alla tre fallen. Historik 232 simulerades på samma expertval.
På struktur blev det 432 309 hämtningar mot simulerade 630 910
(−31,5 %). På chatt 117 624 mot 118 055, på prosa 88 198 mot 89 187.

Oprofilerad B/A/A/B på samma tre ID-serier, med båda periodiska
tillvalen aktiva och 6,00 GB expertcache. A använder historik 232,
B använder 512. Alla 12 texter och 24 signaturer matchade. Total
topp 15 220 MiB på en RTX 5090 med gränsen 16 384 MiB.

| Serie | Token/s A → B | Första delen ms A → B |
|---|---:|---:|
| Chatt | 92,05 → 91,44 | 398,5 → 398,5 |
| Struktur | 124,15 → 162,55 | 744,5 → 759,5 |
| Prosa | 105,25 → 103,90 | 237 → 237,5 |

På struktur vann 512 i båda ordningarna, +30,9 % sammanlagt och cirka
12,6 s kortare avkodning för 6 640 token. Första delen kom i snitt
15 ms senare. Chatt och prosa tappade 0,7 respektive 1,3 % i denna
lilla serie. Ingen ändring av standardvalet.

### Synlig text med olika cachepolicyer, 2026-12-22

Oberoende av de tre ID-serier som användes för att välja cacheparametrar.
Samma RTX 5090 med budget 16 384 MiB, 6,00 GB expertcache. A/B/B/A
med 232 i A och 512 i B, först åtta positioner och sedan fyra. Topp
14 948 respektive 14 830 MiB. Alla 40 anrop inklusive uppvärmning
matchade inom respektive serie på signaturer, kanaler och cachelängd.
CSV och JSON klarade facit. Inga profileringsräknare för experttrafik.

Synliga token/s räknas genom att koda om den färdiga svarstexten med
modellens tok.bin utan specialtoken och dividera med klientens hela
väntetid. Resonemang räknas bara i kolumnen för avkodning. Räknaren
kontrollerar att avkodning till UTF-8 återger exakt samma text. Antal
token i den omkodade texten kan skilja sig från antalet genererade ID.
Alla fyra körningar vid bredd fyra gav samma kontrollsummor för text
och samma antal. Bredd åtta och tidigare serier använder dessa antal
enbart när textens SHA-256 matchar.

| Fall | Bredd | Avkodning tok/s A → B | Synliga tok/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---:|---:|---:|---:|---:|
| CSV | 4 | 132,89 → 128,00 | 54,98 → 53,15 | 4 232 → 4 317 | 7 075 → 7 319 |
| JSON | 4 | 128,92 → 141,17 | 84,86 → 92,43 | 4 891 → 4 818 | 13 033 → 11 966 |
| Tabell | 4 | 108,84 → 107,86 | 48,92 → 48,54 | 5 544 → 5 570 | 9 832 → 9 909 |
| Prosa | 4 | 98,02 → 97,54 | 18,45 → 18,37 | 7 451 → 7 449 | 9 051 → 9 093 |
| CSV | 8 | 135,86 → 132,49 | 56,15 → 54,83 | 4 244 → 4 258 | 6 928 → 7 095 |
| JSON | 8 | 128,05 → 152,99 | 84,40 → 99,62 | 4 849 → 4 838 | 13 104 → 11 102 |
| Tabell | 8 | 110,16 → 108,19 | 49,54 → 48,64 | 5 603 → 5 763 | 9 710 → 9 889 |
| Prosa | 8 | 97,29 → 98,42 | 18,31 → 18,53 | 7 496 → 7 380 | 9 121 → 9 012 |

JSON med 1 106 synliga token sparade 2,00 s vid bredd åtta och 1,07 s
vid fyra. Vid åtta var tiden till första synliga text nästan oförändrad.
CSV och tabell tog längre tid med 512 i båda serierna. Två svar per arm
och en fråga per typ. Behåll 512 som tillval för repetitiva svar.

Tidigare körning med full budget, fyra → åtta positioner med LRU,
gav 87,28 → 86,35 synliga tok/s på CSV (389 token), 180,64 → 200,19
på JSON, 80,64 → 81,67 på tabell (481) och 33,81 → 33,52 på prosa (167).
Detta är en ny beräkning på tidigare tider.

Bygg bench/m5_visible_count.cpp med C++17. Ange counter=(program, tok_bin)
i m5_periodic_holdout.collect för lokal räkning efter sista svaret.
Kör python -I bench/m5_periodic_holdout.py --history512 --eight
--counts-from visible_counts.json A1 B1 B2 A2 på en rad. Utelämna --eight
för bredd fyra. Använd enbart räknarfiler från samma tokenizer.

### Fyra positioner med logaritmisk historik, 2026-12-22

Kompletterande B/A/A/B på de tre ID-serierna vid 16 GB. Samma
inställningar som vid åtta positioner, men M5_PERIODIC_EIGHT=0 i båda
armarna. A använder historik 232 och B använder 512. Alla 12 texter och
24 signaturer matchade. Total topp 14 793 MiB.

| Serie | Token/s A → B | Första delen ms A → B |
|---|---:|---:|
| Chatt | 92,05 → 92,00 | 398 → 397 |
| Struktur | 126,70 → 144,80 | 744,5 → 742 |
| Prosa | 104,95 → 104,64 | 236 → 236 |

Fyra positioner gav +14,3 % på struktur med 512 i denna serie.
Åtta positioner gav +30,9 % i den separata jämförelsen ovan.
På chatt och prosa var skillnaderna vid fyra positioner under 0,3 %.

### Selektivt byte av experthistorik, 2026-12-22

I ett bygge med -DM5_REUSE_EXPERIMENT kan M5_PERIODIC_CACHE=1 väljas
tillsammans med M5_PERIODIC_DRAFT=1, M5_PERIODIC_EIGHT=1 och
M5_DECODE_BONUS=232. Avstängt som standard. Vid greedy avkodning
byter B en gång per svar till 512 om minst sex av de senaste åtta
rundorna accepterade samtliga sju periodiska förslag. Historiken
startas om från de experter som redan finns på kortet. A använder 232
hela tiden. Båda använder bredd åtta när mönstret medger det.
Tröskeln valdes efter att ha sett tidigare resultat på de här frågorna.

16 GB på RTX 5090 med 6,00 GB expertcache. A/B/B/A i HTTP-chatten,
topp 14 910 MiB. Alla 20 anrop matchade inklusive uppvärmning. CSV och
JSON klarade facit. Byte endast på JSON, vid runda 334 i båda svaren.
Kontroll med m5_periodic_holdout.py --periodic-cache och --counts-from
enligt ovan. Väntan ingår i synliga token/s.

| Fall | Avkodning tok/s A → B | Synliga tok/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---:|---:|---:|---:|
| CSV | 132,58 → 133,32 | 54,88 → 55,12 | 4 238 → 4 221 | 7 088 → 7 058 |
| JSON | 128,21 → 151,68 | 84,53 → 98,90 | 4 828 → 4 853 | 13 083 → 11 183 |
| Tabell | 110,19 → 110,08 | 49,54 → 49,43 | 5 595 → 5 618 | 9 710 → 9 730 |
| Prosa | 98,26 → 98,50 | 18,49 → 18,54 | 7 438 → 7 434 | 9 033 → 9 008 |

På de tre tidigare ID-serierna i B/A/A/B matchade 12/12 texter
och 24/24 signaturer. Topp 14 915 MiB. Chatt 91,70 → 91,60 tok/s,
struktur 124,50 → 163,20 (+31,1 %), prosa 104,95 → 105,05.
Första delen efter 396,5 → 398 ms, 743,5 → 743 ms respektive
235 → 236 ms. Endast struktur bytte, vid runda 168 respektive 232.
Två mätningar per arm räcker inte för att utesluta små regressioner.

### Nya frågor efter cachevalet, 2026-12-22

Test på f8862b1 med tre nya frågor som inte användes för att välja
tröskeln. Svensk kundservice, 60 JSON-objekt med två undantag och
engelsk prosa om busshållplatser. A är adaptiv spekulation utan
periodiska förslag. B aktiverar M5_PERIODIC_DRAFT och M5_PERIODIC_EIGHT.
Full budget använder LRU med 21,60 GB expertcache. Vid 16 GB används
6,00 GB expertcache med historik 232 i båda armarna och selektivt byte
till 512 i B. Samma binär och RTX 5090. A/B/B/A per budget, två svar
per arm. Total topp 29 780 respektive 14 903 MiB.

32/32 anrop inklusive uppvärmning matchade på signaturer, innehåll och
cachelängd även mellan budgetarna. JSON klarade facit i alla åtta svar.
Fritexten kontrollerades för likhet, inte sakriktighet. De synliga
svaren innehöll 48, 1 022 och 148 omkodade token. Tiden för synlig
hastighet börjar när anropet startar och omfattar hela väntan.

| Fall | Budget | Avkodning tok/s A → B | Synliga tok/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---|---:|---:|---:|---:|
| Chatt | Full | 198,14 → 196,14 | 32,56 → 32,44 | 1 290 → 1 295 | 1 474 → 1 480 |
| JSON | Full | 259,91 → 332,19 | 182,82 → 228,06 | 2 073 → 2 091 | 5 590 → 4 481 |
| Prosa | Full | 194,90 → 194,39 | 59,32 → 59,02 | 1 975 → 1 995 | 2 495 → 2 508 |
| Chatt | 16 GB | 100,60 → 102,31 | 16,02 → 16,34 | 2 597 → 2 537 | 2 997 → 2 938 |
| JSON | 16 GB | 126,68 → 161,05 | 90,11 → 112,45 | 3 454 → 3 456 | 11 342 → 9 089 |
| Prosa | 16 GB | 97,50 → 97,80 | 30,41 → 30,45 | 3 604 → 3 595 | 4 867 → 4 861 |

På JSON minskade svarstiden med omkring 20 % vid båda budgetarna.
Endast JSON bytte cache vid 16 GB, i runda 248 respektive 247.
Chatt och prosa visar ingen säker vinst. Första synliga texten kom
fortfarande sent i förhållande till hela svaret.

Använd m5_periodic_holdout.collect med combined=True och counter enligt
ovan. Kör kontrollen med --combined full eller --combined 16 tillsammans
med --counts-from och fyra kataloger i A/B/B/A-ordning.

Separata profiler av B med M5_TIME_FORKS, M5_PROFILE_VISIBLE,
M5_PROFILE_WINDOWS och --fetch-stats. Alla åtta svar matchade den
oprofilerade referensen inklusive uppvärmning. Tabellen gäller hela
rundor fram till första synliga text. Expertväntan är ett övre estimat
inom verifieringen. MTP-kolumnen räknar accepterade förslag av prövade
vid bredd två utanför kopiering och provrundor. Urvalet är adaptivt.

| Fall | Budget | Första synliga position | Verifiering ms | Varav expertväntan ms | MTP |
|---|---|---:|---:|---:|---:|
| Chatt | Full | 198 | 861 | 39 | 62/78 |
| JSON | Full | 320 | 1 330 | 67 | 126/152 |
| Prosa | Full | 279 | 1 354 | 58 | 81/119 |
| Chatt | 16 GB | 198 | 1 747 | 709 | 65/82 |
| JSON | 16 GB | 320 | 2 744 | 614 | 6/7 |
| Prosa | 16 GB | 279 | 2 728 | 866 | 30/32 |

De första synliga positionerna är lika mellan budgetarna. På full
budget motsvarar expertväntan högst cirka 5 % av verifieringen i dessa
tre anrop. Vid 16 GB motsvarar den 22–41 %. Nästa förbättring av
svarstarten behöver därför mätas separat per budget.

### Gemensam CPU-kontroll av periodiska förslag, 2026-12-22

Bygg m5_periodic_replay.cpp med C++17. Alternativet --text efter tok.bin
kodar om en lokal svarsfil utan specialtoken och använder tre token
för suffixindex. --text8 använder åtta som i Qwen4. Båda kräver exakt
återställning av texten. Den gamla ID-baserade körningen är kvar.

Samma tre sparade svar från Mistral kodades om med båda modellernas
tokenizer utan prompt. Vid bredd åtta minskade antalet simulerade rundor
för struktursvaret med periodiska förslag från 3 224 till 1 150 med
Mistrals tokenizer (7 043 token) och från 5 544 till 1 725 med Qwen4:s
(7 821 token). Förslagen aktiverades aldrig på chatt eller prosa med
någon av de två modellerna.

Detta jämför bara suffixkopiering med och utan periodiska förslag på
fast text. MTP, DFlash, valet mellan dem, cache och GPU-kostnad ingår
inte. Inga slutsatser om Qwen4:s verkliga hastighet eller genererade
svar kan dras från dessa antal. Qwen4-servern är oförändrad.

### Kostnad före första synliga text, lokal prototyp 2026-12-22

A använder den kombinerade optimeringen i föregående prov. B räknar
även kostnaden för det första utkastet vid slutval mellan ett, två och
fyra verifierade steg före synlig text. Den första kostnaden har redan
betalats när valet görs, men återkommer vid nästa runda. Hypotesen var
att fler godkända förslag per runda skulle minska antalet sådana utkast.
A/B/B/A med samma tre frågor per budget, 32/32 anrop matchade referensen.
Total topp 14 808 respektive 29 697 MiB.

| Fall | Budget | Första text ms A → B | Hela svaret ms A → B |
|---|---|---:|---:|
| Chatt | 16 GB | 2 498 → 2 561 | 2 893 → 2 969 |
| JSON | 16 GB | 3 391 → 3 411 | 8 914 → 8 897 |
| Prosa | 16 GB | 3 550 → 3 484 | 4 888 → 4 749 |
| Chatt | Full | 1 283 → 1 258 | 1 467 → 1 441 |
| JSON | Full | 2 062 → 2 059 | 4 431 → 4 411 |
| Prosa | Full | 1 961 → 1 934 | 2 472 → 2 527 |

Vid 16 GB fick chatt längre väntan i båda ordningarna och prosa kortare
väntan. Med full budget var skillnaderna små och varierade med ordningen.
Ingen generell förbättring. Prototypen lämnas utanför motorn.

### Avkodning av FP4- och FP8-vikter, lokal prototyp 2026-12-22

B placerar tecken, exponent och mantissa i ett float32-ord och justerar
exponenten med en exakt multiplikation med en tvåpotens. Den explicita
PTX-instruktionen mul.rn.f32 bevarar subnormala indata. Ingen ändring
av viktfiler, skalor eller ackumuleringsordning. B kontrollerade alla
256 bytevärden för E4M3 och alla 16 koder för E2M1 mot motorns tidigare
bitmönster vid start. Ingen annan ändring av algoritmen i denna jämförelse.

B/A/A/B på de nya frågorna med periodiska förslag, samma inställningar
som för den kombinerade optimeringen. 32/32 anrop matchade tidigare
referens, inklusive uppvärmning. Total topp 29 698 och 14 839 MiB.

| Fall | Budget | Avkodning tok/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---|---:|---:|---:|
| Chatt | Full | 197,34 → 203,32 | 1 294 → 1 258 | 1 471 → 1 436 |
| JSON | Full | 333,21 → 343,70 | 2 071 → 2 027 | 4 462 → 4 329 |
| Prosa | Full | 194,95 → 211,20 | 1 962 → 1 914 | 2 482 → 2 328 |
| Chatt | 16 GB | 102,86 → 104,23 | 2 531 → 2 511 | 2 929 → 2 890 |
| JSON | 16 GB | 162,97 → 161,96 | 3 421 → 3 543 | 8 984 → 9 023 |
| Prosa | 16 GB | 96,29 → 97,65 | 3 582 → 3 507 | 4 931 → 4 868 |

Med full budget vann B i båda ordningarna i alla tre fallen. Vid 16 GB
var JSON långsammare i första jämförelsen och snabbare i andra. Även
adaptiv spekulation påverkas av uppmätta körningstider. Dessa skillnader
kan inte tolkas som isolerad acceleration av en enskild kärna.

### Integrerad konvertering, full budget 2026-12-22

Tillvalet -DM5_LIFT_WEIGHTS styr konverteringen i engine/m5.cu.
Standardbygget behåller den tidigare vägen. Om M5_E4TAB anges samtidigt
har tabellen företräde för E4M3. Vid start jämför B alla kodvärden
bitvis med referensen på GPU:n och stoppar vid avvikelse.

Två ombyggda serverbinärer utan respektive med flaggan. A/B/B/A på
samma tre ID-serier, full budget och 21,60 GB expertcache med LRU.
Periodiska förslag och åtta positioner i båda. Inga profileringsräknare.
Topp 29 722 MiB. Alla 12 texter och 24 signaturer matchade referensen.

| Serie | Token/s A → B | Förändring | Första delen ms A → B |
|---|---:|---:|---:|
| Chatt | 169,70 → 175,40 | +3,36 % | 210,5 → 209 |
| Struktur | 403,15 → 419,25 | +3,99 % | 429 → 417 |
| Prosa | 179,90 → 185,80 | +3,28 % | 150,5 → 149 |

B var snabbare i båda ordningarna i samtliga tre fall. På struktur
hade andra paret samma antal rundor och samma fördelning av bredder.
Båda B-körningarna översteg 419 token/s på detta svar med 6 640 token.
Jämfört med den tidigare Basalt-körningen på 463,9 token/s återstår
9,6 % av dess uppmätta hastighet. Svarens olika längd och innehåll
begränsar jämförelsen. Det är ingen mätning av synlig chatthastighet.

### Integrerad konvertering med 16 GB, 2026-12-22

Samma A/B/B/A med och utan -DM5_LIFT_WEIGHTS som ovan. RTX 5090
med totalgräns 16 384 MiB, 6,00 GB expertcache och 232 med selektivt
byte till 512. Total topp 14 850 MiB. Alla 12 texter och 24 signaturer
matchade referensen.

| Serie | Token/s A → B | Förändring | Första delen ms A → B |
|---|---:|---:|---:|
| Chatt | 93,25 → 94,20 | +1,02 % | 391,5 → 392,5 |
| Struktur | 165,10 → 166,30 | +0,73 % | 734,5 → 722,5 |
| Prosa | 104,75 → 108,00 | +3,11 % | 235,5 → 232 |

B vann i båda ordningarna i samtliga tre fall. Skillnaderna är små
på chatt och struktur. Detta är ett minnestak på en 5090 och ger
ingen direkt mätning av en RTX 5080.

### Byteomordning av INT8, lokal prototyp 2026-12-22

En lokal variant prövade samma byteomordningsinstruktion som Qwen4
använder i andra produkter. B vänder teckenbiten, placerar varje byte
i mantissan för 2²³ och drar av 2²³ + 128. En GPU-kontroll verifierade
alla 256 värden på var och en av fyra bytepositioner. Både A och B
använde den nya FP4/FP8-konverteringen.

Full budget, B/A/A/B på ID-serierna, 12/12 texter och 24/24 signaturer
matchade. Topp 29 713 MiB. Chatt 173,60 → 175,45 tok/s (+1,07 %),
struktur 418,25 → 411,65 (−1,58 %) och prosa 185,45 → 187,20 (+0,94 %).
Struktur förlorade i båda ordningarna. Ingen integrering.

### Sexton positioner med full budget, 2026-12-22

Lokal prototyp med 16 positioner i stället för åtta gav 418,50 →
455,87 tok/s på struktur. Den nya JSON-frågan tog 4 283 → 4 068 ms.
Följande separata mätningar gäller den integrerade versionen med
återgång till åtta när perioden är kort.

M5_PERIODIC_SIXTEEN=1 kräver M5_PERIODIC_DRAFT=1 och M5_PERIODIC_EIGHT=1
samt plats för minst 16 rader per batch. Avstängt som standard.
Verifieraren behåller ankaret och godkänd del av högst 15 förslag.
Produkten delas i två grupper om åtta. När perioden bara ger 7–14
förslag verifieras sju. Nära kontextgränsen väljs ett kortare fönster.
Separata histogram redovisar åtta och sexton positioner.
M5_PERIODIC_CACHE räknar endast helt accepterade breda fönster vid
val av cache. I fullbudgetproven nedan användes LRU.

Samma serverbinär med -DM5_LIFT_WEIGHTS och 21,60 GB expertcache.
A har åtta positioner, B får använda sexton. Tre ID-serier, A/B/B/A,
12/12 texter och 24/24 signaturer matchade referensen. Topp 30 001 MiB.

| Serie | Token/s A → B | Förändring | Första delen ms A → B |
|---|---:|---:|---:|
| Chatt | 175,55 → 174,90 | −0,37 % | 209,5 → 211,5 |
| Struktur | 418,05 → 458,20 | +9,60 % | 418 → 417,5 |
| Prosa | 186,55 → 185,55 | −0,53 % | 148 → 139,5 |

På struktur gick antalet rundor från 1 036 i båda A till 677 och 668.
Alla 15 förslag godkändes i 744 av 825 rundor med bredd 16.
Det tidigare Basalt-resultatet på 463,9 tok/s ligger 5,7 tok/s högre,
men svaren skiljer sig i längd och innehåll. Ingen direkt rangordning.

Med --sixteen i m5_periodic_holdout.py matchade 20/20 anrop inklusive
uppvärmning. Den ursprungliga JSON-frågan tog 5 205 → 5 086 ms, CSV
4 275 → 4 288 ms, oregelbunden tabell 5 638 → 5 622 ms och prosa
4 445 → 4 451 ms. Tabellen använde återgång till åtta. Topp 30 006 MiB.

Med --sixteen --combined full matchade alla 32 anrop i två ordningar.
Synliga token/s omfattar hela väntan. Högsta topp 29 997 MiB.

| Fall | Ordning | Synliga tok/s A → B | Första text ms A → B | Hela svaret ms A → B |
|---|---|---:|---:|---:|
| Chatt | A/B/B/A | 33,80 → 34,19 | 1 244 → 1 228 | 1 420 → 1 404 |
| JSON | A/B/B/A | 236,78 → 253,58 | 2 016 → 1 991 | 4 316 → 4 030 |
| Prosa | A/B/B/A | 64,05 → 60,24 | 1 899 → 1 882 | 2 311 → 2 457 |
| Chatt | B/A/A/B | 32,97 → 33,69 | 1 278 → 1 246 | 1 456 → 1 425 |
| JSON | B/A/A/B | 236,67 → 249,74 | 2 021 → 2 021 | 4 318 → 4 092 |
| Prosa | B/A/A/B | 62,57 → 59,40 | 1 921 → 1 909 | 2 366 → 2 491 |

Prosa efter JSON tog längre tid i båda ordningarna. I första serien
använde prosa inga breda förslag, men antalet kopieringsrundor sjönk
från 32 till 6 och totala antalet rundor ökade från 234 till 253.
En separat B-profil på de nya frågorna matchade referensen. På JSON
summerade 68 rundor med sexton positioner till 1 904 verifieringslager,
3 324 hämtningar och cirka 39 ms uppskattad exponerad väntan.

### Sexton positioner med 16 GB, 2026-12-22

RTX 5090 med gräns 16 384 MiB, samma binär i A/B/B/A med 6,00 GB
expertcache och selektivt byte från 232 till 512 i båda armarna.
A tillåter högst åtta positioner, B sexton. 12/12 texter och
24/24 signaturer matchade referensen. Topp 15 146 MiB.

| Serie | Token/s A → B | Förändring | Första delen ms A → B |
|---|---:|---:|---:|
| Chatt | 92,95 → 92,80 | −0,16 % | 391 → 397 |
| Struktur | 164,65 → 174,85 | +6,20 % | 732 → 733 |
| Prosa | 106,65 → 106,50 | −0,14 % | 235 → 226 |

På struktur accepterades samtliga 15 förslag i 753 av 839 rundor
med bredd 16. Båda B-körningarna bytte cache, i runda 171 respektive
225. Ingen mätbar fördel för övriga två serier med detta lilla urval.

### Ordningskontroll för prosa med full budget

Samma A/B/B/A med prosa direkt efter kundservice och före JSON.
16/16 anrop matchade mellan armarna. Topp 30 079 MiB. Prosa tog
2 375 → 2 362 ms och JSON 4 347 → 4 104 ms. Förlusten på prosa
återkom alltså inte när frågorna bytte plats. Ordningen påverkar
resultatet, men försöket isolerar inte orsaken. Behåll bredd 16
avstängd som standard. Använd längre blandade samtal för nästa kontroll.

Kontrollbygget utan M5_REUSE_EXPERIMENT och M5_LIFT_WEIGHTS samt utan
periodiska förslag matchade 4/4 referenssvar från den kombinerade
seriens A-arm vid full budget. Inga breda rundor eller cachebyten
loggades. Fyra äldre matchedForkHistory-serier med 27 268 rundor
klarade den uppdaterade profilkontrollen.
