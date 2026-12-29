BART H3 Adaptive Reference Lock PRO v0.3 — experimentální
======================================================
Instalace: zavři ComfyUI. Zálohuj a nahraď původní složku
ComfyUI_H3_Adaptive_Reference_Lock ve složce custom_nodes touto složkou.
Neponechávej druhou kopii staré verze mezi custom_nodes.
Původní ComfyUI-BART v1.4 ponech nainstalovaný. Není součástí tohoto ZIPu.
Restartuj ComfyUI a obnov stránku (Ctrl+F5).
Načti BART_CINEMA_LONG30_REFERENCE_LOCK_PRO.json.
Nová skupina je nad původním živým náhledem BART. V uzlu je originální logo a barvy.

Klip: rozbalovací nabídka mění hodnotu připojeného číselného uzlu SeedNode
(ČÍSLO KLIPU). Původní increment se nemění. Stav běžícího klipu se zobrazuje
samostatně a pochází z backendu. Nastavení jiného klipu neovlivní již zařazený render.
Při ručním přeskočení na klip 2–30 musí existovat kontext předchozího klipu.
Pravidla bypassu Motion Context pro první klip zůstávají stejná jako v původním workflow.

Reference: connected bere vstup IMAGE z původního přepínače Krea/Disk;
file používá samostatnou fotografii ze složky ComfyUI/input. Nahrát umožňuje
přidat nový soubor přes standardní upload ComfyUI. Mění pouze referenci pro
korekce, nikoli referenční conditioning samotného H3. Pro stejnou fotografii
v obou větvích vyber stejný soubor také v původním LoadImage.
Výběr souboru se ukládá do workflow; po restartu se latent znovu vypočítá.
V paměti instance uzlu se uchovává pouze jedna zakódovaná reference na CPU,
nikoli celý film. Opakované použití cache závisí na životnosti instance a VAE.

Průběh: stav je odesílán přes PromptServer, node_id je UNIQUE_ID.
Čtyři kontrolky se zelenají až po skutečně provedené korekci post-CFG.
Korekce se spouští na nominálních hodnotách sigma ve 25/50/75/100 % kroků.
100 % znamená korekci posledního modelového kroku, ne export MP4.
Podle sampleru mohou některé milníky chybět; neprovedené korekce se neoznačí OK.
Pro 20 kroků jsou plánované kroky 5, 10, 15, 20. Opakované vyhodnocení sigma
nezdvojuje korekci. U velmi krátkých plánů mohou milníky spadat do téhož kroku.
Tento uzel pouze upravuje predikci x0; nezaručuje identitu, ostrost ani RGB barvy.
Podporuje očekávaný H3 zabalený AV latent (24 video kanálů, 32x2 audio).
Nepodporovaný formát je hlášen a korekce přeskočena, audio se nemění.

Ověřeno: syntaxe Python/JS, 30 syntetických běhů po 20 krocích, 120 událostí
korekce, audio bitově stejné, opakovaný sigma krok bez další korekce,
nepodporovaný formát. JSON: 148 uzlů a 193 oboustranně ověřených kabelů.
Neověřeno: skutečný H3 GPU render, browser frontend, spotřeba VRAM v ComfyUI.
Testuj nejdřív jeden krátký klip, poté dva navazující klipy. Vypnutím enabled
se vypnou korekce, nikoli samotné generování. Uzel nenahrazuje upscaler.
