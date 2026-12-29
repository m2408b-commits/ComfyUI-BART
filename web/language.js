import {bartViewportSettling,setBartText,setBartAttr} from './zoom_stability.js';
import {BART_LOGO_URL, brandBartPanel} from './bart_brand.js';
// Display strings only. Never change pin names, widget names, prompt text, paths or model identifiers.
const raw=`
Načítám seznamy ComfyUI…|Loading ComfyUI lists…
Některé seznamy nedostupné. Použij Obnovit.|Some lists unavailable. Use Refresh.
Žádný upscale model nalezen.|No upscale model found.

LoRA sloty a miniatury|LoRA slots and thumbnails
Používej pouze LoRA kompatibilní s vybraným H3 modelem.|Use only LoRAs compatible with the selected H3 model.
Obnovit LoRA|Refresh LoRAs
Náhled LoRA|LoRA preview
Bez LoRA|No LoRA
MODEL po LoRA|MODEL after LoRA
CLIP po LoRA|CLIP after LoRA

Náhled masky|Mask preview
NÁHLED MASKY|MASK PREVIEW
Náhled videa|Video preview
Náhled fotografie|Photo preview
Náhled souboru nedostupný.|File preview unavailable.
Náhled nedostupný|Preview unavailable
Náhled klipu|Clip preview
Náhled videa z H3|H3 video preview
Náhled se zobrazí po výběru / spuštění.|Preview appears after selection / execution.
Náhled masky se nepodařilo načíst.|Could not load mask preview.
Načítám skutečný náhled masky…|Loading actual mask preview…
Připraveno|Ready
Čeká na generování.|Waiting for generation.
Čeká na generování|Waiting for generation
ČEKÁ NA GENEROVÁNÍ|WAITING FOR GENERATION
Čeká na masku.|Waiting for mask.
Čeká na uložený klip|Waiting for saved clip
Zatím žádný soubor z tohoto běhu.|No file from this run yet.
Celá obrazovka|Fullscreen
Celá obrazovka / návrat|Fullscreen / return
Ukončit celou obrazovku|Exit fullscreen
Celá obrazovka není dostupná.|Fullscreen unavailable.
Standardní|Standard
Velký|Large
Smyčka|Loop
Otevřít uložené video|Open saved video
Otevřít upscalované video|Open upscaled video
Stáhnout video|Download video
Rozměry souboru|File dimensions
Délka souboru|File duration
Export • nastavení|Export • settings
ZPRACOVÁNÍ|PROCESSING
Zpracování|Processing
GENEROVÁNÍ|GENERATION
ULOŽENÍ|SAVE
Uložení a paměť|Saving and memory
Výkon a paměť|Performance and memory
VÝKON A PAMĚŤ|PERFORMANCE AND MEMORY
Ořez a parametry videa|Trim and video settings
Postprodukce • barvy, ostrost, zrno|Post-production • color, sharpness, grain
Adaptivní barvy|Adaptive colors
Ořez|Trim
Obraz|Image
Ořez švu|Seam trim
Ořez švu • snímky|Seam trim • frames
Automatický|Automatic
Kontext|Context
Index klipu|Clip index
Index pro název|Index for filename
Prefix názvu|Filename prefix
Prefix souboru|File prefix
Prefix kontextu|Context prefix
Referenční foto|Reference photo
Zapnuto|Enabled
Vypnuto|Disabled
ZAPNUTO|ON
VYPNUTO|OFF
ČÁSTEČNĚ|PARTIAL
Režim|Mode
Síla|Strength
Časová stabilita|Temporal stability
Citlivost scény|Scene sensitivity
Zachovat osvětlení|Preserve lighting
Potlačit blikání|Anti-flicker
Ochrana scény|Scene guard
Optimalizace paměti|Memory optimization
Velikost dávky|Batch size
Při chybě originál|Use original on error
Poloměr|Radius
Intenzita|Intensity
Doostření|Sharpening
Filmové zrno|Film grain
Odložit model|Offload model
Vyčistit cache|Clear cache
Vyprázdnit cache|Empty cache
Cache souborů|File cache
Čištění procesů|Process cleanup
Čištění DLL|DLL cleanup
Počet pokusů|Retry count
Zarovnat konec|Match tail
Bitová hloubka|Bit depth
Barevný prostor|Color space
Kodek|Codec
Kodek formátu|Format codec
Formát|Format
Kvalita komprese|Compression quality
Kvalita CRF|CRF quality
Řízeno kabelem|Controlled by connection
Nastavení uloženo.|Settings saved.
Widget nedostupný|Widget unavailable
Nabídka se načítá z definice uzlu.|Loading choices from node definition.
Čekám na nabídku enkodérů z ComfyUI.|Waiting for ComfyUI encoder list.
Kodek není dostupný. Vyber dostupný formát.|Codec unavailable. Select an available format.
Nativní video pro upscaler: 24 FPS. Exportní FPS řídí Director.|Native video for upscaler: 24 FPS. Director controls export FPS.
Ořez švu řídí Long Take Studio. Nastavení CreateVideo patří nativní větvi; BART export má vlastní kodek a 8bit SDR. Nativní FPS neměň.|Long Take Studio controls seam trim. CreateVideo belongs to the native branch; BART export has its own codec and 8-bit SDR. Keep native FPS unchanged.
Běh dokončen|Run completed
Běh dokončen • bez údajů o tomto studiu|Run completed • no data for this studio
Běh dokončen • náhled z tohoto běhu nedostupný|Run completed • preview unavailable
Běh přerušen|Run interrupted
Běh skončil chybou|Run failed
Dokončeno|Completed
Probíhá|Running
Přerušeno|Interrupted
Přeskočeno / neprovedeno|Skipped / not executed
Čeká|Waiting
Čeká na potvrzení dokončení|Waiting for completion confirmation
Čeká na výpočet…|Waiting for execution…
Zpracování • stav potvrzen|Processing • status confirmed
Klip uložen • běh dokončen|Clip saved • run completed
AKTUÁLNÍ KLIP|CURRENT CLIP
Vybrat klip|Select clip
První klip|First clip
Další klip|Next clip
První klip?|First clip?
První klip? (přeskočit)|First clip? (skip)
Obrazový kontext|Video context
Zvukový kontext|Audio context
Kontextový latent|Context latent
Reference a vstupy|References and inputs
Index a zdroj latentu řídí Quality MASTER.|Quality MASTER controls the clip index and latent source.
Ořez švu určí původní uzel při generování.|The original node determines seam trim at runtime.
Bez dostupného kontextového latentu pokračuje Safe Motion Context bez kontextu a předá ořez 0.|Without a context latent, Safe Motion Context continues without context and returns zero trim.
Model a sampling řídí Director a Quality MASTER. Původní uzly jsou uvnitř podgrafu.|Director and Quality MASTER control model and sampling. Original nodes are inside the subgraph.
Připojený kabel neznamená, že je zdroj aktivní. Velikost reference zůstává v Directoru.|A connected cable does not imply an active source. Reference size remains in Director.
Auto • čistý start|Auto • clean start
Načítání latentu vypnuto|Latent loading disabled
Index řízen kabelem / nedostupný|Index connected / unavailable
Zdroj určí Quality MASTER při generování|Quality MASTER selects the source at runtime
TROJITÁ LATENTNÍ PAMĚŤ|TRIPLE LATENT MEMORY
Trojitá latentní paměť – Quality MASTER|Triple latent memory – Quality MASTER
MASTER ZAPNUT|MASTER ON
MASTER VYPNUT|MASTER OFF
MASTER • PAMĚŤ VYPNUTA|MASTER • MEMORY OFF
MASTER • ŘÍZEN KABELEM|MASTER • CONNECTED INPUT
Kontinuita klipů • reference, kvalita a pohyb|Clip continuity • reference, quality and motion
Kliknutím zapneš i trojitou paměť.|Click to enable triple memory too.
Nastavení je řízeno připojeným vstupem.|Setting is controlled by a connected input.
Načítání kontextu má vlastní nastavení.|Context loading has its own settings.
Načítání latentu|Load latent
Zdrojový latent|Source latent
AUTO · další klip|AUTO · next clip
Ochrana reference je řízena kabelem.|Reference protection is controlled by a link.
Ochrana reference: widget nedostupný. Restartuj ComfyUI.|Reference protection widget unavailable. Restart ComfyUI.
AUTO • kontrola uložených latentů…|AUTO • checking saved latents…
AUTO • klip 30 již uložen. Pro nový film změň prefix.|AUTO • clip 30 already saved. Change prefix for a new movie.
AUTO • klip 01: čistý start|AUTO • clip 01: clean start
RUČNĚ · vybrat|MANUAL · select
OFF · čistý start|OFF · clean start
Latent: čeká na spuštění|Latent: waiting for execution
Ochrana reference|Reference protection
Nativní H3|Native H3
Jemná finální korekce|Gentle final correction
Původní (experiment)|Original (experimental)
Nativní H3 beze změny • monitoring a paměť.|Native H3 unchanged • monitoring and memory.
Nativní H3 + jemná korekce až po samplingu.|Native H3 + gentle correction after sampling.
Experimentální zásahy během samplingu – mohou narušit referenci.|Experimental corrections during sampling may disrupt the reference.
Vstup IMAGE|IMAGE input
Vstup IMAGE • náhled po spuštění|IMAGE input • preview after execution
Fotografie z disku|Photo from disk
Vlastní soubor MASTERu nemění obrázek v generátoru H3. Pro shodnou referenci vyber Vstup IMAGE.|MASTER's own file does not change the H3 generator image. Choose IMAGE input for a matching reference.
PŘÍPRAVA REFERENCE|REFERENCE PREPARATION
REFERENCE PŘIPRAVENA|REFERENCE READY
PAMĚŤ ULOŽENA|MEMORY SAVED
Paměť nového klipu: čeká|New clip memory: waiting
Referenční paměť: čeká|Reference memory: waiting
MASTER • QUALITY • MOTION — čeká|MASTER • QUALITY • MOTION — waiting
HOTOVO • FINÁLNÍ KOREKCE|DONE • FINAL CORRECTION
HOTOVO • NATIVNÍ H3|DONE • NATIVE H3
HOTOVO • NEÚPLNÉ KOREKCE|DONE • INCOMPLETE CORRECTIONS
NEPODPOROVANÝ LATENT|UNSUPPORTED LATENT
Bez načítání předchozího klipu|No previous clip loading
Ruční výběr zdroje|Manual source selection
Čištění vypnuto|Cleanup disabled
Nahrát|Upload
Nahrát…|Upload…
Nahrávám…|Uploading…
Chybí název|Name missing
Soubor nahrán.|File uploaded.
Soubor připraven|File ready
Soubor|File
Název souboru|Filename
Vybraný • vypnuto|Selected • disabled
Vybrat existující soubor|Select existing file
Aktivní|Active
Aktivní • prázdný|Active • empty
Doplňkové fotografie|Additional photos
Externí vstup|External input
Hlavní fotografie z disku / Krea zůstává beze změny.|Main photo from disk / Krea remains unchanged.
Obnovit soubory|Refresh files
Referenční video|Reference video
Referenční zvuk|Reference audio
Použít zvuk videa, pokud existuje|Use video audio if available
Začátek (s)|Start (s)
Délka max. (s)|Max duration (s)
Reference v promptu|References in prompt
Mapa referencí|Reference map
Foto 1 • hlavní|Picture 1 • main
Foto 2|Picture 2
Foto 3|Picture 3
Foto 4|Picture 4
Zvuk videa 1|Video audio 1
Zvuk videa 2|Video audio 2
Zvuk videa 3|Video audio 3
Prompt EN|English prompt
Šířka|Width
Výška|Height
DÉLKA (s)|DURATION (s)
ŠÍŘKA|WIDTH
VÝŠKA|HEIGHT
SNÍMKY|FRAMES
Délka • snímky|Duration • frames
Délka klipu (s)|Clip duration (s)
MODEL po LoRA|MODEL after LoRA
MODEL po Quality MASTER|MODEL after Quality MASTER
MODEL po optimalizaci|MODEL after optimization
CLIP po LoRA|CLIP after LoRA
LATENT hlavní H3|Main H3 LATENT
LATENT hlavní H3 • audio|Main H3 LATENT • audio
LATENT po Refineru|LATENT after Refiner
VIDEO • nativní 24 FPS|VIDEO • native 24 FPS
CONDITIONING • reference|CONDITIONING • reference
01 / Aktivní model|01 / Active model
01B / Modelové komponenty|01B / Model components
02 / Formát obrazu|02 / Image format
Kategorie / složka|Category / folder
Model / soubor|Model / file
Obnovit modely|Refresh models
Velikost souboru na disku|File size on disk
Pouze H3|H3 only
Všechny|All
H3 Optimalizace|H3 Optimization
Nativní H3: 24 FPS|Native H3: 24 FPS
Výstupní FPS (MP4)|Output FPS (MP4)
Připojit export|Connect export
Čeká na exportní uzel.|Waiting for export node.
Poměr stran|Aspect ratio
Rozlišení (MP)|Resolution (MP)
Latentní počet snímků|Latent frame count
Kroky|Steps
Režim seedu|Seed mode
Náhodný seed|Random seed
Uložit předvolbu|Save preset
Načíst předvolbu|Load preset
Původní nastavení|Original settings
Pokročilé / model a enkodér|Advanced / model and encoder
Pokročilé / obraz a reference|Advanced / image and reference
Pokročilé / výkon a paměť|Advanced / performance and memory
Zarovnání rozlišení|Resolution alignment
Velikost reference|Reference size
Povolit neověřený model|Allow unverified model
CLIP typ|CLIP type
Architektura neověřena|Architecture unverified
Jiná / nerozpoznaná architektura|Other / unrecognized architecture
Nedostupné|Unavailable
NEDOSTUPNÉ|UNAVAILABLE
Načítám…|Loading…
Načítání hodnot modulu…|Loading module values…
Načítání katalogu modelů…|Loading model catalog…
Načítání stavu uzlu…|Loading node state…
Načíst hodnoty modulu|Load module values
Nastavení uloženo do modulu.|Settings saved to module.
Rozměry nelze určit z místních hodnot.|Cannot determine dimensions from local values.
Rozměry z ResolutionSelector, před upscalingem|Dimensions from ResolutionSelector, before upscaling
Hodnota mimo jemný rozsah; použijte číslo a šipky.|Value outside fine range; use number and arrows.
Neplatná hodnota nebo mimo rozsah uzlu.|Invalid value or outside node range.
Parametr není dostupný nebo je řízen kabelem.|Parameter unavailable or controlled by connection.
Náhodný seed nastaven.|Random seed set.
Bypass – hodnoty zůstávají uložené.|Bypass – values remain saved.
Oba optimalizátory jsou aktivní.|Both optimizers active.
Jeden z optimalizátorů je aktivní.|One optimizer active.
H3 optimalizátor není dostupný.|H3 optimizer unavailable.
FPS řízeno kabelem.|FPS controlled by connection.
Nativní export • bez převodu.|Native export • no conversion.
Export • výběr/opakování snímků, zvuk beze změny.|Export • frame selection/repetition, audio unchanged.
Model vybrán. Kompatibilitu ověř při testu.|Model selected. Verify compatibility in a test.
Model není v načteném katalogu.|Model not in loaded catalog.
Předvolba zatím nebyla uložena.|No preset saved yet.
Předvolba uložena do vlastností uzlu. Ulož workflow.|Preset saved to node properties. Save workflow.
OPTIMALIZACE REFINERU|REFINER OPTIMIZATION
SAM3 • MASKOVÁNÍ|SAM3 • MASKING
PROLNUTÍ LATENTŮ|LATENT BLENDING
ČASOVÁ OSA PROLNUTÍ|BLEND TIMELINE
0 · původní latent|0 · original latent
Animovaný obrys|Animated outline
Obrys|Outline
Oběh (s)|Cycle (s)
Síla (%)|Strength (%)
Tloušťka (px)|Thickness (px)
Záře (px)|Glow (px)
Klíčové snímky – pokročilé nastavení|Keyframes – advanced settings
Načíst hodnoty|Load values
Použít|Apply
Použít jednoduchý přechod (nahradí křivku)|Use simple transition (replaces curve)
Jednotlivé masky|Individual masks
Klíčové snímky masky|Mask keyframes
Klíčové snímky prolnutí|Blend keyframes
Počet snímků|Frame count
Počet snímků masky|Mask frame count
První snímek|First frame
Průběh prolnutí|Blend curve
Převrátit masku|Invert mask
Rozostření masky|Mask blur
Rozšíření masky|Mask expansion
Výška masky|Mask height
Šířka masky|Mask width
Začátek prolnutí (snímek)|Blend start (frame)
Konec prolnutí (snímek)|Blend end (frame)
Seed režim|Seed mode
Prolnutí latentů uloženo.|Latent blend saved.
Hodnoty načteny z vnitřních uzlů.|Values loaded from internal nodes.
Všechny tři optimalizátory jsou aktivní.|All three optimizers active.
Optimalizátory Refineru nejsou dostupné.|Refiner optimizers unavailable.
Čištění VRAM / cache zůstává samostatné. Director a Quality MASTER se nemění.|VRAM / cache cleanup remains separate. Director and Quality MASTER are unchanged.
Celý scénář|Full script
Jeden klip|Single clip
CELÝ SCÉNÁŘ • 1–30|FULL SCRIPT • 1–30
CELÉ DIALOGY • 1–30 (volitelné)|FULL DIALOGUE • 1–30 (optional)
POSLEDNÍ FINÁLNÍ PROMPT|LAST FINAL PROMPT
Český popis scény|Czech scene description
Kdo mluví (volitelné)|Speaker (optional)
DIALOGY • VÍCE MLUVČÍCH|DIALOGUE • MULTIPLE SPEAKERS
+ Přidat repliku|+ Add dialogue turn
Jméno / <Subject N>|Name / <Subject N>
Posunout repliku nahoru|Move turn up
Posunout repliku dolů|Move turn down
Odstranit repliku|Remove dialogue turn
Více mluvčích: @Jméno na vlastním řádku, pod ním replika. Opakuj v pořadí řeči.|Multiple speakers: @Name on its own line, followed by speech. Repeat in speaking order.
Pořadí replik shora dolů. Stejný mluvčí může vystupovat opakovaně.|Turns play from top to bottom. The same speaker may appear repeatedly.
Za @ chybí jméno mluvčího.|Missing speaker name after @.
Doplň chybějící repliku před generováním.|Fill in the missing dialogue turn before generating.
Znak @ na začátku řádku je vyhrazený pro mluvčí.|@ at the beginning of a line is reserved for speakers.
Přesná česká řeč (volitelné)|Exact Czech speech (optional)
Finální anglický prompt po spuštění...|Final English prompt after execution...
Obnovit z horních polí|Refresh from upper fields
Sjednotit formát|Normalize format
Nastavit klip (samostatně)|Set clip (standalone)
Export CZ scénáře|Export Czech script
Import CZ scénáře|Import Czech script
Text uložen; formát je platný.|Text saved; format is valid.
Scéna uložena do workflow.|Scene saved to workflow.
Scénář načten.|Script loaded.
Neplatný scénář.|Invalid script.
Soubor příliš velký.|File too large.
Google Translate • překlad proběhne při spuštění workflow.|Google Translate • translation runs with the workflow.
Celý scénář vlož do režimu Celý scénář; jednotlivý klip uprav v režimu Jeden klip. Horní pole jsou technické zdrojové hodnoty.|Paste the complete script in Full script mode; edit individual clips in Single clip mode. The upper fields are technical source values.
Číslo klipu řídí připojená kostka Quality MASTER.|The connected Quality MASTER controls the clip number.
Číslo generovaného klipu nastaveno; spusť Run.|Clip number set; press Run.
Formát sjednocen: 1–30, oddělovače ===.|Format normalized: 1–30, separators ===.
Nahrát fotografii…|Upload photo…
Načíst obrázek z disku|Load image from disk
Použít vytvořený obrázek|Use generated image
Obnovit seznamy|Refresh lists
Obnovit seznamy modelů a souborů|Refresh model and file lists
Některé seznamy nedostupné. Použij Obnovit seznamy.|Some lists unavailable. Use Refresh lists.
Generovat v KREA|Generate in KREA
KREA · Použití vytvořeného obrázku|KREA · Use generated image
Použít uložený výsledek|Use saved result
✦ VYGENEROVAT FOTOGRAFII|✦ GENERATE PHOTO
Pouze Krea · bez MiniMax H3|Krea only · without MiniMax H3
Popis fotografie|Photo description
Přeložit CZ → EN (Google Translate)|Translate CZ → EN (Google Translate)
Sampling a rozlišení|Sampling and resolution
Porovnání před / po Hires|Before / after Hires comparison
Hires zapnuto|Hires enabled
LoRA management · 10 slotů|LoRA management · 10 slots
Aktivní moduly se aplikují v pořadí 1–10. Síla modelu / CLIP.|Active modules apply in order 1–10. Model / CLIP strength.
Vybraný soubor = pouze disk. Bez souboru = Krea. Žádné mutování.|Selected file = disk only. No file = Krea. No muting.
Nový seed|New seed
Uzamčený (Fixed)|Locked (Fixed)
Seed −1|Seed −1
Seed +1|Seed +1
Náhodný (Randomize)|Random (Randomize)
Režim Hires seedu|Hires seed mode
Režim mění seed pro další generování po zařazení do fronty. Při načtení z disku se seed nemění.|The mode changes the seed for the next generation after queuing. Loading from disk does not change it.
Uložit PNG|Save PNG
Uvolnit modely / cache|Unload models / cache
Síla modelu|Model strength
Síla CLIP|CLIP strength
Lokální náhled LoRA|Local LoRA preview
Architektura CLIP|CLIP architecture
DISK · Krea přeskočena|DISK · Krea skipped
KREA · vytvoření fotografie|KREA · create photo
Krea se spustí při dalším generování.|Krea will run on next generation.
Fotografie načtena. Krea se nespustí.|Photo loaded. Krea will not run.
Fotografie hotová. MiniMax H3 nebyl součástí úlohy.|Photo ready. MiniMax H3 was not part of this job.
Fotografie ve frontě · bez MiniMax H3.|Photo queued · without MiniMax H3.
Výsledek uložen jako hlavní reference.|Result saved as main reference.
— bez souboru —|— no file —
Obnovit|Refresh
Zdroj videa|Video source
Vybrat video|Select video
Hledat video|Find video
📁 Otevřít video z disku…|📁 Open video from disk…
✕ Odebrat / AUTO H3|✕ Remove / AUTO H3
Odebráním souboru se obnoví automatický výstup H3. Soubor se z disku nemaže.|Removing the file restores automatic H3 output. The disk file is not deleted.
Složka v ComfyUI|ComfyUI folder
Grafická paměť • VRAM|GPU memory • VRAM
Zjišťuji GPU…|Detecting GPU…
Čeká na měření.|Waiting for measurement.
Aktuální obsazení GPU|Current GPU usage
Využití VRAM|VRAM usage
Bez dostupných údajů o VRAM|VRAM data unavailable
Měření GPU není dostupné|GPU measurement unavailable
Vysoké vytížení • zvaž menší dávku|High usage • consider smaller batch
Velmi málo volné VRAM • hrozí nedostatek paměti|Very low free VRAM • out-of-memory risk
Aktivní funkce se provedou po H3|Enabled functions run after H3
Zkušební klip • žádný upscale, RIFE ani HDR|Test clip • no upscale, RIFE or HDR
UPSCALE STUDIO VYPNUTO|UPSCALE STUDIO OFF
UPSCALE STUDIO ZAPNUTO|UPSCALE STUDIO ON
○ UPSCALE STUDIO VYPNUTO|○ UPSCALE STUDIO OFF
✓ UPSCALE STUDIO ZAPNUTO|✓ UPSCALE STUDIO ON
Export a paměť|Export and memory
✦ ZPRACOVAT VIDEO SAMOSTATNĚ|✦ PROCESS VIDEO SEPARATELY
Soubor z disku • bez generování H3|File from disk • without H3 generation
Rozlišení (bez deformace)|Resolution (no distortion)
Max. výška|Max height
Max. šířka|Max width
Násobek FPS|FPS multiplier
Dávka RIFE|RIFE batch
Cílový jas (nitů)|Target brightness (nits)
Uvolnit modely před zpracováním|Unload models before processing
Všechny složky|All folders
Video načteno.|Video loaded.
Video uloženo.|Video saved.
HDR10 metadata ověřena.|HDR10 metadata verified.
Samostatné zpracování dokončeno.|Standalone processing completed.
Upscale vypnutý.|Upscale disabled.
Seznam souborů se nepodařilo načíst.|Could not load file list.
AUTO · nativní výstup H3|AUTO · native H3 output
AUTO • aktuální výstup H3|AUTO • current H3 output
AUTO • výstup H3|AUTO • H3 output
DISK • vybraný soubor|DISK • selected file
Video z disku|Video from disk
První snímek videa|First video frame
OPERAČNÍ PAMĚŤ (RAM)|SYSTEM MEMORY (RAM)
Vytížení CPU|CPU utilization
Využito RAM|RAM used
Využití disku|Disk usage
Zbývá / Volno RAM|Remaining / free RAM
GPU Výkon|GPU power
⏳ Čistím...|⏳ Cleaning...
⚡ Vše|⚡ All
Chyba při čištění|Cleanup failed
Hotovo|Done
Zbývá|Remaining
Nastavení náhledu|Preview settings
⚙ Nastavení živého náhledu|⚙ Live preview settings
Živý náhled videa (spusť Run)|Live video preview (press Run)
Další snímek|Next frame
Předchozí snímek|Previous frame
FPS přehrávání|Playback FPS
Max rozlišení (px)|Max resolution (px)
Počet snímků (frames)|Frame count
Skrýt původní náhled|Hide original preview
Zapnout / vypnout zvuk (vyžaduje připojený audio_vae)|Toggle audio (requires connected audio_vae)
Přepnout rychlost 0.5× / 1×|Toggle speed 0.5× / 1×
Zdroj klipů|Clip source
Přidat složku|Add folder
Otevřít soubory…|Open files…
Vyprázdnit|Clear list
Časová osa|Timeline
Vyber klip|Select a clip
Seřadit 1–30|Sort 1–30
Odebrat vyřazené|Remove excluded
Způsob spojení|Join mode
Automatická kontrola kompatibility|Automatic compatibility check
BEZ REKOMPRESE|STREAM COPY
Zachování původní kvality|Preserve original quality
SJEDNOTIT KLIPY|NORMALIZE CLIPS
SDR · rozměry a FPS podle prvního klipu|SDR · dimensions and FPS from first clip
Výstupní film|Output movie
HDR10: pouze kompatibilní klipy bez rekomprese. Zvuk zachován.|HDR10: compatible clips only, without re-encoding. Audio preserved.
Kontrola|Check
Příprava|Prepare
Spojení|Join
Zvuk|Audio
Otevřít výsledný film|Open final movie
▶ SPOJIT KLIPY|▶ JOIN CLIPS
Zavřít ✕|Close ✕
Kodek nelze přehrát v prohlížeči.|Codec cannot be played in browser.
Film uložen.|Movie saved.
Zařazuji do fronty…|Queuing…
Nahrání selhalo:|Upload failed:
Spuštění selhalo:|Start failed:
Spojení selhalo:|Join failed:
Nahrávám video do ComfyUI…|Uploading video to ComfyUI…
Zpracování selhalo:|Processing failed:
Generování selhalo:|Generation failed:
Seznam souborů nedostupný:|File list unavailable:
Číslo klipu nastaveno:|Clip number set:
Ochrana scény: — • střihy: —|Scene guard: — • cuts: —
Více exportních uzlů – nelze jednoznačně řídit.|Multiple export nodes – cannot determine which to control.
Připoj BART • Výstupní FPS před SaveVideo nebo načti nový workflow.|Connect BART Output FPS before SaveVideo or load a new workflow.
Uzel není registrován|Node not registered
Chybí VIDEO vstup|VIDEO input missing
Nelze připojit vstup|Cannot connect input
Nelze připojit výstup|Cannot connect output
Export FPS připojen. Ulož workflow.|Export FPS connected. Save workflow.
Export nelze připojit:|Cannot connect export:
Vnitřní uzly nenalezeny:|Internal nodes not found:
Neplatný režim:|Invalid mode:
nezjištěna|unknown
MiniMax H3 video/audio • rozpoznáno z hlavičky|MiniMax H3 video/audio • detected from header
• aktuální výběr mimo filtr|• current selection outside filter
GGUF je zatím pouze v katalogu.|GGUF is currently catalog-only.
souborů v registrovaných složkách.|files in registered folders.
Katalog se nepodařilo načíst:|Could not load catalog:
Převzetí výsledku selhalo:|Could not adopt result:
Zařazuji samostatnou fotografii do fronty…|Queuing standalone photo…
Samostatné spuštění selhalo:|Standalone execution failed:
Rychlost / vytížení jádra|Core speed / utilization
IDLE • Čeká na generování|IDLE • Waiting for generation
Tiny VAE dekodér|Tiny VAE decoder
Hotovo 0 % • Zbývá 100 %|Done 0% • Remaining 100%
Zbývá --:-- • Uplynulo 00:00|Remaining --:-- • Elapsed 00:00
Quality MASTER není připojen přímo.|Quality MASTER is not directly connected.
ručně|manual
Ruční zdroj nelze ověřit|Cannot verify manual source
Zvukový kontext musí být celé číslo 0–4096.|Audio context must be an integer from 0 to 4096.
Obrazový kontext nesmí být prázdný.|Video context cannot be empty.
Scénář|Script
Popis scény|Scene description
Řádek === je vyhrazený oddělovač.|The line === is a reserved separator.
Vypravěč|Narrator
Neočekávaná podsložka|Unexpected subfolder
% · čeká|% · waiting
Poměr jemných frekvencí: —|High frequency ratio: —
čeká|waiting
• finální korekce OK|• final correction OK
Sampler neprovedl všechny plánované korekce.|Sampler did not perform all planned corrections.
nepřijata|not accepted
Poměr jemných frekvencí:|High frequency ratio:
(nikoli skóre kvality)|(not a quality score)
nedostupné|unavailable
Čisticí cykly:|Cleanup cycles:
• pokles rezervované cache:|• reserved cache reduction:
Lokální číslo|Local number
Synchronizováno s ČÍSLO KLIPU|Synchronized with CLIP NUMBER
Připoj číselný uzel clip_index pro ovládání scén.|Connect the clip_index number node to control scenes.
Číslování slotů zůstává stálé. Před H3 se značky automaticky přeloží. Zvuk referenčního videa: <Video Audio N>.|Slot numbering stays fixed. Tags are automatically remapped before H3. Reference video audio: <Video Audio N>.
Server nevrátil název|Server returned no filename
/3 aktivní|/3 active
Doplň aktivní slot:|Fill active slot:
Doplň aktivní|Fill active
Seznam souborů nedostupný. Lze zadat název ručně.|File list unavailable. Enter a filename manually.
Příliš složitý obrys pro živý náhled|Outline too complex for live preview
Canvas 2D nedostupný|Canvas 2D unavailable
Příliš mnoho samostatných obrysů|Too many separate outlines
První klip: původní automatické přeskočení. Délka klipu je řízena z Directoru; prolnutí je samostatné.|First clip: original automatic bypass. Director controls clip duration; blending is separate.
snímek|frame
snímků|frames
· některé náhledy se nepodařilo načíst|· some previews could not be loaded
V tomto běhu nebyl doručen nový náhled masky (např. přeskočení Refineru).|No new mask preview received during this run (e.g. Refiner skipped).
0 = původní latent, 1 = Refiner. Časová osa ukazuje jednoduchý přechod; skutečná křivka závisí na zvolené interpolaci.|0 = original latent, 1 = Refiner. Timeline shows a simple transition; actual curve depends on interpolation.
– posuvník|– slider
zvýšit|increase
snížit|decrease
Klíčové snímky nedostupné nebo řízené kabelem.|Keyframes unavailable or controlled by connection.
snímků (plán)|frames (planned)
Délku z Directoru nelze ověřit|Cannot verify Director duration
Vlastní nebo složitější křivka – její hodnoty zůstávají zachovány.|Custom or complex curve – values remain unchanged.
Klíčové snímky nejsou dostupné.|Keyframes unavailable.
Počet snímků nelze bezpečně určit. Křivku lze upravit ručně.|Cannot safely determine frame count. Edit the curve manually.
Konec původní křivky přesahuje plánovanou délku klipu. Hodnoty se samy nemění. Uprav začátek nebo konec.|Original curve end exceeds planned clip duration. Values do not change automatically. Adjust start or end.
Neplatná křivka. Použij rostoucí čísla snímků a hodnoty 0 až 1, např. 0:0, 22:0, 30:1.|Invalid curve. Use increasing frame numbers and values from 0 to 1, e.g. 0:0, 22:0, 30:1.
Vnitřní optimalizátory nenalezeny nebo mají jiný režim než Active/Bypass.|Internal optimizers not found or in a mode other than Active/Bypass.
Některé optimalizátory jsou v Bypassu. Zapnutím aktivuješ všechny tři.|Some optimizers are bypassed. Enable to activate all three.
Bypass – nastavené hodnoty zůstávají uložené.|Bypass – configured values remain saved.
Nedostupné v této verzi uzlu|Unavailable in this node version
– uloženo|– saved
Neplatná hodnota:|Invalid value:
• část přeskočena|• partially skipped
Čeká na výpočet|Waiting for execution
Další část workflow|Next part of workflow
Připraveno • UI 2.4.2|Ready • UI 2.4.2
Výpočet snímků podle uloženého workflow při 24 FPS. Rozměry před upscalingem podle ResolutionSelector.|Frame count from saved workflow at 24 FPS. Dimensions before upscaling from ResolutionSelector.
Volné: — GiB|Free: — GiB
H3 DiT (IC: čistý ref2va)|H3 DiT (IC: plain ref2va)
· HDR10 ověřeno|· HDR10 verified
Načtení selhalo:|Loading failed:
Kodek nelze přehrát v prohlížeči; zobrazuji první snímek, pokud je dostupný.|Browser cannot play codec; showing first frame if available.
Zařazuji zpracování do fronty…|Queuing processing…
Zpracování…|Processing…
Fullscreen API není dostupné|Fullscreen API unavailable
Celá obrazovka:|Fullscreen:
Prohlížeč video nepřehrál. Použij odkaz na uložený soubor.|Browser could not play video. Use the saved file link.
Řízen kabelem • hodnota zde není ručně nastavitelná|Controlled by connection • cannot edit value here
Nelze načíst hodnotu:|Cannot load value:
FFV1 (bezeztrátový RGB8)|FFV1 (lossless RGB8)
Pevný profil. CRF se nepoužívá. Náhled závisí na podpoře prohlížeče.|Fixed profile. CRF is not used. Preview depends on browser support.
Nižší CRF = vyšší kvalita a větší soubor. 8bit SDR • zvuk automaticky. Náhled závisí na podpoře prohlížeče.|Lower CRF = higher quality and larger file. 8-bit SDR • automatic audio. Preview depends on browser support.
Nabídka exportu:|Export choices:
• chybí:|• missing:
PARAMETRY VYBRANÉHO MODELU|SELECTED MODEL PARAMETERS
✓ POTVRDIT NASTAVENÍ KLIPU|✓ CONFIRM CLIP SETTINGS
✓ NASTAVENÍ POTVRZENO|✓ SETTINGS CONFIRMED
AUTOMATICKÉ POKRAČOVÁNÍ|AUTO CONTINUE
Výchozí model|Default model
Vyber výchozí model…|Choose default model…
✓ POTVRDIT AUTOMATICKÝ PROFIL|✓ CONFIRM AUTO PROFILE
✓ AUTOMATICKÝ PROFIL POTVRZEN|✓ AUTO PROFILE CONFIRMED
Profily modelů · volitelně|Model profiles · optional
Servisní režim · diagnostika|Service mode · diagnostics
BART G06 · AKTIVNÍ|BART G06 · ACTIVE
＋ NOVÝ PROJEKT|＋ NEW PROJECT
Zpět na aktuální klip|Back to current clip
PŘESNÝ START · FL2VA|EXACT START · FL2VA
Vlastní pětipístový řídicí motor nad MiniMax H3.|Custom five-piston controller for MiniMax H3.
Přepnutí na originální MiniMax H3 pro srovnávací testy.|Switch to original MiniMax H3 for comparison.
Výchozí návaznost (pokud Timeline neurčuje jinak)|Default continuity (unless overridden in Timeline)
Pro klipy bez vlastního potvrzeného plánu. Rozpracovaný nepotvrzený plán automatiku zastaví.|For clips without a confirmed plan. An unfinished draft stops auto continuation.
ZAPNUTO|ON
VYPNUTO|OFF
PROBÍHÁ|RUNNING
HOTOVO|DONE
CHYBA|ERROR
OVĚŘENÝ PRŮCHOD|VERIFIED PASS
NAČÍTÁM…|LOADING…
Načítám projekt…|Loading project…
Sjednocený formát|Unified format
Uloženo:|Saved:
↓ Uložit MP4 jako…|↓ Save MP4 as…
Celý film|Entire film
▶ PŘIPRAVIT A PŘEHRÁT|▶ PREPARE AND PLAY
▶ Přehrát|▶ Play
■ Zastavit|■ Stop
↻ Smyčka|↻ Loop
BART Optimalizace|BART Optimization
BART Anatomie|BART Anatomy
BART Kotva reality|BART Reality Anchor
BART Návaznost|BART Continuity
BART Live Náhled|BART Live Preview
BART Maska SAM|BART SAM Mask
BART Genesis|BART Genesis
BART Refiner|BART Refiner
CENTRÁLNÍ OVLÁDÁNÍ MODULŮ|CENTRAL MODULE CONTROL
Adaptivní návaznost: pouze při BART Engine Unified ON, stejném modelu/VAE a bez střihu. Není to SAM ani časová latentní maska.|Adaptive continuity: only with BART Engine Unified ON, same model/VAE, and no cut. Not SAM or temporal latent mask.
BART Kotva reality: Picture 1 + OKLab aktivní pro klipy 2–30.|BART Reality Anchor: Picture 1 + OKLab active for clips 2–30.
H3 Math v2: Padé-LogSNR akcelerace|H3 Math v2: Padé-LogSNR acceleration
H3 Math v2: práh křivosti Padé|H3 Math v2: Padé curvature threshold
KREA: pro vypnutí nejprve vytvoř nebo načti referenční obrázek. Během generování režim neměň.|IMAGE STUDIO: to disable, first create or load a reference image. Do not change mode during generation.
Kabeláž|Wiring
Komety a světelné lišty|Comets & light bars
Komety a světelné lišty VYPNUTY napříč celým workflow.|Comets & light bars OFF across entire workflow.
Komety a světelné lišty ZAPNUTY napříč celým workflow.|Comets & light bars ON across entire workflow.
L05 součást motoru|L05 part of engine
L05: jediný korekční průchod během generování.|L05: single correction pass during generation.
Latentní korekce:|Latent correction:
Latentní návaznost vyžaduje BART Motor|Latent continuity requires BART Engine
Motor UNIFIED neaktivní.|UNIFIED Engine inactive.
Nastavení není dostupné nebo právě běží generování. Ověř připojené studio a H3 Director.|Settings unavailable or generation is running. Check connected studio and H3 Director.
Nenalezeny žádné rozpoznané výstupy BART.|No recognized BART outputs found.
OKLab barevná kotva proti Klipu 1|OKLab color anchor against Clip 1
Picture 1 master kotva (trvalá fotka)|Picture 1 master anchor (persistent photo)
Síla jasu (Luma)|Luminance strength (Luma)
Síla barev (Chroma)|Color strength (Chroma)
Ochrana obličeje a prstů (Anatomy v2)|Face & finger protection (Anatomy v2)
Ovládání Image Studia|Image Studio Control
Ovládání v Cinema Enhancements|Controlled in Cinema Enhancements
01 / CLIP & MODEL STUDIO|01 / CLIP & MODEL STUDIO
02 / TECHNICKÉ NASTAVENÍ H3|02 / H3 TECHNICAL SETTINGS
03 / ROZLIŠENÍ VIDEA|03 / VIDEO RESOLUTION
TECHNICKÉ NASTAVENÍ H3|H3 TECHNICAL SETTINGS
10 LoRA slotů|10 LoRA slots
Délka klipu|Clip duration
Délka – sekundy|Duration (seconds)
Počet snímků|Frame count
Délka respektuje nativní mřížku H3 (17k+5). Formáty jsou zarovnány na 32 px.|Duration respects native H3 grid (17k+5). Formats are aligned to 32 px.
AUTO DALŠÍ •|AUTO NEXT •
AUTO DALŠÍ • OFF|AUTO NEXT • OFF
AUTO DALŠÍ • ON|AUTO NEXT • ON
Aktivní kontext|Active context
Aktivní optimalizace se vloží do cesty MODEL před vzorkováním. Vypnutá nevkládá žádné optimalizační uzly.|Active optimization is inserted into MODEL path before sampling. When off, no optimization nodes are added.
Automatický profil není kompletní.|Auto profile is incomplete.
Automatika zastavena. Aktuální operace doběhne, další se nezařadí.|Auto mode stopped. Current operation will finish, next will not be queued.
Automatika zastavena: první klip nebyl zařazen.|Auto mode stopped: first clip was not queued.
BART ENGINE UNIFIED · AKTIVNÍ|BART ENGINE UNIFIED · ACTIVE
BUDOUCÍ KLIP|UPCOMING CLIP
Bez uloženého profilu pro tento model.|No saved profile for this model.
Běží úloha. Obnovení odlož.|Job is running. Postpone refresh.
Běží úloha. Projekt změň až po jejím dokončení.|Job is running. Change project after it finishes.
Celý film:|Entire film:
Chyba generování|Generation error
Dekódování zvuku|Audio decoding
Export a uložení kandidáta|Export & save candidate
Film – výpočetní čas:|Film – compute time:
Finální VAE dekódování|Final VAE decoding
Finální klip ještě není hotový. Clip Approval může zobrazovat předchozí klip.|Final clip is not ready yet. Clip Approval may show the previous clip.
Hlavní generování H3 / Live Preview|Main H3 generation / Live Preview
Kalibrace: zatím bez měření stejného nastavení|Calibration: no measurement for this setup yet
Nový klip připraven ke schválení|New clip ready for approval
Odhad z naměřených běhů stejného nastavení|Estimate from measured runs of this setup
Příprava modelu a referencí|Preparing model & references
Sestavení videa|Assembling video
Uplynulo / zbývá / celkem:|Elapsed / remaining / total:
Čeká na potvrzený výstup|Waiting for confirmed output
DISK · generování přeskočeno|DISK · generation skipped
Fotografie ve frontě ·|Photo queued ·
IMAGE STUDIO · Použití vytvořeného obrázku|IMAGE STUDIO · Using generated image
MINIMAX H3 · vytvoření fotografie|MINIMAX H3 · create photo
MOSS · vytvoření fotografie|MOSS · create photo
KREA · vytvoření fotografie|KREA · create photo
Měřítko|Scale
Nenalezen žádný Krea model.|No Krea model found.
Nenalezen žádný MiniMax H3 Image model.|No MiniMax H3 Image model found.
Zatím není stažený žádný MOSS model. Stáhni ho do diffusion_models a klikni Obnovit modely.|No MOSS model downloaded yet. Download to diffusion_models and click Refresh models.
Není vybrán model|No model selected
Náhled vybraného modelu|Selected model preview
Po stažení nových modelů klikni Obnovit|Click Refresh after downloading new models
Obnovit modely|Refresh models
Obnovit seznamy|Refresh lists
Použít přímo z disku|Use directly from disk
Použít vytvořený obrázek|Use generated image
Načíst obrázek z disku|Load image from disk
Bez fotky (Text-to-Image)|No photo (Text-to-Image)
Ref. pro Image: vypnuto nebo bez aktivních fotek|Image refs: disabled or no active photos
Režim fotografie|Photo mode
Upscaler zapnutý|Upscaler enabled
Hires zapnuto|Hires enabled
VIZUÁLNÍ VÝBĚR MODELU|VISUAL MODEL SELECTOR
Živý náhled generování|Live generation preview
Čekám na náhled sampleru…|Waiting for sampler preview…
— nevybráno —|— not selected —
PŘERUŠENO / CHYBA|INTERRUPTED / ERROR
Živý náhled zapnutý|Live preview enabled
LoRA konfigurace není dostupná.|LoRA configuration unavailable.
Nastavení optimalizace H3 – výkon a paměť|H3 Optimization settings – performance & memory
OPTIMALIZACE • NEDOSTUPNÁ|OPTIMIZATION • UNAVAILABLE
OPTIMALIZACE • ČÁSTEČNĚ|OPTIMIZATION • PARTIAL
Optimalizace není dostupná v interních uzlech.|Optimization unavailable in internal nodes.
Posuvník:|Slider:
Přepínání: uzamčený → −1 → +1 → náhodný|Toggle: locked → −1 → +1 → random
REŽIM SEEDU •|SEED MODE •
Režim seedu:|Seed mode:
Režimy seedu nejsou dostupné v interním uzlu.|Seed modes unavailable in internal node.
Náhodný|Random
Uzamčený|Locked
Filmový střih zachová projekt a schválené postavy, ale nepřenáší předchozí pohyb. Další klipy zvol jako Plynulá návaznost.|Film cut keeps project and approved characters without carrying over previous motion. Use Smooth continuity for subsequent clips.
MOTION CONTEXT · náhled|MOTION CONTEXT · preview
Motion paměť: posledních 56 snímků schváleného klipu.|Motion memory: last 56 frames of approved clip.
Motion paměť: vypnuta.|Motion memory: disabled.
Nastavení klipu se změnilo. Nejprve jej znovu generuj.|Clip settings changed. Regenerate it first.
Obnovit stav schválení|Refresh approval status
Pohybová paměť motoru: režim v Directoru. 56 snímků = 2,33 s.|Engine motion memory: mode in Director. 56 frames = 2.33 s.
Schválí čekající klip a pokračuje dalším.|Approves pending clip and continues to next.
Výchozí|Default
Zamítne čekající klip a automaticky spustí novou variantu stejného čísla.|Rejects pending clip and automatically generates a new variant.
Zamítnout aktuální verzi a znovu generovat?|Reject current version and regenerate?
Zkopírovat token schválení|Copy approval token
Plynulá návaznost|Smooth continuity
Znovu generovat čekající klip|Regenerate pending clip
Celý film / Export MP4|Entire film / Export MP4
FILMOVÝ STŘIH · zachovat postavy|FILM CUT · keep characters
Nový záběr|New shot
Nový záběr / střih|New shot / cut
Návaznost: poslední schválený klip|Continuity: last approved clip
Adaptivní ochrana kvality (během generování)|Adaptive quality protection (during generation)
Barevný animovaný obrys|Animated colored outline
Bez SAM3 · celý obraz|Without SAM3 · full image
Chyba vykreslení latentní mapy.|Failed to render latent map.
Masku se nepodařilo zobrazit.|Could not display mask.
NASTAVENÍ MASKY · SAM3|MASK SETTINGS · SAM3
NASTAVENÍ REFINERU|REFINER SETTINGS
Nastavení Refineru|Refiner settings
Nastavení latentní korekce|Latent correction settings
Nastavení obrazové masky|Image mask settings
NÁHLED LATENTNÍ MASKY · BART|LATENT MASK PREVIEW · BART
NÁHLED SKUTEČNÉ MASKY|ACTUAL MASK PREVIEW
Náhled nelze načíst:|Preview cannot be loaded:
Obrazová maska, latentní korekce a finální zdokonalení · aktivace v Cinema Enhancements.|Image mask, latent correction & final refinement · activate in Cinema Enhancements.
Přehrát / zastavit|Play / pause
Původní časová maska (po generování)|Original temporal mask (after generation)
Vypnutý modul nespouští SAM3 ani druhý sampler.|Disabled module does not run SAM3 or second sampler.
Čeká na aktivní latentní masku (nezávisle na Refineru).|Waiting for active latent mask (independent of Refiner).
Čeká na generování s aktivní SAM maskou.|Waiting for generation with active SAM mask.
Tloušťka|Thickness
Tloušťka obrysu|Outline thickness
Oběh (s)|Cycle (s)
Záře|Glow
Záře (px)|Glow (px)
Síla (%)|Strength (%)
Načíst hodnoty|Load values
Automatická hlavička (auto = dle Timeline)|Automatic header (auto = per Timeline)
BART PROMPT V13.12 • hlasové zadávání|BART PROMPT V13.12 • voice input
CELÝ SCÉNÁŘ • 30 KLIPŮ|FULL SCRIPT • 30 CLIPS
Celý film nebo jeden vybraný klip • velký editor • diktování|Full film or single clip • large editor • dictation
Cíl:|Target:
DIALOGY CELÉHO FILMU • 1–30|FULL FILM DIALOGUES • 1–30
Diktování:|Dictation:
Dokončuji diktování…|Finishing dictation…
JEDEN KLIP / ČÁST|SINGLE CLIP / PART
Jazyk diktování|Dictation language
Mikrofon vypnutý.|Microphone off.
Mikrofon → aktivní textové pole|Microphone → active text field
Nadiktovat český popis scény pro klip|Dictate scene description for clip
Nezachytila jsem řeč.|No speech detected.
Pokračování|Continuation
Povol mikrofon v nastavení webu.|Allow microphone in browser site settings.
Repliky postav a více mluvčích • samostatné diktování|Character lines & multi-speaker • dedicated dictation
Rozpoznávám:|Recognizing:
Rozpoznávání řeči není v tomto prohlížeči dostupné.|Speech recognition is not available in this browser.
SCÉNÁŘ FILMU • VŠECH 30 KLIPŮ|FILM SCRIPT • ALL 30 CLIPS
Služba rozpoznávání řeči není dostupná.|Speech recognition service unavailable.
Společný popis postav (CZ) – zadat jednou pro celý film|Shared character description – enter once for the whole film
Aliasy (odděluj |)|Aliases (separate with |)
Bez kandidátů. Po schválení klipu proběhne CPU sken, případně ho spusť ručně.|No candidates. CPU scan runs after clip approval, or start it manually.
CPU sken schváleného klipu…|CPU scanning approved clip…
Jméno / přejmenovat|Name / rename
Momentálně žádné vhodné nebo kontrolované kandidáty.|Currently no suitable or reviewable candidates.
Načítám Picture 1…|Loading Picture 1…
Nejdřív schval klip, ze kterého chceš vybrat postavu.|First approve the clip you want to pick a character from.
Nejdřív vyber schválený klip.|First select an approved clip.
Nejdřív vyber správnou postavu ze seznamu.|First select the right character from the list.
Nejprve vyznač větší oblast tváře.|First mark a larger face area.
Nová postava – jméno|New character – name
Náhled. Pro označení klikni na „Vybrat obličej“.|Preview. Click "Select face" to mark.
Nízká kvalita – ověř výřez|Low quality – verify crop
Označ větší oblast obličeje (alespoň 4 % šířky a výšky).|Mark a larger face area (at least 4% width and height).
Picture 1 přiřazena ke známé postavě.|Picture 1 assigned to existing character.
Potvrzená vizuální identita|Confirmed visual identity
Přiřadit existující postavě|Assign to existing character
Referenční snímek postavy|Character reference frame
Režim výběru je aktivní.|Selection mode active.
Ruční výběr postavy ze schváleného klipu|Manual character selection from approved clip
Ruční výřez byl uložen jako nepotvrzený kandidát.|Manual crop saved as unconfirmed candidate.
Scénář postav:|Character script:
Směrování referencí|Reference routing
Zapni nezávisle, kam posílat aktivní sloty níže. Pro Krea se reference nepoužívají.|Toggle independently where to send active slots below. Not used for Krea.
Délka max. (s)|Max duration (s)
Šířka / výška|Width / height
Poměr stran|Aspect ratio
Volný poměr|Free ratio
UPSCALE STUDIO NEAKTIVNÍ|UPSCALE STUDIO INACTIVE
UPSCALE STUDIO AKTIVNÍ|UPSCALE STUDIO ACTIVE
Zapni v Cinema Enhancements|Enable in Cinema Enhancements
NEAKTIVNÍ|INACTIVE
AKTIVNÍ|ACTIVE
Název klipu…|Clip name…
ZPRACOVAT VIDEO SAMOSTATNĚ|PROCESS VIDEO STANDALONE
Soubor z disku • bez generování H3|File from disk • without H3 generation
Čeká na měření.|Waiting for measurement.
ALR · dávka|ALR · dose
BEZ ZÁSAHU|NO INTERVENTION
Celý klip · maximum přes časové vrstvy|Full clip · max across temporal layers
Dávka RMS|RMS Dose
HF poměr|HF Ratio
Kanály|Channels
Mapu nelze načíst|Cannot load map
Načítám mapu…|Loading map…
Nejnovější krok|Latest step
Poslední korekce|Last correction
PŘEHLED · všechny čtyři mapy|OVERVIEW · all four maps
PŘERUŠENO|INTERRUPTED
Sledovat aktuální krok|Follow current step
ZAHŘÍVÁNÍ|WARMUP
ZÁSAH PŘIJAT|INTERVENTION ACCEPTED
Časová latentní vrstva|Temporal latent layer
Síla stabilizace|Stabilization strength
Začátek|Start
Nastavení stabilizace uloženo.|Stabilization settings saved.
BART: Skrýt nativní ovladače|BART: Hide native controls
BART: Zobrazit nativní ovladače (záloha)|BART: Show native controls (backup)
Zkopírováno|Copied
Kopírovat|Copy
BART MAPA|BART MAP
Mapa|Map
Nastavení barev a Render Guardu|Color & Render Guard settings
Ostatní BART|Other BART
Ostatní uzly|Other nodes
Skrýt mapu (Alt+M)|Hide map (Alt+M)
Zobrazit BART minimapu (Alt+M)|Show BART minimap (Alt+M)
Táhni myší pro přesunutí mapy|Drag to move map
Zobrazit celé workflow|Fit entire workflow
Žádné uzly ve workflow|No nodes in workflow
Výchozí barvy|Default colors
Render Guard (proti blikání)|Render Guard (anti-flicker)
Uspí kostky mimo obrazovku a při oddálení zobrazí lehkou kartu proti blikání|Sleeps off-screen nodes and shows light proxy card when zoomed out
NADIKTOVAT PROMPT|DICTATE PROMPT
ZASTAVIT MIKROFON|STOP MICROPHONE
Spustit nebo zastavit hlasové zadávání promptu|Start or stop voice prompt dictation
Google Translate • překlad proběhne při spuštění workflow.|Google Translate • translation runs when workflow starts.
Celý scénář vlož do režimu Celý scénář; jednotlivý klip uprav v režimu Jeden klip. Rozšířené parametry jsou v nastavení postav a hlavičky.|Paste the full script in Full Script mode; edit a single clip in Single Clip mode. Advanced options are in Character & Header settings.
CELÝ SCÉNÁŘ • 1–30|FULL SCRIPT • 1–30
CELÝ SCÉNÁŘ|FULL SCRIPT
Celý scénář|Full script
celý scénář|full script
POSTAVY A HLAVIČKA|CHARACTERS & HEADER
identity / definice|identities / definitions
CINEMA TIMELINE • 1–30|CINEMA TIMELINE • 1–30
přechody / délky|transitions / durations
JEDNA DÉLKA (řízeno z Directoru)|UNIFORM DURATION (controlled by Director)
Vlastní definice|Custom definition
Úvodní definice|Opening definition
Výchozí délka|Default duration
Výchozí návaznost|Default continuity
Zpracovávám řeč…|Processing speech…
Čekám na aktivaci mikrofonu…|Waiting for microphone activation…
Čeština|Czech
Číslo klipu řídí Native Cinema Director podle schválené historie.|Clip number is controlled by Native Cinema Director based on approved history.
FILMOVÝ STŘIH|FILM CUT
Text vložen do|Text inserted into
aktivního pole|active field
celé dialogy|all dialogues
scéna klipu|clip scene
scény|scene
vybraná replika|selected line
OBRAZOVÁ MASKA SAM 3|SAM 3 IMAGE MASK
OBRAZOVÁ MASKA SAM|SAM IMAGE MASK
Obrazová maska SAM 3|SAM 3 Image Mask
Obrazová maska SAM|SAM Image Mask
Výběr objektu pro cílené zdokonalení. Vyžaduje aktivní Refiner.|Object selection for targeted refinement. Requires active Refiner.
LATENTNÍ KOREKCE BART|BART LATENT CORRECTION
REFINER NEAKTIVNÍ|REFINER INACTIVE
zapni v Cinema Enhancements|enable in Cinema Enhancements
REFINER AKTIVNÍ|REFINER ACTIVE
řídí Cinema Enhancements|controlled by Cinema Enhancements
PŘIPRAVENO|READY
Refiner vypnutý|Refiner off
ČASOVÁ MASKA|TEMPORAL MASK
SAM masku a motor UNIFIED zapínáš v Cinema Enhancements. Refiner bez SAM masky pracuje s celým obrazem.|Enable SAM mask and UNIFIED engine in Cinema Enhancements. Without SAM mask, Refiner processes the full image.
Refiner lze měnit mezi schválenými klipy. Dokud některý čeká na schválení, Director další generování nespustí.|Refiner can be changed between approved clips. While a clip awaits approval, Director will not start another generation.
RC23B · X-RAY LIVE STUDIO · volitelný Refiner|RC23B · X-RAY LIVE STUDIO · optional Refiner
SAM3 · cílený Refiner|SAM3 · targeted Refiner
Skutečná maska SAM3|Actual SAM3 mask
Snímek náhledu (od 0)|Preview frame (from 0)
Rozostření|Blur
Rozšíření|Expand
Základní práh odchylky|Base deviation threshold
Základní síla korekce (RMS)|Base correction strength (RMS)
nulová korekce|zero correction
Po dekódování tlumí krátké kolísání detailů. Funguje i s vypnutým motorem. Při diagnostice se vynechá.|Dampens short detail flicker after decoding. Works even with engine off. Skipped during diagnostics.
Postprodukční video bylo skutečně uloženo.|Post-processed video was saved.
Počet volání se zobrazí po ověřeném běhu.|Call count will appear after a verified run.
Přepínání skryté / viditelné kabeláže|Toggle hidden / visible wiring
Reference Studio → MiniMax H3 Image (Krea nepoužívá)|Reference Studio → MiniMax H3 Image (not used by Krea)
SAM maska vypočtena.|SAM mask computed.
SKRYTÁ|HIDDEN
SKRÝVÁNÍ · ověř|HIDING · verify
ZOBRAZENÁ|VISIBLE
Smazat výstupy|Delete outputs
Strop korekce (oči/prsty)|Correction ceiling (eyes/fingers)
Trvale odstranit všechny vygenerované výstupy BART včetně schválených klipů. Vyžaduje potvrzení.|Permanently delete all generated BART outputs including approved clips. Requires confirmation.
V rámci stabilizace sleduje oči, ústa, dlaně a prsty. Při ztrátě polohy zvláštní zásah vynechá.|Tracks eyes, mouth, palms and fingers during stabilization. Skips intervention if tracking is lost.
VYČISTIT BART|CLEAN BART
Vygenerované projekty jsou vyčištěny.|Generated projects have been cleaned.
Zapíná nebo vypíná všechny komety a světelné lišty u pracujících kostek napříč celým workflow.|Toggles all comets and light bars on active nodes across the workflow.
Zobrazení skutečných map L05|Display actual L05 maps
souborů|files
Úklid:|Cleanup:
Chybí ověřený kandidát.|Missing verified candidate.
Chybí výstupní uzel|Missing output node
Chybí České Prompt Studio.|Missing Czech Prompt Studio.
Denoise 1,0 · externí LoRA volitelně|Denoise 1.0 · external LoRA optional
Doporučené kroky|Recommended steps
FILM DOKONČEN|FILM COMPLETED
FL2VA použije Picture 1 pro nový záběr.|FL2VA will use Picture 1 for a new shot.
FL2VA použije Picture 1.|FL2VA will use Picture 1.
FL2VA: skutečný poslední snímek schváleného klipu.|FL2VA: actual last frame of approved clip.
H3 optimalizace paměti|H3 memory optimization
Jedna délka VYPNUTA: obnoveny individuální délky klipů v Prompt Studiu.|Uniform duration OFF: individual clip lengths restored in Prompt Studio.
Jednorázově vytvořit náhodný seed|Generate a one-time random seed
Kliknutím přepnout: pevný → +1 → −1 → náhodný|Click to cycle: fixed → +1 → −1 → random
Kliknutím zamkneš a zarovnáš délky všech klipů 1–30 v Prompt Studiu na aktuální délku z Directoru.|Click to lock and align all clips 1–30 in Prompt Studio to the current Director duration.
Klip schválen. Vyber model a parametry dalšího klipu, potom GENEROVAT.|Clip approved. Select model and parameters for the next clip, then GENERATE.
Klipy jsou schválené, export se nepodařilo zařadit.|Clips are approved, export could not be queued.
Kompozice řízena promptem, nikoli pevně garantována.|Composition guided by prompt, not strictly locked.
Latentní návaznost|Latent continuity
Lokální miniatura modelu|Local model thumbnail
MP4 není dostupné|MP4 unavailable
MiniMax Image · samostatná příprava Picture 1…|MiniMax Image · standalone Picture 1 preparation…
MiniMax Image: chybí dokončená reference|MiniMax Image: missing completed reference
MiniMax Image: generování selhalo nebo bylo přerušeno|MiniMax Image: generation failed or was interrupted
Model aktuálně editovaného klipu|Model of currently edited clip
Model není vybraný|No model selected
Nastavení klipu|Clip settings
Načíst poslední klip|Load last clip
Načíst z disku|Load from disk
Načítám modely z ComfyUI…|Loading models from ComfyUI…
Nejdřív vyber model pro aktivní kontext.|First select a model for the active context.
Nejdřív založ nový projekt nebo obnov existující stav.|First create a new project or restore existing state.
Nejprve načti stav projektu.|First load project state.
Nejprve vyber uložený obrázek|First select a saved image
Nelze načíst parametr|Cannot load parameter
Snímek nelze načíst. Ověř schválení klipu a aktivní projekt.|Cannot load frame. Verify clip approval and active project.
Snímek z vybraného klipu|Frame from selected clip
Ukládám ruční výřez na CPU…|Saving manual crop on CPU…
Ukládám změny…|Saving changes…
Uložení selhalo:|Save failed:
Ve scénáři zatím nejsou pojmenované postavy.|No named characters in script yet.
Vhodný kandidát|Suitable candidate
Vyznač obličej a vlasy z rohu do rohu. Výřez můžeš přesunout, zvětšit i opravit.|Mark face and hair corner to corner. You can move, resize and adjust the crop.
Vyžaduje kontrolu|Needs review
Výslovně povolit slabší referenci|Explicitly allow weaker reference
Výřez se neuložil:|Crop was not saved:
Zahodit kandidáta|Discard candidate
Změna byla uložena.|Change saved.
ruční|manual
CPU ANALÝZA PROBÍHÁ:|CPU ANALYSIS RUNNING:
Čeká na první schválený obličej|Waiting for first approved face
Čistá galerie projektu|Clean project gallery
Žádné slabé výřezy.|No weak crops.
Načíst|Load
Potvrdit výřez|Confirm crop
Uložit jako novou postavu|Save as new character
ŽIVÁ DIAGNOSTIKA LATENTU · X-RAY|LIVE LATENT DIAGNOSTICS · X-RAY
Čeká na skutečná data.|Waiting for live data.
Čtyři skutečné mapy jednoho kroku. Bílá = změněno, žlutá = kandidát, modrá/tyrkysová = dávka, zelená = pokles rezidua.|Four actual maps of one step. White = changed, yellow = candidate, blue/cyan = dose, green = residual drop.
ALR: maximální lokální koeficient dávky přes kanály, 0–100 %. Není to globální RMS.|ALR: maximum local dose coefficient across channels, 0–100%. Not global RMS.
Odchylka DETECT: tmavá 0 · modrá · žlutá · červená 16 τ a více. Pevná škála.|DETECT deviation: dark 0 · blue · yellow · red 16 τ or more. Fixed scale.
V Cinema Enhancements zapni Latentní korekci BART a X-RAY. V nastavení korekce vyber adaptivní ochranu během generování.|Enable BART Latent Correction and X-RAY in Cinema Enhancements. Select adaptive protection during generation in correction settings.
VERIFY: lokální pokles rezidua vůči predikci, 0–100 %. Zhoršení zobrazeno jako 0.|VERIFY: local residual drop vs prediction, 0–100%. Degradation shown as 0.
X-RAY Live · ovládá Cinema Enhancements|X-RAY Live · controlled by Cinema Enhancements
PROCESOR (CPU)|PROCESSOR (CPU)
OPERAČNÍ PAMĚŤ (RAM)|SYSTEM MEMORY (RAM)
GRAFIKA (GPU & VRAM)|GRAPHICS (GPU & VRAM)
Vytížení CPU|CPU Usage
Rychlost / vytížení jádra|Core speed / load
Využito RAM|RAM Used
Zbývá / Volno RAM|RAM Free
GPU Výkon|GPU Load
Využití disku|Disk Usage
teplota N/A|temp N/A
Čistím...|Cleaning...
Chyba při čištění|Cleanup error
OPTIMALIZACE VÝKONU A PAMĚTI|PERFORMANCE & MEMORY OPTIMIZATION
Optimalizace výkonu a paměti|Performance & memory optimization
BART ANATOMIE — PIXELY|BART ANATOMY — PIXELS
BART KOTVA REALITY — KLIPY 2–30|BART REALITY ANCHOR — CLIPS 2–30
Mikrolaser R22|Microlaser R22
Max RMS strop (R64)|Max RMS ceiling (R64)
Centrální ovládání motoru, náhledu, masek, Refineru, optimalizace a upscaleru. Parametry měň v jednotlivých studiích; fajfka = skutečně dokončeno.|Central control for engine, preview, masks, Refiner, optimization and upscaler. Adjust parameters in individual studios; checkmark = actually completed.
BART ENGINE UNIFIED: ZAPNUTO|BART ENGINE UNIFIED: ON
BART ENGINE UNIFIED: VYPNUTO|BART ENGINE UNIFIED: OFF
BART ENGINE UNIFIED: PROBÍHÁ|BART ENGINE UNIFIED: RUNNING
BART ENGINE UNIFIED: OVĚŘENÝ PRŮCHOD|BART ENGINE UNIFIED: VERIFIED PASS
BART ENGINE UNIFIED: CHYBA|BART ENGINE UNIFIED: ERROR
BART Anatomie: LDST + SG mikro-warp + 5f RGB medián|BART Anatomy: LDST + SG micro-warp + 5f RGB median
Temporal R64: GPU tlumič mikrovlnění + spektrální kotva|Temporal R64: GPU micro-ripple damper + spectral anchor
Zapne pouze živé mapy L05; korekci řídí BART Engine Unified.|Enables live L05 maps only; correction is controlled by BART Engine Unified.
NEDOSTUPNÉ|UNAVAILABLE
Refiner nepracuje|Refiner is not running
Refiner nepracuje.|Refiner is not running.
Probíhá Refiner sampling|Refiner sampling in progress
FINÁLNÍ ZDOKONALENÍ OBRAZU · REFINER|FINAL IMAGE REFINEMENT · REFINER
Finální zdokonalení obrazu · Refiner|Final image refinement · Refiner
L05 je součástí motoru UNIFIED. Mikrolaser R22 (TEST) se zapíná v Cinema Enhancements. Lokální síla a citlivost se automaticky přizpůsobují rozlišení; Full HD a vyšší zůstává beze změny. Časová maska je samostatný legacy režim po generování.|L05 is part of the UNIFIED engine. Microlaser R22 (TEST) is toggled in Cinema Enhancements. Local strength and sensitivity auto-adapt to resolution; Full HD and above remain unchanged. Temporal mask is a standalone legacy post-generation mode.
Tmavá: 0 % · modrá / zelená / žlutá / červená: rostoucí korekce; červená = maximum této sekvence. Skutečné procento je uvedeno níže.|Dark: 0% · blue / green / yellow / red: increasing correction; red = sequence maximum. Actual percentage is shown below.
Mapa latentní korekce|Latent correction map
Animovaný obrys|Animated outline
Stejný jako hlavní model|Same as main model
Načítám skutečné mapy korekce…|Loading actual correction maps…
Chybí obrazová data|Missing image data
Prázdný snímek|Empty frame
Neplatný obrázek|Invalid image
Přehled je maximum přes časové vrstvy vybraného kroku; počty XY nejsou počty všech voxelů. Mapy v souřadnicích latentu, nikoliv snímku videa. VERIFY měří pokles interní odchylky, ne kvalitu obrazu.|Overview is the max across temporal layers of the selected step; XY counts are not total voxel counts. Maps are in latent coordinates, not video frame pixels. VERIFY measures internal residual drop, not visual quality.
DETECT · teplota|DETECT · thermal
SCAN · skalpel|SCAN · scalpel
VERIFY · obnova|VERIFY · recovery
teplota|thermal
skalpel|scalpel
obnova|recovery
X-RAY · ČTYŘI MAPY|X-RAY · FOUR MAPS
X-RAY · čtyři mapy|X-RAY · four maps
Čtyři mapy|Four maps
ČEKÁM NA DATA H3|WAITING FOR H3 DATA
Spusť generování s adaptivní korekcí a X-RAY|Start generation with adaptive correction and X-RAY
Denoising krok|Denoising step
Skalpel: žlutá = kandidát, bílá = skutečně změněná oblast; tmavá = chráněná oblast.|Scalpel: yellow = candidate, white = actually modified area; dark = protected area.
Čekám na první mapu…|Waiting for first map…
GENEROVAT CELÝ FILM|GENERATE FULL FILM
SCHVÁLIT|APPROVE
ZAMÍTNOUT|REJECT
Exportovat film|Export film
EXPORTOVAT FILM|EXPORT FILM
Obnovit stav|Refresh status
OBNOVIT STAV|REFRESH STATUS
Regenerace / servis projektu|Regeneration / project service
Připraveno. Vyber projekt a model.|Ready. Select project and model.
VÝBĚR MODELU A PARAMETRY KLIPU|MODEL SELECTION & CLIP PARAMETERS
Typ modelu|Model type
Vyhledat|Search
Uložit pro tento model|Save for this model
Pevný seed|Fixed seed
Náhodný seed|Random seed
ROZLIŠENÍ VIDEA|VIDEO RESOLUTION
Rozlišení videa|Video resolution
Jedna délka|Uniform duration
Jedna délka • ON|Uniform duration • ON
H3 PAMĚŤ • VYPNUTO|H3 MEMORY • OFF
H3 PAMĚŤ • ZAPNUTO|H3 MEMORY • ON
ZASTAVIT PO AKTUÁLNÍ OPERACI|STOP AFTER CURRENT OPERATION
Aktivní|Active
Název modelu…|Model name…
Všechny modely|All models
Ostatní / GGUF|Other / GGUF
Šířka (px)|Width (px)
Výška (px)|Height (px)
Živý náhled|Live preview
Čeká na schválení|Awaiting approval
Schváleno|Approved
Časová maska (legacy)|Temporal mask (legacy)
Pohybová návaznost|Motion continuity
Přesný start FL2VA|Exact start FL2VA
Volná reference.|Free reference.
Použít profil|Apply profile
Uložený profil|Saved profile
Uložený profil modelu|Saved model profile
Uložit aktuální profil modelu|Save current model profile
Uložit sampler, scheduler, kroky, CFG a seed trvale pro tento model|Save sampler, scheduler, steps, CFG and seed permanently for this model
Smazat uložený profil|Delete saved profile
Smazat uložený profil tohoto modelu|Delete saved profile for this model
Tento model nemá uložený profil.|This model has no saved profile.
Přepínat režim seedu|Cycle seed mode
Vrátit historii od vybraného klipu|Revert history from selected clip
Vrátit schválenou historii od klipu|Revert approved history from clip
Obnovit stav již existujícího projektu, bez mazání dat|Refresh state of an existing project without deleting data
Regenerace odstraní schválení všech následujících klipů, nikoliv zdrojové objekty na disku.|Regeneration clears approval of all subsequent clips, not source objects on disk.
Rozměry musí být násobky 32, maximální plocha 1920 × 1088.|Dimensions must be multiples of 32, max area 1920 × 1088.
Priorita: uložený profil modelu → metadata modelu → ruční nastavení.|Priority: saved model profile → model metadata → manual settings.
Refiner lze měnit mezi klipy. Upscale/HDR jsou postprodukce mimo schválenou paměť.|Refiner can be changed between clips. Upscale/HDR are post-production outside approved memory.
Odlehčené řízení MiniMax H3 bez korekcí G06. Latentní korekce pracuje samostatně.|Lightweight MiniMax H3 control without G06 corrections. Latent correction runs independently.
PURE H3 · VLASTNÍ ŘÍZENÍ KLIPŮ · 24 FPS|PURE H3 · CUSTOM CLIP CONTROL · 24 FPS
Obličej a ruce · TEST|Face & hands · TEST
Stabilizace detailů · TEST|Detail stabilization · TEST
Zapni Stabilizaci detailů|Enable Detail stabilization
Vyžaduje BART Engine Unified|Requires BART Engine Unified
UNIFIED používá L05 místo časové masky|UNIFIED uses L05 instead of temporal mask
Vypnuto · žádný zásah do latentu návaznosti.|Off · no latent continuity intervention.
Zapnuto · pouze ověřený stejný model a VAE, bez střihu.|On · only verified same model and VAE, no cut.
Všechny klipy 1–30 v Prompt Studiu jsou zarovnané na tuto délku (rychlejší kompilace bez rekompilování). Kliknutím obnovíš individuální délky.|All clips 1–30 in Prompt Studio are aligned to this length (faster without recompiling). Click to restore individual lengths.
REF2VA: konec předchozího klipu se použije po jeho schválení.|REF2VA: end of previous clip will be used after approval.
REF2VA: nový záběr z projektové reference.|REF2VA: new shot from project reference.
REF2VA: obrazová reference i pohyb ze schváleného konce klipu.|REF2VA: image reference and motion from approved clip tail.
Nový záběr / střih · Picture 1 projektu|New shot / cut · project Picture 1
Picture 1 hotová · spouštím H3 Video…|Picture 1 ready · starting H3 Video…
Picture 1 · vyber obrázek|Picture 1 · select image
Probíhá generování|Generation in progress
Operace dokončena.|Operation completed.
Příprava filmu byla zastavena|Film preparation stopped
Projekt zatím není načten.|Project not loaded yet.
Projekt, scénář nebo Timeline se změnily.|Project, script, or Timeline changed.
Projekt není synchronizovaný – obnov stav a opakuj.|Project out of sync – refresh status and retry.
Scénář musí mít 1–30 očíslovaných scén oddělených ===.|Script must have 1–30 numbered scenes separated by ===.
Vyber model aktuálního klipu.|Select model for current clip.
Vyber platný model a nastav kroky, sampler a scheduler.|Select a valid model and set steps, sampler and scheduler.
Vybraný model není podporovaný nativním H3 loaderem.|Selected model is not supported by native H3 loader.
Žádný model neodpovídá filtru.|No model matches the filter.
Token kandidáta|Candidate token
Velikost neznámá|Size unknown
Ruční – zkontroluj kroky|Manual – check steps
metadata nedostupná|metadata unavailable
uložený profil chybí|no saved profile
uložený profil nalezen|saved profile found
má uložený profil|has saved profile
vlastní název / ověř původ|custom name / verify origin
nepodporovaný loader|unsupported loader
sleduj živý náhled.|watch live preview.
L05 vypnuta|L05 off
BART Kotva reality: Picture 1 + OKLab pro klipy 2–30|BART Reality Anchor: Picture 1 + OKLab for clips 2–30
`;
// Additional technical labels with Czech alternatives (keep established product names).
const extra=[['Model management','Správa modelů'],['LoRA management','Správa LoRA'],['Steps','Kroky'],['Weight dtype','Datový typ vah'],['Upscale model','Model zvětšení'],['Motion','Pohyb'],['Guider','Vedení'],['Decode','Dekódování'],['Sample','Generování'],['Save','Uložit'],['Check','Kontrola'],['Reference','Reference'],['MODEL','MODEL'],['CLIP_INDEX','INDEX KLIPU'],['CONTEXT_LATENT','KONTEXTOVÝ LATENT'],['LATENT_PREFIX','PREFIX LATENTU'],['PROMPT_EN','PROMPT EN'],['SCENE_CZ','SCÉNA CZ'],['SCENE_EN','SCÉNA EN'],['DIALOG_CZ','DIALOG CZ'],['model','model'],['vae','VAE'],['audio_vae','zvukové VAE'],['image','obraz'],['video','video'],['context_present','kontext dostupný'],['context_latent','kontextový latent'],['clip_index','index klipu'],['Picture 1','Picture 1'],['Picture 2','Picture 2'],['Picture 3','Picture 3'],['Picture 4','Picture 4']];
extra.push(...[['AI IMAGE UPSCALER','AI ZVĚTŠENÍ OBRAZU'],['H3 LATENT UPSCALER','H3 LATENTNÍ UPSCALER'],['RIFE MOTION','RIFE POHYB'],['HDR10 CINEMA','HDR10 CINEMA'],['MOTION CONTEXT','KONTEXT POHYBU'],['Model','Model'],['Video Budget','Rozpočet videa'],['Early Steps','Počáteční kroky'],['Early KV','Počáteční KV'],['Late Steps','Pozdní kroky'],['Late KV','Pozdní KV'],['Early Schedule','Počáteční plán'],['Token order','Pořadí tokenů'],['MLP Memory','Paměť MLP'],['Chunk rows','Řádky dávky'],['Preserve precision','Zachovat přesnost'],['Precision mode','Režim přesnosti'],['QKV streaming','Streamování QKV'],['Embedding memory','Paměť embeddingů'],['Kitchen V memory','Paměť Kitchen V'],['Attention backend','Backend pozornosti'],['CLIP Device','Zařízení CLIP'],['NOISE','ŠUM'],['SAMPLER','SAMPLER'],['SIGMAS','SIGMA HODNOTY'],['CONDITIONING','PODMÍNĚNÍ'],['Video VAE','Video VAE'],['Audio VAE','Zvukové VAE'],['fixed','pevný'],['randomize','náhodný'],['increment','zvyšovat'],['decrement','snižovat'],['native','nativní'],['custom','vlastní'],['auto','automaticky'],['manual','ručně'],['off','vypnuto'],['default','výchozí'],['none','žádný'],['Filename prefix','Prefix názvu'],['Compression quality (CRF)','Kvalita komprese (CRF)']]);
extra.push(['Přehrát','Přehrát'],['▶ Play','▶ Přehrát'],['■ Stop','■ Zastavit'],['↻ Loop','↻ Smyčka'],['✓ APPROVE','✓ SCHVÁLIT'],['✕ REJECT','✕ ZAMÍTNOUT'],['↻ Refresh status','↻ Obnovit stav'],['Enable external LoRA','Zapnout externí LoRA'],['Full clip','Celý klip'],['Last 56 frames','Posledních 56 snímků']);
extra.push(...[['From','Od'],['To','Do'],['Full film','Celý film'],['▶ PREPARE AND PLAY','▶ PŘIPRAVIT A PŘEHRÁT'],['↓ Save range MP4','↓ Uložit rozsah MP4'],['Waiting for approved clips.','Čeká na schválené klipy.'],['Pending clip preview','Náhled čekajícího klipu'],['Waiting for output.','Čeká na výstup.'],['Reference unavailable','Reference není dostupná'],['Generating clip…','Probíhá generování klipu…'],['Preparing MP4…','Připravuji MP4…'],['Film export completed.','Export filmu dokončen.'],['Last saved clip.','Poslední uložený klip.'],['Motion memory: 56 frames = 2.33 s. Clip settings are in Prompt Studio. Approve and reject only in Cinema Control Center.','Pohybová paměť: 56 snímků = 2,33 s. Nastavení klipů je v Prompt Studio. Schválení a zamítnutí pouze v Cinema Control Center.']]);
// BART UI V10 — Character Memory / studio headings. Original backend values stay untouched.
extra.push(...[
 ['Character Memory','CHARACTER MEMORY'],['Project','Projekt'],['Project name','Název projektu'],
 ['Refresh','Načíst'],['Scan approved clip','Skenovat schválený klip'],
 ['Detect characters (CPU)','Detekovat postavy (CPU)'],['Loading library…','Načítám knihovnu…'],
 ['Main character from Picture 1 (optional)','Hlavní postava z Picture 1 (volitelně)'],
 ['For example Eliška','Například Eliška'],
 ['Assign Picture 1 to an existing character','Přiřadit Picture 1 ke známé postavě'],
 ['Frame number','Číslo snímku'],['Show frame','Zobrazit snímek'],
 ['Select face','Vybrat obličej'],['Cancel selection','Zrušit výběr'],
 ['New crop','Nový výřez'],['Confirm crop','Potvrdit výřez'],
 ['Characters from script and approved identities','Postavy ze scénáře a schválené identity'],
 ['Candidates – suitable and to verify','Kandidáti – vhodné a k ověření'],
 ['Set aside: low quality / incomplete faces','Odložené: nízká kvalita / neúplné obličeje'],
 ['Your local database · identity only after confirmation · motion memory unchanged','Vlastní lokální databáze · identita pouze po potvrzení · pohybová paměť beze změny'],
 ['Choose the correct character…','Vyber správnou postavu…'],
 ['Assign another reference','Přiřadit další referenci'],
 ['Use as reference','Používat jako referenci'],
 ['Save name and description','Uložit jméno a popis'],
 ['No approved photo','Bez schválené fotografie · role ze scénáře'],
 ['Selection','Výběr'],['Width %','Šířka %'],['Height %','Výška %'],
 ['Native Cinema System','NATIVE CINEMA SYSTEM'],
 ['Process Control Center','PROCESS CONTROL CENTER'],
 ['Ready','Připraveno'],['Not available','Nedostupné'],['Running','Probíhá']
]);
const en=new Map(),cz=new Map();for(const line of raw.split('\n')){const i=line.indexOf('|');if(i<1)continue;const a=line.slice(0,i),b=line.slice(i+1);en.set(a,b);if(!cz.has(b))cz.set(b,a);}for(const [a,b] of extra){cz.set(a,b);en.set(b,a);}
en.set('Ochrana scény: — | střihy: —','Scene guard: — | cuts: —');cz.set('Scene guard: — | cuts: —','Ochrana scény: — | střihy: —');
// Names used by Comfy's native widgets. Only display labels are changed.
const native={enabled:['Zapnuto','Enabled'],triple_memory:['Trojitá paměť','Triple memory'],reference_source:['Zdroj reference','Reference source'],reference_file:['Soubor reference','Reference file'],reference_policy:['Ochrana reference','Reference protection'],color_strength:['Síla barev','Color strength'],detail_strength:['Síla detailů','Detail strength'],spatial_strength:['Prostorová síla','Spatial strength'],tail_boost:['Zesílení konce','Tail boost'],reference_max_edge:['Max. hrana reference','Reference max edge'],debug_log:['Diagnostický log','Debug log'],project_id:['Projekt','Project'],persistent_memory:['Trvalá paměť','Persistent memory'],memory_mix:['Míchání paměti','Memory mix'],protect_latent_slices:['Chránit latentní vrstvy','Protect latent slices'],temporal_smoothing:['Časové vyhlazení','Temporal smoothing'],optimization_enabled:['Optimalizace','Optimization'],optimization_strength:['Síla optimalizace','Optimization strength'],ram_cleanup:['Čištění RAM','RAM cleanup'],vram_cleanup:['Čištění VRAM','VRAM cleanup'],context_mode:['Režim kontextu','Context mode'],context_clip:['Zdrojový klip','Context clip'],latent_prefix:['Prefix latentů','Latent prefix'],clip_index:['Index klipu','Clip index'],scene_script:['Scénář','Scene script'],dialogue_script:['Dialogy','Dialogue script'],translate_mode:['Režim překladu','Translation mode'],disk_letter:['Disk','Drive'],settings:['Nastavení','Settings']};
cz.set('▶ GENERATE CLIP BY CLIP','▶ GENEROVAT PO KLIPECH');en.set('▶ GENEROVAT PO KLIPECH','▶ GENERATE CLIP BY CLIP');
const enLower=new Map(),czLower=new Map();
for(const [k,v] of en)enLower.set(k.toLowerCase(),v);
for(const [k,v] of cz)czLower.set(k.toLowerCase(),v);

function lookupOne(t,lang){
  const table=lang==='en'?en:cz;
  let v=table.get(t);
  if(v!==undefined)return v;
  const low=lang==='en'?enLower:czLower;
  v=low.get(t.toLowerCase());
  if(v!==undefined){
    if(t===t.toUpperCase()&&t!==t.toLowerCase())return v.toUpperCase();
    return v;
  }
  return undefined;
}

function translateCore(t,lang){
  if(!t)return t;
  if(t.includes('\n')){
    const lines=t.split('\n');
    let any=false;
    const out=lines.map(line=>{
      const tr=translateCore(line.trim(),lang);
      if(tr!==line.trim())any=true;
      return line.trim()?line.replace(line.trim(),tr):line;
    });
    if(any)return out.join('\n');
  }
  if(/\.(safetensors|gguf|pth|pt|ckpt|png|jpe?g|webp|mp4|mkv|mov|wav|flac)$/i.test(t))return t;
  const direct=lookupOne(t,lang);
  if(direct!==undefined)return direct;

  // Normalize double spaces for lookup (e.g. "▤ CELÝ SCÉNÁŘ • 1–30  ▸")
  const norm=t.replace(/\s{2,}/g,' ');
  if(norm!==t){
    const dn=lookupOne(norm,lang);
    if(dn!==undefined)return dn;
  }

  // Strip ANY leading emoji/symbol prefix (Unicode non-letter/non-digit) and translate body
  const pm=t.match(/^([^\p{L}\p{N}]+)(.+)$/u);
  if(pm){
    const body=translateCore(pm[2].trim(),lang);
    if(body!==pm[2].trim())return pm[1]+body;
  }

  // Strip trailing arrow/symbol suffix (e.g. "  ▸" or " ▾")
  const sm=t.match(/^(.+?)(\s*[▸▾►▼]+)$/);
  if(sm){
    const head=translateCore(sm[1].trim(),lang);
    if(head!==sm[1].trim())return head+sm[2];
  }

  if(lang==='en'){
    const patterns=[
      [/^(\d+) schválených klipů · vyber rozsah\.$/,'$1 approved clips · select range.'],
      [/^Klip (\d+) čeká na schválení\.$/,'Clip $1 awaiting approval.'],
      [/^Schváleno (\d+)\/(\d+)\.$/,'Approved $1/$2.'],
      [/^▶ GENEROVAT KLIP (\d+)$/,'▶ GENERATE CLIP $1'],
      [/^KLIP (\d+)\s*\/\s*(\d+)$/,'CLIP $1 / $2'],
      [/^KLIP (\d+)/,'CLIP $1'],
      [/^Klip (\d+) · zdroj Picture 1$/,'Clip $1 · source Picture 1'],
      [/^Klip (\d+)/,'Clip $1'],
      [/^DIALOGY • KLIP (\d+) • VÍCE MLUVČÍCH$/,'DIALOGUES • CLIP $1 • MULTI-SPEAKER'],
      [/^(\d+) modelů$/,'$1 models'],
      [/^Práh skrytí:\s*(\d+)\s*%$/,'Hide threshold: $1 %'],
      [/^AUTO • generuje se klip /,'AUTO • generating clip '],
      [/^AUTO • latent (\d+) → klip (\d+)/,'AUTO • latent $1 → clip $2'],
      [/^EDITACE KLIPU /,'EDIT CLIP '],
      [/^Číslo klipu nastaveno: /,'Clip number set: '],
      [/^Volné:\s*/,'Free: '],
      [/^Použito:\s*/,'Used: '],
      [/^Využito:\s*/,'Used: '],
      [/^Využito\s+/,'Used '],
      [/^Volno:\s*/,'Free: '],
      [/^Volno\s+/,'Free '],
      [/^Celkem\s+/,'Total '],
      [/^([\d.]+\s*GB)\s+celkem$/,'$1 total'],
      [/^(\d+)%\s+volno$/,'$1% free'],
      [/^GPU Výkon(\s*•.*)?$/,'GPU Load$1'],
      [/teplota N\/A/g,'temp N/A'],
      [/^BART ENGINE UNIFIED:\s*(.+)$/,'BART ENGINE UNIFIED: $1'],
      [/^Klip (\d+) · volání (\d+) · zásahy L05 (\d+) · zamítnuto (\d+)$/,'Clip $1 · calls $2 · L05 hits $3 · rejected $4'],
      [/^Maska snímku (\d+) \/ (\d+)$/,'Frame mask $1 / $2'],
      [/^Latentní pozice (\d+) \/ (\d+) \(nikoli video snímek\)$/,'Latent position $1 / $2 (not video frame)'],
      [/^Zasaženo ([\d.]+) % · průměrná váha ([\d.]+) % · maximum ([\d.]+) % \(červená\)$/,'Affected $1% · mean weight $2% · peak $3% (red)'],
      [/^(\d+) změněných · (\d+) kandidátů \(XY\)$/,'$1 modified · $2 candidates (XY)'],
      [/^Celý klip · (\d+) vrstev · (\d+) × (\d+) · maximum XY$/,'Full clip · $1 layers · $2 × $3 · max XY'],
      [/^LIVE · klip (\d+) · práh ([\d.]+) · RMS (.+)$/,'LIVE · clip $1 · threshold $2 · RMS $3'],
      [/^(HOTOVO|PŘERUŠENO) · klip (\d+) · (\d+)\/(\d+) korekcí · přenos ([\d.]+) s$/,'$1 · clip $2 · $3/$4 corrections · transfer $5 s'],
      [/^Nejnovější krok (\d+) · poslední korekce (.+)$/,'Latest step $1 · last correction $2'],
      [/^Nahrávám… /,'Uploading… '],
      [/^Nahrání selhalo: /,'Upload failed: '],
      [/^Spuštění selhalo: /,'Start failed: '],
      [/^Spojení selhalo: /,'Join failed: '],
      [/^Generování selhalo: /,'Generation failed: '],
      [/^Zpracování selhalo: /,'Processing failed: '],
      [/^Seznam souborů nedostupný: /,'File list unavailable: '],
      [/^(\d+) klipů · (\d+) vybráno/,'$1 clips · $2 selected'],
      [/^Zvýšit: /,'Increase: '],
      [/^Snížit: /,'Decrease: '],
      [/^Posuvník: /,'Slider: '],
      [/^Poslouchám \(/,'Listening ('],
      [/^Uloženo: /,'Saved: '],
      [/^Cíl: /,'Target: '],
      [/^Diktování: /,'Dictation: '],
      [/^Rozpoznávám: /,'Recognizing: '],
      [/^Režim seedu: /,'Seed mode: '],
      [/^Fotografie ve frontě · /,'Photo queued · '],
      [/^BEZ ZÁSAHU · (\d+) kandidátů$/,'NO INTERVENTION · $1 candidates'],
      [/ • probíhá$/,' • running'],
      [/ snímků \(plán\)$/,' frames (planned)'],
      [/ snímků$/,' frames'],
      [/ \(plán\)$/,' (planned)']
    ];
    for(const [r,x] of patterns){
      if(r.test(t))return t.replace(r,x);
    }
  }

  // Compound strings separated by ' · ', ' • ', or ' | '
  for(const sep of [' · ',' • ',' | ']){
    if(t.includes(sep)){
      const parts=t.split(sep);
      let any=false;
      const out=parts.map(p=>{
        const tr=translateCore(p.trim(),lang);
        if(tr!==p.trim())any=true;
        return tr;
      });
      if(any)return out.join(sep);
    }
  }

  return t;
}

function translate(s,lang){
  if(typeof s!=='string')return s;
  const t=s.trim();
  if(!t)return s;
  const v=translateCore(t,lang);
  return v===t?s:s.replace(t,v);
}
if(typeof window!=='undefined')window.__bartTranslate=translate;
function install(node,root){if(!root||root._bartLang)return;root._bartLang=true;const scope=root.shadowRoot??root;node.properties??={};let lang=node.properties.bart_ui_language==='en'?'en':'cz';const seen=new WeakMap(),attrs=new WeakMap(),pinBase=new WeakMap();let busy=false,scheduled=false,disposed=false;
 const bar=document.createElement('span');bar.dataset.bartLanguage='1';bar.style.cssText='display:flex;align-items:center;gap:3px;flex:none;margin-left:auto;font:700 11px system-ui;';const make=(code,label)=>{const b=document.createElement('button');b.type='button';b.textContent=label;b.style.cssText='border:1px solid #46516d;border-radius:4px;padding:4px 6px;background:#202639;color:#b9c5ff;cursor:pointer;font:700 11px system-ui;';b.onclick=e=>{e.stopPropagation();lang=code;node.properties??={};node.properties.bart_ui_language=lang;try{localStorage.setItem('bart_ui_language_global',lang);}catch{}window.dispatchEvent(new CustomEvent('bart-language-change',{detail:{lang,nodeId:node.id}}));refresh(true);node.graph?.change?.();};bar.append(b);return b;};const cb=make('cz','CZ'),eb=make('en','English');const head=scope.querySelector('header');if(head){const logo=head.querySelector('img');if(logo)logo.before(bar);else head.append(bar);}else{const line=document.createElement('div');line.dataset.bartLanguage='1';line.style.cssText='display:flex;justify-content:flex-end;align-items:center;gap:6px;flex:none;';line.append(bar);scope.prepend(line);}
 function allowed(e){return e&&!e.closest?.('style,script,textarea,[contenteditable=true],[data-bart-language]');}
 function refresh(force=false){if(disposed||busy)return;busy=true;try{const next=node.properties?.bart_ui_language==='en'?'en':'cz';lang=next;scope.__bartLangCode=lang;for(const [b,on] of [[cb,lang==='cz'],[eb,lang==='en']]){b.style.borderColor=on?'#818cf8':'#46516d';b.style.background=on?'#494477':'#202639';b.setAttribute('aria-pressed',String(on));}
 const walker=document.createTreeWalker(scope,NodeFilter.SHOW_TEXT);let x;while(x=walker.nextNode()){const e=x.parentElement;if(!allowed(e))continue;const s=x.data,old=seen.get(x);const base=old&&s===old.shown?old.base:s;const v=translate(base,lang);if(v!==s){if(e.tagName==='OPTION'&&!e.hasAttribute('value'))e.value=e.value;x.data=v;}seen.set(x,{base,shown:v});if(e&&e.childNodes.length===1){e.__bartLangBase=base;e.__bartLangShown=v;}}
 for(const e of scope.querySelectorAll('[title],[aria-label],[placeholder]')){if(!allowed(e)&&e.tagName!=='TEXTAREA')continue;let map=attrs.get(e);if(!map){map={};attrs.set(e,map);}for(const a of ['title','aria-label','placeholder']){if(!e.hasAttribute(a))continue;const s=e.getAttribute(a),old=map[a],base=old&&s===old.shown?old.base:s,v=translate(base,lang);if(v!==s)e.setAttribute(a,v);map[a]={base,shown:v};}}
 let changed=false;for(const p of [...(node.inputs??[]),...(node.outputs??[])]){try{if(!pinBase.has(p))pinBase.set(p,p.name??p.label);const base=pinBase.get(p),v=native[p.name]?.[lang==='cz'?0:1]??translate(base,lang);if(p.label!==v){p.label=v;changed=true;}}catch{}}
 for(const w of node.widgets??[]){try{if(native[w.name])w.label=native[w.name][lang==='cz'?0:1];}catch{}}
 if(force||changed){try{node.setDirtyCanvas?.(true,true);node.graph?.setDirtyCanvas?.(true,true);}catch{}}
 }finally{busy=false;obs.takeRecords();}}
 const obs=new MutationObserver(()=>{if(scheduled||disposed||busy)return;scheduled=true;queueMicrotask(()=>{scheduled=false;if(!disposed&&!document.hidden)refresh();});});obs.observe(scope,{subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:['title','aria-label','placeholder']});refresh(true);
 const timer=null;const onGlobalLang=ev=>{const next=ev?.detail?.lang;if(next==='cz'||next==='en'){node.properties??={};if(node.properties.bart_ui_language!==next){node.properties.bart_ui_language=next;refresh(true);}}};window.addEventListener('bart-language-change',onGlobalLang);const old=node.onRemoved;node.onRemoved=function(){disposed=true;clearInterval(timer);obs.disconnect();window.removeEventListener('bart-language-change',onGlobalLang);return old?.apply(this,arguments);};}

export function installLanguage(node,root){try{install(node,root);}catch(e){console.warn("[BART language]",e);}try{brandBartPanel(node,root);}catch(e){console.warn("[BART branding]",e);}}
