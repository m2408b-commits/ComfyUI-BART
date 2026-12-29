BART H3 Reference Lock PRO v0.4 – QUALITY MASTER / LONG30
======================================================
Experimentální ComfyUI custom node. Autor návrhu: ChatGPT, pro BART CINEMA.
Logo a barvy převzaté z uživatelem poskytnutého balíčku BART v1.4.

INSTALACE
1. Ukončete ComfyUI. Zálohujte a ODSTRAŇTE starou složku
   ComfyUI_H3_Adaptive_Reference_Lock z custom_nodes (zálohu mimo custom_nodes).
2. Rozbalte novou složku ze ZIPu přímo do custom_nodes.
3. Původní samostatný ComfyUI-BART v1.4 ponechte.
4. Restartujte ComfyUI, obnovte prohlížeč Ctrl+F5.
5. Vyhledejte BART H3 Reference Lock PRO v0.4 • Quality MASTER.
   Nové interní ID: BartH3QualityMaster. Staré dvě kostky zůstávají kompatibilní,
   ale v0.4 se do staršího workflow nepřepne automaticky.

ZAPOJENÍ
Model po LoRA/sigma shift (případně za BART Live Preview) -> model.
H3 VIDEO VAE -> vae. Originální fotografie -> image nebo reference_file.
MODEL výstup -> BasicGuider a případně BasicScheduler hlavního sampleru.
clip_index -> společné číslování workflow (1–30). Kostku nevkládat do upscaleru.
Samostatný sampler není nutný. Zachovejte nativní H3 Motion Context load/save,
masky, AV latent a návaznost na předchozí klip; tato kostka je nenahrazuje.

VÝCHOZÍ QUALITY MASTER
- enabled=true; triple_memory=true; persistent_memory=true; memory_mix=0.25
- color_strength=0.06; detail_strength=0.18; spatial_strength=0.00
- tail_boost=0.45; reference_max_edge=768; protect_latent_slices=6
- temporal_smoothing=true; optimization_enabled=false
- optimization_strength=35; ram_cleanup=true; vram_cleanup=true (neaktivní při OFF)
- debug_log=true; project_id=Film_01

KOREKCE
4 nominální body sigma plánu: 25,50,75,100 %. Jde o zásah do predikce x0
po CFG, nikoli do samotných vah H3. Body mají různé váhy barev/statistik,
textur a volitelné prostorové reference. 100 % značí poslední nominální
vyhodnocení modelu, nikoli export videa. Některé samplery body nemusí vyhodnotit;
UI je pak označí jako neúplné. Při nevhodném AV formátu se korekce přeskočí.
Korekce se provádí po jednom latentním časovém řezu a pouze nad obrazovou částí.
Do zvukové části se nezapisuje. Chráněné úvodní řezy u klipů 2–30 se nemění.
Při spatial_strength=0 (doporučeno) se nepřimíchává prostorová mapa originálu.
Korekce mění obrazovou predikci a může zhoršit výsledek; není to bezztrátový filtr.
Poměr frekvenční energie není metrika ostrosti, identity ani skutečné kvality.

TRIPLE MEMORY
MASTER: neměnný referenční latent z H3 VAE, CPU cache podle obrázku a VAE.
QUALITY: z až 3 snímků finálního latentu a minulého kandidáta se vybírá latent
s nejbližšími statistikami k MASTER. Kandidát může být odmítnut. Jde o heuristiku,
nikoli automatické rozpoznání vizuálně nejlepšího snímku.
MOTION: posledních až 6 skutečných latentních časových řezů finálního výstupu
předchozího úspěšně vzorkovaného klipu. Zachová se dtype; pro korekci se použijí
jen statistiky. Tato pomocná paměť NENÍ plnohodnotným H3 motion conditioningem.
Paměti QUALITY a MOTION mají omezený a podobností řízený vliv; MASTER se nemění.
Uložená data patří k poslednímu dokončenému vzorkování (ne nutně dokončenému MP4).
Ukládá se pouze poslední checkpoint na daný projekt/uzel/referenci (ne 30 celých
klipů). Složka output/bart_quality_memory. Ukládání atomické, načítání weights_only.
Při vypnuté persistent_memory se použije omezená CPU RAM cache (max 4 projekty).
Při klipu 1 se předchozí pomocná paměť nepoužije. Klip N načte pouze checkpoint
N-1. Při skoku nebo chybějícím checkpointu se pokračuje pouze s MASTER.
Pro nový film nebo po změně modelu/VAE použijte jiné project_id. Klíč zahrnuje
ID uzlu a hash referenční fotografie, ne hash vah modelu. Rerender staršího klipu
bez bezprostředního předchůdce používá MASTER; po úspěchu přepíše checkpoint.
ComfyUI cache může přeskočit totožný prompt; pro A/B test vynucujte nový běh.

MEMORY OPTIMIZATION
Je výchozím nastavením OFF. Není zapnuto žádné spekulativní vzorkování,
kvantizace, redukce kontextu, přeskakování kroků ani unload H3 modelu.
Po korekcích a na konci sampleru volitelně gc.collect a torch.cuda.empty_cache
podle tlaku na paměť. Síla mění práh tlaku, nikoliv latent. GPU údaje jsou
celková obsazenost zařízení, pokles cache je změna rezervované PyTorch paměti,
nikoliv záruka uvolnění aktivní VRAM. RAM monitoring vyžaduje volitelný psutil,
obvykle již instalovaný ComfyUI; jinak je údaj nedostupný. Čištění může zpomalit.
Bez dodatečné změny přesnosti nebo zkrácení kontextu. Ani v tomto režimu není
zaručeno, že 12/16 GB VRAM stačí. Vlastní korekce potřebuje kopii packed x0 a malé
pomocné tensory. Při OOM se render nezachraňuje potichu změnou kvality.

TESTY A OMEZENÍ
Ověřeno na CPU s PyTorch 2.10: 30 simulovaných klipů, 120 pulzů, audio bitově
stejné, chráněné řezy beze změny, čtení/zápis checkpointu, blokování odlehlé
paměti, vypnuté čištění, syntaktická kontrola Pythonu a JS.
Testy starších uzlů také prošly. GPU, skutečný ComfyUI frontend a skutečná
vizuální kvalita H3 zatím NEOVĚŘENY. Testy nejsou důkazem pětiminutové stability.
Doporučení: stejné nastavení a seed; 1–3 krátké klipy A/B: bez ochrany, s ochranou
bez Triple, s Triple. Až potom dlouhá série. Optimalizaci nejprve nechte OFF.
