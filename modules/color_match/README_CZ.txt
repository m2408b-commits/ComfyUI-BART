Adaptive Video Color Match 𝘽𝘼𝙍𝙏 v0.1
======================================
Instalace: rozbal složku ComfyUI-BART-ColorMatch do ComfyUI/custom_nodes.
Restartuj ComfyUI a obnov stránku Ctrl+F5. Žádné nové modely ani pip balíčky.
Vyhledej Adaptive Video Color Match. Původní KJNodes neodinstalovávej.
Zapojení: image_ref = úvodní fotka; image_target = snímky po ořezu švu;
image = výstup do ImageSharpen nebo přímo do CreateVideo. Zvuk vede mimo uzel.

Výchozí Adaptive Cinema: strength 0.35, temporal_stability 0.85,
scene_sensitivity 0.75, preserve_lighting ON, anti_flicker ON, scene_guard ON,
optimize_memory OFF, chunk_size 4, fallback_on_error ON.
Vyšší scene_sensitivity znamená konzervativnější korekci při odlišných barvách.
Reference Lock: vyšší vliv reference, stále respektuje ochranu scény.
Natural: slabší reference. Temporal Only: pouze malé krátké chroma výkyvy.
Enabled OFF nebo strength 0: identický vstupní tensor.

Algoritmus: vzorkované globální RGB/chroma statistiky, heuristický odhad střihů,
časové vyhlazení parametrů (nikoliv pixelů), ochrana jasu a limit gamut shiftu.
Nejde o sémantické rozpoznávání vody či prostředí. Není záruka rozpoznání každé změny.
Neopravuje rozmazání a nedoplňuje detaily. Bez spatial resampling výstupu.
Optimize_memory ON přesune pomocné výpočty na CPU a zpracovává 1 snímek najednou;
vstup i kompletní výstup IMAGE nadále existují. Na CUDA může být potřeba paměť
pro celý výstup; žádné čištění aktivních modelů ani latentů. OFF zachová zařízení
vstupu; CPU IMAGE se zpracovává na CPU. Výpočty float32, výstup dtype jako vstup.
Fallback při neplatných hodnotách nebo CUDA OOM předá originál a varuje; neřeší
všechny možné systémové chyby a nepohlcuje přerušení generování.
Live: analýza a korekce; údaje o ochraně jsou podíl snímků se slabou referenční
vahou, nikoliv skóre kvality. V0.1 nemá persistentní paměť mezi klipy.

Test: python test_engine.py ze složky uzlu. Testy na syntetických CPU tensorech.
Reálné video, GPU, a frontend ComfyUI nebyly spuštěny v testovacím prostředí.
