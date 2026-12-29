# H3 Director Console BART v0.2.2 – PRECISION CONTROLS

Nahraďte celou původní složku ComfyUI_BART_H3_Director v custom_nodes tímto balíčkem, restartujte ComfyUI, Ctrl+F5 a ponechte stávající JSON z v0.2.1. Staré workflow a ZIP 0.1.3 si ponechte jako zálohu; 0.2.0 je určena pro nový JSON.

Jeden nativní podgraf obsahuje 13 skutečných uzlů: Model Manager, Sigma Shift, CLIP, Video/Audio VAE, Noise, Sampler, Scheduler, ResolutionSelector, délku a přepočet na snímky, H3MemoryOptimization a H3SparseAttentionAdvanced. Grafické UI ovládá vnitřní uzly. Při vypnutí mají oba optimalizátory režim Bypass. LoRA, Quality MASTER, generátor referencí, Refiner, Upscaler a náhled zůstávají venku. Velikost reference se nastavuje z panelu, ale patří k vnějšímu uzlu ReferenceToVideo. FPS zůstává 24. GGUF pouze katalog.

Dva vstupy vracejí model po LoRA a po Quality MASTER. Na hlavní ploše proto kabely vizuálně tvoří návraty; po rozbalení grafu nejsou cyklem závislostí. Bylo ověřeno statické zapojení a syntaxe, nikoli reálné vykonání v ComfyUI. Pokud se vlastní grafika nezobrazí, otevřete podgraf a ověřte vnitřní uzly; v případě chyby použijte záložní verzi 0.1.3 a pošlete výpis konzole. Nejde o samostatný Python uzel bez závislostí: vyžaduje stejné uzly jako původní workflow a verzi ComfyUI podporující podgrafy.

Oprava 0.2.1: vyhledání interních uzlů podle typu při přečíslování ID; u VAE podle role. Čistý JSON odstraňuje nepoužívanou duplicitní definici optimalizace.

Oprava 0.2.2: všechna dostupná číselná pole mají šipky nahoru/dolů, přímé zadání a klávesové šipky. Posuvníky používají jemný rozsah šablony; hodnoty mimo tento rozsah lze zadat číslem v mezích uzlu. Používá se skutečný krok step2 nebo legacy step/10. Nastavení a zapojení workflow zůstávají beze změny.
