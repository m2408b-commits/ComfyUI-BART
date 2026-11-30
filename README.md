# ComfyUI-BART (𝘽𝘼𝙍𝙏)

![BART Logo](assets/bart_logo.svg)

Sada vlastních uzlů pro ComfyUI navržená pro moderní rozhraní (**Nodes 2.0** i klasické plátno).

## Obsažené uzly

### Monitor (`𝘽𝘼𝙍𝙏/Monitor`)
- **GPU & VRAM Monitor 𝘽𝘼𝙍𝙏** – Živý segmentový měřák využití VRAM (GB + %), teploty GPU, výkonu jádra GPU (%) a tlačítko pro okamžité vyčištění VRAM na jedno kliknutí.
- **RAM Monitor 𝘽𝘼𝙍𝙏** – Živý segmentový měřák využití i zbývající volné operační paměti RAM (GB + %) a tlačítko pro okamžité vyčištění RAM na jedno kliknutí.
- **Komplet Systém Monitor 𝘽𝘼𝙍𝙏** – Jedna přehledná kostka pro CPU (vytížení %, frekvence GHz, teplota °C), RAM (využité i zbývající GB a %), GPU & VRAM (využití, výkon %, teplota °C), zvolený disk (výchozí `C:`, využité/volné/celkové GB a %) a tlačítka pro vyčištění VRAM, RAM i obojího najednou.

### Preview (`𝘽𝘼𝙍𝙏/Preview`)
- **Live Video Preview 𝘽𝘼𝙍𝙏** – Studiový živý náhled videa s podporou `taeh3.safetensors`, volitelným vstupem `vae` (LTX TAEHV i plný VAE decode) a volitelným `audio_vae` (živý zvuk u audio+video modelů jako MiniMax H3). Obsahuje skryté nastavení pod tlačítkem `⚙`, ovládání přehrávání a živý výpočet procent a odhadovaného času dokončení (ETA).

## Instalace

1. Rozbalte složku `ComfyUI-BART` do `ComfyUI/custom_nodes/`.
2. Restartujte ComfyUI a v prohlížeči stiskněte `Ctrl + F5`.
