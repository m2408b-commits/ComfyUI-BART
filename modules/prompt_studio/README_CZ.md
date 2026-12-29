# Czech Prompt Studio BART v0.2.2 – Field Fix

1. Vypni ComfyUI. Zálohuj původní složku ComfyUI_BART_Czech_Prompt_Studio a nahraď ji touto složkou.
2. Restartuj ComfyUI a obnov stránku Ctrl+F5. Ponech AlekPet GoogleTranslateTextNode nainstalovaný.
3. Načti dosavadní workflow. Staré hodnoty Ollama se zkusí přesunout podle původního formátu; při již poškozeném uložení lze obnovit rozpoznané hlavičky, nikoliv přepsaný scénář. Záložní opravený JSON obsahuje neutrální ukázky scén 1–4 a prázdné další pozice.
4. Header mode = auto, use_actual_context = zapnuto. Horní start_definition a continuation_definition jsou hlavičky; scene_script a dialogue_script obsahují celé číslované bloky.
5. Ve spodním editoru je výchozí režim Celý scénář. Vlož text ve formátu 1: Popis scény, na vlastním řádku ===, potom 2: ... . Dialogy jsou volitelné. Pro jednotlivou scénu přepni na Jeden klip. Generovaný klip řídí Quality MASTER, nikoli výběr editované scény.
6. Pokud se hodnoty při načtení stále posouvají, použij opravený JSON, případně odstraň jen Studio a vlož čerstvý uzel, připoj číslo klipu, kontextový latent a PROMPT_EN.

Testy: Python unittest test_studio.py; Node test_migration.mjs; syntaktické kontroly JS. Reálný ComfyUI frontend a online překlad nebyly testovány. Žádné změny algoritmu Quality MASTER ani Color Match.
