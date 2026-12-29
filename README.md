# BART CINEMA UI TYPOGRAPHY V13

BART CINEMA • UI TYPOGRAPHY V13 | 11.12.2026

VÝCHOZÍ VERZE: FUNKČNÍ BART CINEMA UI FRAME V12

Změna V13 je pouze typografická:
- Předloha: velký nápis Czech Prompt Studio v původním Prompt Studio V3,
  font Inter/Segoe UI/sans-serif, 25 px, váha 850, barva #dce4ff.
- Všechna BART studia mimo H3 Director mají jeden jednotný velký název
  vlevo v barevné 62px hlavičce. Nadpis je ve stylu běžných názvů, ne CAPS.
- V Prompt Studio byla odstraněna duplicita: malý nadpis vlevo a
  původní velký vpravo. Velký původní text je nyní vlevo.
- Při úzké šířce se dvouřádkový název zalomí, aniž by se změnila
  jeho 25px velikost. Dlouhé názvy mohou být při velmi úzké kostce oříznuty.
- H3 Director Console, CZ/English, horní BART podpis a verze zachovány.
- Nemění se pevná patička, posuvný prostřední panel ani dynamické rozměry
  DOM widgetů V12. Nedotčené jsou Python, propojovací kabely a JSON scénář.

INSTALACE:
1. Ukončit ComfyUI. Zálohovat starou složku ComfyUI-BART mimo custom_nodes.
2. Rozbalit jedinou složku ComfyUI-BART z ZIPu do custom_nodes.
3. Nenechat vedle sebe žádné staré kopie se stejnou sadou BART uzlů.
4. Restartovat ComfyUI a v prohlížeči Ctrl+Shift+R; zobrazí se
   'BART UI CORE V13 NAČTEN'. Testovat zpočátku v Nodes 1.0.

POZN.: Testy probíhají v izolovaném Chromium, ne na lokální instalaci ComfyUI.
