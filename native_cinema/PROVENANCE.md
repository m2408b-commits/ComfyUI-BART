# Provenance
- `core.py`, `test_core.py`, `LICENSE-DRAFT.txt`: previous BART Native Core 0.1 supplied in this conversation. The artifact schema was generalized to support the new adapter while retaining the original tests.
- `engine.py`, `__init__.py`, `test_engine.py`, `web/native_cinema.js`, workflow JSONs and the preflight script: independently written for BART V3; no Extender source included or imported. Public ComfyUI node IDs and interfaces are used as runtime dependencies.
- `web/assets/bart_logo.svg`: original artwork extracted unchanged from the supplied BART V2.1 archive. Rights holder must confirm its redistribution terms before public release.
- Public API reference: https://docs.comfy.org/tutorials/video/minimax/minimax-h3 ; https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py ; https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_video.py ; https://github.com/Comfy-Org/docs/blob/main/custom-nodes/backend/expansion.mdx .
- No license is asserted over ComfyUI, MiniMax model weights or other third-party components. The license draft is not final legal advice or a finalized grant.

- `integrated.py`, `test_integrated.py`, `web/integrated_ui.js`: BART V3 integration using public native node interfaces and the existing BART prompt compiler. No Extender import or bundled Extender module. The legacy BART studios are retained from BART V2.1, with Extender bridge/control removed; their complete historical provenance has not been independently audited.
