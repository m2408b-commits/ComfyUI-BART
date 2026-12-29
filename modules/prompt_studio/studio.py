"""Standalone Czech film-script translator. No GPU or external Python dependencies."""
import functools
import re
import time
import logging

DEFAULT_SCRIPT = '\n===\n'.join(f'{i}:' for i in range(1, 31))
START = ('subject_definitions:\n<Subject 1> {POPIS} Reference to <Picture 1> for facial identity and consistency.\n\n'
         'integrated_multimodal_description: Live-action, cinematic, ONE SINGLE CONTINUOUS TAKE, NO CUTS. All subjects are appropriately clothed for the setting.')
CONTINUE = START.replace('NO CUTS.', 'NO CUTS, seamless continuation.')


# Accept numbered scenes copied from ordinary text editors; never silently drop a block.
HEADER = re.compile(r'^[ \t]*(?:(?:prompt|klip|scéna|scena|dialog)(?:[ \t]+(?:číslo|cislo|no\.?))?[ \t]+)?(\d{1,2})[ \t]*[.:)][ \t]?(.*)$', re.I)
DIVIDER = re.compile(r'^[ \t]*={3,}[ \t]*$')


def parse_script(text, field="Scénář"):
    if len(text) > 160000:
        raise ValueError(f'{field}: text je příliš dlouhý.')
    text = text.replace('\r\n', '\n').replace('\r', '\n').lstrip('\ufeff')
    lines = text.split('\n')
    explicit = any(DIVIDER.fullmatch(line) for line in lines)
    result = {}
    number = None
    body = []
    def finish():
        if number is not None:
            result[number] = '\n'.join(body).strip('\n')
    for line_no, line in enumerate(lines, 1):
        if DIVIDER.fullmatch(line):
            finish(); number = None; body = []; continue
        match = HEADER.fullmatch(line)
        if match and (number is None or not explicit):
            finish()
            number = int(match.group(1)); body = [match.group(2)]
            if not 1 <= number <= 30 or number in result:
                raise ValueError(f'{field}, řádek {line_no}: neplatné nebo duplicitní číslo {number}.')
        elif number is not None:
            if match and explicit:
                raise ValueError(f'{field}, řádek {line_no}: před dalším očíslovaným blokem chybí ===.')
            body.append(line)
        elif line.strip():
            raise ValueError(f'{field}, řádek {line_no}: očekávám např. 1: nebo Prompt 1: .')
    finish()
    return result


def parse_dialogue(text):
    """Ordered speech turns. Legacy first-line speaker format remains accepted.

    Multi-speaker format: @Speaker on its own line, then exact speech, repeat.
    """
    if not text.strip():
        return []
    if not text.startswith('@'):
        speaker, sep, spoken = text.partition('\n')
        if not sep:
            return [('Vypravěč', text)]
        return [(speaker.strip() or 'Vypravěč', spoken)] if spoken.strip() else []
    turns = []
    speaker = None
    body = []
    def finish():
        if speaker is not None:
            spoken = '\n'.join(body)
            if not spoken.strip():
                raise ValueError(f'Dialogy: mluvčí {speaker} nemá repliku.')
            turns.append((speaker, spoken))
    for line in text.split('\n'):
        if line.startswith('@'):
            finish()
            speaker = line[1:].strip()
            if not speaker:
                raise ValueError('Dialogy: za @ chybí jméno mluvčího.')
            body = []
        else:
            body.append(line)
    finish()
    return turns


def translate_speaker(speaker):
    # Protect model-native identifiers; translate descriptive speaker names only.
    if re.fullmatch(r'<Subject [1-9][0-9]*>', speaker, re.I):
        return speaker
    return translate(speaker)


def _google_translate(text):
    # Use the normal registered AlekPet Google Translate node, including its
    # existing service configuration; do not modify that node or its response.
    from nodes import NODE_CLASS_MAPPINGS
    cls = NODE_CLASS_MAPPINGS.get('GoogleTranslateTextNode')
    if cls is None:
        raise RuntimeError('Chybí GoogleTranslateTextNode (AlekPet). Nainstaluj nebo zapni původní překladač.')
    node = cls()
    result = getattr(node, node.FUNCTION)(from_translate='auto', to_translate='en', manual_translate=False, text=text)
    if isinstance(result, dict):
        result = result.get('result', ())
    if not isinstance(result, (tuple, list)) or not result or not isinstance(result[0], str) or not result[0].strip():
        raise RuntimeError('Google Translate nevrátil platný text.')
    return result[0].strip()


@functools.lru_cache(maxsize=256)
def translate(text):
    if not text.strip():
        return ''
    if len(text) > 4500:
        raise ValueError('Text jednoho pole je příliš dlouhý (max. 4500 znaků).')
    for attempt in range(3):
        try:
            return _google_translate(text)
        except Exception as exc:
            # Retry transport failures only; missing nodes and invalid results
            # must remain explicit errors. Never substitute untranslated text.
            cause = exc
            transient = False
            seen = set()
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if isinstance(cause, (TimeoutError, ConnectionError)) or type(cause).__name__ in {
                    'ConnectTimeout', 'ReadTimeout', 'WriteTimeout', 'PoolTimeout',
                    'ConnectError', 'ReadError', 'WriteError', 'RemoteProtocolError', 'NetworkError',
                }:
                    transient = True
                    break
                cause = cause.__cause__ or cause.__context__
            if transient and attempt < 2:
                logging.getLogger(__name__).warning('[BART Translate] Connection failure (%s); retry %d/2', type(exc).__name__, attempt + 1)
                time.sleep(1.0 * (2 ** attempt))
                continue
            raise RuntimeError(f'Překlad Google selhal po {attempt+1} pokusu/pokusech. Zkontroluj internet a původní GoogleTranslateTextNode. ({type(exc).__name__})') from exc


def compile_prompt(clip, script, dialogues, subject_cz, header_mode, start, continuation, custom, has_context=None):
    if not 1 <= clip <= 30:
        raise ValueError('Číslo klipu musí být 1–30.')
    scene = parse_script(script, "Popis scény (scene_script)").get(clip, '')
    if not scene.strip():
        raise ValueError(f'Klip {clip:02d}: chybí popis scény.')
    turns = parse_dialogue(parse_script(dialogues, "Dialogy (dialogue_script)").get(clip,''))
    mode = header_mode
    if mode == 'auto':
        mode = 'continue' if (has_context if has_context is not None else clip > 1) else 'start'
    head = {'start':start,'continue':continuation,'custom':custom,'off':''}[mode].strip()
    en = translate(scene)
    en_subject = translate(subject_cz.strip()) if "{POPIS}" in head else ""
    head = head.replace("{POPIS}",en_subject or "Main subject from the reference image.")
    # Use original dialogue, never a generated replacement.
    parts = [head,en]
    if len(turns) > 1:
        parts.append('The following dialogue turns occur in the specified order. Only the indicated speaker speaks each line; the others listen naturally. All speech is in Czech.')
    for speaker, spoken in turns:
        parts.append(f'{translate_speaker(speaker)} speaks in Czech: "{spoken}"')
    dialog = turns[0][1] if len(turns) == 1 else '\n'.join(f'@{speaker}\n{spoken}' for speaker, spoken in turns)
    return '\n\n'.join(x for x in parts if x), scene, en, dialog, mode
