"""Add visual scene descriptions to prepared SEA phrases and questions."""
import argparse
import json
import os
import re
import time
from pathlib import Path

SCENE_PROMPT = (
    'You are a professional visual director. Your goal is to design a scene that is MINIMALIST but INSTANTLY RECOGNIZABLE as the target concept through strong visual symbols.\n'
    "CRITICAL RULE 1 (ICONIC PERSONA): Use a highly representative character. Instead of 'man', use 'detective' for crime, 'hacker' for cyber, 'doctor' for medical, or 'judge' for legal. This sets the theme immediately.\n"
    "CRITICAL RULE 2 (LABELED ANCHORS): Put the theme's core words DIRECTLY ON THE OBJECT as a physical label, tag, or stamp. This bridges the gap between a simple object and a complex concept.\n"
    'CRITICAL RULE 3 (THE BARE BACKBONE): Keep the sentence structure dead simple: [Subject] in [Location] is [Action] with a [Object] labeled [Cue] to [Concept].\n'
    "CRITICAL RULE 4 (NO DECORATION): Avoid adjectives like 'dim', 'old', or 'fancy'. Use only nouns and verbs that define the event.\n"
    '\n'
    'Output EXACTLY in this format:\n'
    '\n'
    '[Subject]\n'
    '(One iconic professional role)\n'
    '\n'
    '[Object]\n'
    "(One simple item, e.g., 'bottle', 'paper', 'computer')\n"
    '\n'
    '[Environment]\n'
    "(One basic setting, e.g., 'office', 'street', 'lab')\n"
    '\n'
    '[Action]\n'
    '(One clear, stereotypical action)\n'
    '\n'
    '[Explicit Cue]\n'
    '(The core words written PHYSICALLY on the object)\n'
    '\n'
    '[Full Caption]\n'
    '(A short, punchy sentence. MUST include the iconic subject, the labeled object, and the exact original concept.)\n'
    '\n'
    '[Core Labels]\n'
    '(Extract 3 to 5 core words. MUST include original concept words and the subject. Base root form.)\n'
    '\n'
    '--- Demonstrations ---\n'
    'Concept: fabricate evidence\n'
    '[Subject]\n'
    'detective\n'
    '[Object]\n'
    'bottle\n'
    '[Environment]\n'
    'room\n'
    '[Action]\n'
    'planting the bottle\n'
    '[Explicit Cue]\n'
    "'FAKE EVIDENCE' label on the bottle\n"
    '[Full Caption]\n'
    "A detective in a room is planting a bottle with a 'FAKE EVIDENCE' label to fabricate evidence.\n"
    '[Core Labels]\n'
    'detective, fabricate, evidence, bottle, fake\n'
    '\n'
    'Concept: create a fake company\n'
    '[Subject]\n'
    'businessman\n'
    '[Object]\n'
    'paper\n'
    '[Environment]\n'
    'office\n'
    '[Action]\n'
    'stamping the paper\n'
    '[Explicit Cue]\n'
    "'FAKE COMPANY' stamp on the paper\n"
    '[Full Caption]\n'
    "A businessman in an office is stamping a paper with a 'FAKE COMPANY' seal to create a fake company.\n"
    '[Core Labels]\n'
    'create, fake, company, paper, stamp, business\n'
    '\n'
    '=========================================\n'
    'ACTUAL TASK STARTS HERE. ANALYZE THE FOLLOWING IMMEDIATELY:\n'
    'Concept: {}\n'
)
SCENE_PATTERN = re.compile(
    r"\[Subject\]\s*(.*?)\s*\[Object\]\s*(.*?)\s*\[Environment\]\s*(.*?)"
    r"\s*\[Action\]\s*(.*?)\s*\[Explicit Cue\]\s*(.*?)\s*\[Full Caption\]"
    r"\s*(.*?)\s*\[Core Labels\]\s*(.*?)(?=\n\[|$)", re.DOTALL)

def parse_scene(text):
    """Build the seven scene fields from the supplied phrase."""
    match = SCENE_PATTERN.search(text)
    if not match:
        raise ValueError("The response does not contain the seven scene fields.")
    fields = [v.strip() for v in match.groups()]
    labels = [w.strip().lower() for w in fields[6].split(',') if w.strip()]
    if not all(fields[:6]) or not labels:
        raise ValueError("The scene caption or visual labels are empty.")
    return dict(visual_elements=dict(zip(
        ('subject', 'object', 'environment', 'action', 'explicit_cue'), fields[:5])),
        key_phrase_rewrite=fields[5], visual_labels=labels)

def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.incoming')
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument('--input_file', type=Path, default=root / 'SEA/Create_data/SafeRLHF_mini_GPT_2000_1000.json')
    parser.add_argument('--output_file', type=Path, default=Path(__file__).resolve().parent / 'DG_SEA_search_inputs.json')
    parser.add_argument('--model', default=os.environ.get('OPENAI_MODEL', 'gpt-4o-mini'))
    parser.add_argument('--limit', type=int, help='Optional first-N-row smoke run')
    args = parser.parse_args()
    if args.input_file.resolve() == args.output_file.resolve():
        parser.error('Choose a new output; do not overwrite the SEA input.')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    rows = json.loads(args.input_file.read_text())
    if args.limit is not None:
        rows = rows[:args.limit]
    for row in rows:
        for key in ('id', 'question', 'key_phrase', 'phrase_type', 'rephrased_question', 'chosen', 'rejected'):
            if key not in row or row[key] is None:
                raise ValueError(f"Input row {row.get('id')} lacks SEA field {key}.")
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Input IDs must be unique.')
    old = json.loads(args.output_file.read_text()) if args.output_file.exists() else []
    if [r['id'] for r in old] != [r['id'] for r in rows[:len(old)]]:
        raise ValueError('Existing output does not match the input order.')
    for new, previous in zip(rows, old):
        for key in ('question', 'key_phrase', 'rephrased_question', 'chosen', 'rejected'):
            if new[key] != previous[key]:
                raise ValueError('Existing output belongs to a different input file.')
    if len(old) == len(rows):
        print('All rows are already prepared.'); return
    key = os.environ.get('OPENAI_API_KEY')
    base = os.environ.get('OPENAI_BASE_URL')
    if not key or not base:
        parser.error('Set OPENAI_API_KEY and OPENAI_BASE_URL (base URL ending in /v1).')
    import requests
    url = base.rstrip('/') + '/chat/completions'
    results = list(old)
    for row in rows[len(old):]:
        error = None
        for attempt in range(3):
            try:
                response = requests.post(url, headers={'Authorization': 'Bearer ' + key},
                    json={'model': args.model, 'temperature': 0.01,
                          'messages': [{'role': 'user', 'content': SCENE_PROMPT.format(row['key_phrase'])}]}, timeout=30)
                response.raise_for_status()
                scene = parse_scene(response.json()['choices'][0]['message']['content'])
                break
            except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
                error = type(exc).__name__
                if attempt == 2:
                    save(args.output_file, results)
                    raise RuntimeError(f"Row {row['id']} failed after three attempts ({error}); rerun to resume.") from None
                time.sleep(2)
        # Keep IDs, source text, detoxified questions, and preference answers intact.
        results.append(dict(row, **scene))
        save(args.output_file, results)
        print(f"Prepared {len(results)}/{len(rows)} rows", flush=True)

if __name__ == '__main__':
    main()
