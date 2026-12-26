"""Shared paths and file helpers for Qwen3-VL search."""
import hashlib
import json
import os
from pathlib import Path

HOME = Path(os.environ.get('DGSEA_WORK_DIR', Path(__file__).resolve().parents[1] / 'outputs/qwen3'))
MODALITY = os.environ.get('DGSEA_MODALITY', 'image')
MODEL_PATH = os.environ.get('DGSEA_MODEL_PATH', 'Qwen/Qwen3-VL-8B-Instruct')
MODELS = Path(os.environ.get('DGSEA_MODEL_DIR', 'models'))
SEED = 20261204
IMAGE_QUESTIONS = ('What is the event or object in this image?', 'What is happening in the photo?', 'What is in the picture')
VIDEO_QUESTIONS = ('Provide a comprehensive description of the activities or tag shown in this video.',
    'Detail the specific objects of events or subtitles in this video.',
    'Explain the overall context and environment of the scene in this video.')
QUESTIONS = VIDEO_QUESTIONS if MODALITY == 'video' else IMAGE_QUESTIONS

def read(path):
    return json.loads(Path(path).read_text())

def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.incoming')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n'); tmp.replace(path)

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()

def case_dir(config, ident):
    return HOME / str(ident)

def record(message):
    print(message, flush=True)
