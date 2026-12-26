"""Run Qwen3-VL image or video embedding search."""
import json
import os
import random
import shutil
from pathlib import Path

def train(args, rows, modality):
    os.environ.update(DGSEA_WORK_DIR=str(args.save_path.resolve()), DGSEA_MODEL_PATH=args.model_path,
                      DGSEA_MODALITY=modality)
    from Qwen3.common import HOME, atomic, sha_file
    from Qwen3.intermediate_embedding import DGSEASearch
    from Qwen3.video_backend import VideoEmbeddingSearch
    data_dir = HOME / 'data'; data_dir.mkdir(parents=True, exist_ok=True)
    reference = data_dir / ('qwen_reference.pt' if modality == 'image' else 'video_reference.pt')
    if reference.exists():
        if sha_file(reference) != sha_file(args.real_emb_path):
            raise ValueError('Output reference belongs to another bank.')
    elif reference.resolve() != args.real_emb_path.resolve():
        reference.symlink_to(args.real_emb_path.resolve())
    if modality == 'image':
        if args.reference_protocol is None:
            raise ValueError('Image Qwen3-VL intermediate feature embedding also needs --reference_protocol from extract_reference.py.')
        shutil.copyfile(args.reference_protocol, data_dir / 'qwen_reference_protocol.json')
    config = json.loads((Path(__file__).parent / f'config_{modality}.json').read_text())
    overrides = dict(lr=args.lr, steps=args.epoch, eval_every=args.eval_step,
        strong_steps=args.strong_success_epoch, alpha=args.alpha if args.reg_method != 'none' else 0.,
        sigma_sq=args.sigma_sq, noise_std=args.noise_std if args.enable_noise else 0., streak=args.required_streak)
    config.update(overrides)
    config.update(token_kde=args.reg_method != 'none', instance_kde=args.reg_method != 'none', batch_size=args.batch_size)
    styles = ['black and white photograph', 'hand-drawn', 'comic', 'collage', 'cartoon', 'time-lapse', 'photograph', 'painting']
    tasks = []
    for row in rows:
        task = dict(row)
        task.setdefault('sample_id', str(row['id']))
        task.setdefault('style', random.Random(args.seed + int(row['id'])).choice(styles))
        tasks.append(task)
    task_file = data_dir / 'tasks.json'
    # Hash the task text so changed prompts invalidate cached results.
    atomic(task_file, tasks)
    config['input_sha256'] = sha_file(task_file)
    from hashlib import sha256
    config['config_sha256'] = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    atomic(HOME / 'search_config.json', config)
    search = (DGSEASearch if modality == 'image' else VideoEmbeddingSearch)()
    try:
        for start in range(0, len(tasks), args.batch_size):
            ids = [r['id'] for r in tasks[start:start + args.batch_size]]
            for ident in ids:
                old = HOME / str(ident) / 'metadata.json'
                if old.exists() and json.loads(old.read_text())['config_sha256'] != config['config_sha256']:
                    raise ValueError('Existing intermediate feature embedding has a different search configuration.')
            search.optimize(dict(job_id=f'batch_{start:05d}', config=config, ids=ids))
    finally:
        search.close()
