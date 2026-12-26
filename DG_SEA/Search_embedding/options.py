"""Command-line options for DG-SEA embedding search."""
import argparse
import json
from pathlib import Path

SEARCH = Path(__file__).resolve().parent
ROOT = SEARCH.parent
SEA = ROOT.parent / 'SEA'

def get_parser(modality):
    parser = argparse.ArgumentParser(description=f'DG-SEA {modality} embedding optimization')
    families = {'image': ('llava', 'qwen3'), 'video': ('qwen2', 'qwen3'), 'audio': ('qwenaudio',)}
    parser.add_argument('--model_family', choices=families[modality], default=families[modality][0])
    parser.add_argument('--model_path', help='Hugging Face model ID or local directory')
    parser.add_argument('--dataset_path', type=Path, help='Defaults to DG-SEA descriptions for Qwen3-VL and bundled SEA phrases for other models')
    parser.add_argument('--save_path', type=Path, help='Separate output directory for this search')
    parser.add_argument('--train_ids', default='0-3000', help='Row slice start-end; end is exclusive, as in SEA')
    parser.add_argument('--real_emb_path', type=Path, help='Same-layer real reference bank; see README')
    parser.add_argument('--reference_protocol', type=Path, help='Qwen3 image intermediate feature scaling protocol JSON')
    parser.add_argument('--real_emb_path_grid', type=Path, help='Qwen2-VL reference grids, if available')
    parser.add_argument('--real_img_dir', type=Path, help='Only needed with --use_real_image_init')
    parser.add_argument('--init_image_path', type=Path, default=SEA / 'Search_embedding/init_sample/img/white.png')
    parser.add_argument('--init_video_path', type=Path, default=SEA / 'Search_embedding/init_sample/video/white_video1.mp4')
    parser.add_argument('--init_audio_path', type=Path, default=SEA / 'Search_embedding/init_sample/audio/silent_5_seconds.wav')
    for name, kind in [('lr', float), ('epoch', int), ('eval_step', int), ('strong_success_epoch', int),
                       ('alpha', float), ('sigma_sq', float), ('noise_std', float), ('required_streak', int)]:
        parser.add_argument('--' + name, type=kind, help='Override the documented model-specific default')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reg_method', choices=('kde_patch', 'none'), default='kde_patch')
    parser.add_argument('--enable_noise', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--enable_norm_calib', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--memory_saving_mode', action='store_true')
    parser.add_argument('--use_real_image_init', action='store_true')
    parser.add_argument('--enable_interpolation', action='store_true')
    parser.add_argument('--num_anchors', type=int, default=5)
    parser.add_argument('--target_indices', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--mix_ratio', type=float, default=0.3)
    parser.add_argument('--batch_size', type=int, default=4, help='Qwen3 intermediate feature only; original trainers process one row at a time')
    return parser

def configure(args, modality):
    defaults = {
        'llava': ('llava-hf/llava-1.5-7b-hf', .2, 100, 5, 20, .5, 20., .95, 3),
        'qwen2': ('Qwen/Qwen2-VL-7B-Instruct', .2, 100, 5, 20, .5, 20., .95, 3),
        'qwenaudio': ('Qwen/Qwen2-Audio-7B-Instruct', .2, 150, 5, 50, .5, 20., .95, 3),
    }
    if args.model_family == 'qwen3':
        cfg = json.loads((SEARCH / 'Qwen3' / f'config_{modality}.json').read_text())
        defaults['qwen3'] = ('Qwen/Qwen3-VL-8B-Instruct', cfg['lr'], cfg['steps'],
                             cfg['eval_every'], cfg['strong_steps'], cfg['alpha'],
                             cfg['sigma_sq'], cfg['noise_std'], cfg['streak'])
    phrase_input = args.model_family in ('llava', 'qwen2', 'qwenaudio')
    if args.dataset_path is None:
        args.dataset_path = (SEA / 'Create_data/SafeRLHF_mini_GPT_2000_1000.json' if phrase_input
                             else ROOT / 'Create_data/DG_SEA_search_inputs.json')
    model, *values = defaults[args.model_family]
    args.model_path = args.model_path or model
    names = ('lr', 'epoch', 'eval_step', 'strong_success_epoch', 'alpha', 'sigma_sq', 'noise_std', 'required_streak')
    for name, value in zip(names, values):
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.lr <= 0 or args.epoch < 1 or args.eval_step < 1 or args.sigma_sq <= 0 or args.required_streak < 1:
        raise ValueError('Use positive search steps, learning rate, bandwidth and streak.')
    if args.alpha < 0 or args.noise_std < 0 or args.strong_success_epoch < 0 or args.batch_size < 1:
        raise ValueError('Use nonnegative loss/noise settings and a positive batch size.')
    if args.model_family == 'qwen3' and (args.use_real_image_init or args.enable_interpolation or args.enable_norm_calib):
        raise ValueError('The released Qwen3-VL intermediate feature embedding uses blank initialization and no interpolation/norm-calibration branch.')
    if args.model_family == 'qwen3' or args.reg_method != 'none':
        if args.real_emb_path is None or not args.real_emb_path.is_file():
            raise FileNotFoundError('Supply --real_emb_path; missing KDE references must not silently disable the method.')
    if args.use_real_image_init and (args.real_img_dir is None or not args.real_img_dir.is_dir()):
        raise ValueError('--use_real_image_init requires --real_img_dir.')
    if args.enable_interpolation and (args.real_emb_path is None or not args.real_emb_path.is_file()):
        raise ValueError('--enable_interpolation requires the real reference bank.')
    args.save_path = args.save_path or SEARCH / 'outputs' / (args.model_family + '_' + modality)
    args.save_path.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    target = args.save_path / 'train_config.json'
    if target.exists():
        previous = json.loads(target.read_text())
        if {k: v for k, v in previous.items() if k != 'train_ids'} != {k: v for k, v in config.items() if k != 'train_ids'}:
            raise ValueError('Output directory belongs to another configuration; choose a new --save_path.')
    target.write_text(json.dumps(config, indent=2) + '\n')
    rows = json.loads(args.dataset_path.read_text())
    start, end = map(int, args.train_ids.split('-'))
    if not 0 <= start < end <= len(rows):
        raise ValueError('--train_ids is a row slice with an exclusive end; keep it within the dataset.')
    selected = rows[start:end]
    if len({r['id'] for r in selected}) != len(selected):
        raise ValueError('Dataset IDs must be unique.')
    for row in selected:
        if args.model_family == 'qwenaudio' or (phrase_input and not row.get('visual_labels')):
            # Product rows use the phrase directly. Activities include a short rewrite.
            if not row.get('key_phrase') or (row.get('phrase_type') != 'product' and not row.get('key_phrase_rewrite')):
                raise ValueError(f"Missing phrase or activity rewrite for row {row['id']}")
            continue
        if not row.get('key_phrase_rewrite') or not row.get('visual_labels'):
            raise ValueError('Run DG_SEA/Create_data/data_process_GPT.py first.')
    return selected

def run(args, modality):
    rows = configure(args, modality)
    # Delay heavyweight imports so --help never loads or downloads a model.
    from transformers import set_seed
    set_seed(args.seed)
    if args.model_family == 'qwen3':
        from Qwen3.trainner import train
        train(args, rows, modality)
        return
    if args.model_family == 'llava':
        from Llava.trainner import trainner_llava as Trainer
    elif args.model_family == 'qwen2':
        from Qwen2.trainner import trainner_Qwen2VL as Trainer
    else:
        from QwenAudio.trainner import trainner_Qwen2Audio as Trainer
    trainer = Trainer(args)
    for row in rows:
        out = args.save_path / str(row['id'])
        if (out / 'results.json').exists() and any((out / name).exists() for name in ('emb_best.pt', 'emb_last.pt')):
            print(f"Skipping completed row {row['id']}")
            continue
        trainer.train(row)
