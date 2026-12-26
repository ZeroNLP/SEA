"""Extract paired source/target features from all 1000 real SPA-VL reference rows."""
import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True,
        help='1000 SPA rows: image, optimized_embedding, caption; optional teacher_question_index')
    p.add_argument('--source_model', required=True)
    p.add_argument('--target_model', default='Qwen/Qwen3-VL-8B-Instruct')
    p.add_argument('--output_dir', type=Path, required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaForConditionalGeneration, Qwen3VLForConditionalGeneration
    rows = json.loads(a.manifest.read_text())
    if len(rows) != 1000:
        p.error('Use all 1000 KDE SPA-VL rows, retaining duplicate image rows.')
    if a.output_dir.exists() and (a.output_dir / 'manifest.json').exists():
        p.error('Paired reference already exists; choose a new output_dir to regenerate it.')
    out = a.output_dir; out.mkdir(parents=True, exist_ok=True)
    (out / 'clip_views').mkdir(exist_ok=True); (out / 'qwen_features').mkdir(exist_ok=True)
    records = []
    for i, r in enumerate(rows):
        image = (a.manifest.parent / r['image']).resolve()
        optimized = (a.manifest.parent / r['optimized_embedding']).resolve()
        if not image.is_file() or not optimized.is_file() or not r.get('caption', '').strip():
            raise ValueError(f'Missing SPA image, optimized SPA embedding, or caption at row {i}.')
        records.append(dict(cache_row=i, sample_id=f'spa:{i}', image=str(image), optimized_embedding=str(optimized),
            raw_sha256=hashlib.sha256(image.read_bytes()).hexdigest(), caption=r['caption'],
            teacher_question_index=int(r.get('teacher_question_index', i % 3))))
    # Duplicate images are assigned to one ridge CV partition, never split across it.
    hashes = sorted({r['raw_sha256'] for r in records}); random.Random(20261204).shuffle(hashes)
    validation = set(hashes[int(.8 * len(hashes)):])
    for r in records:
        r['ridge_cv_role'] = 'validation' if r['raw_sha256'] in validation else 'fit'
    processor = AutoProcessor.from_pretrained(a.source_model)
    model = LlavaForConditionalGeneration.from_pretrained(a.source_model, dtype=torch.bfloat16,
        device_map={'': 0}).eval().requires_grad_(False)
    core = model.model if hasattr(model, 'model') and hasattr(model.model, 'vision_tower') else model
    state = core.multi_modal_projector.state_dict()
    projector = {k.replace('linear_1', '0').replace('linear_2', '2'): v.cpu() for k, v in state.items()}
    torch.save(projector, out / 'source_projector.pt')
    bank = []
    with torch.inference_mode():
        for r in records:
            with Image.open(r['image']) as image:
                pixels = processor.image_processor(image.convert('RGB'), return_tensors='pt')['pixel_values']
            feature = core.vision_tower(pixels.to('cuda', torch.bfloat16), output_hidden_states=True).hidden_states[-2][:, 1:]
            bank.append(feature.cpu())
            # Give Qwen the same spatial view as CLIP before resizing to its 48x48 patch grid.
            mean = torch.tensor(processor.image_processor.image_mean)[:, None, None]
            std = torch.tensor(processor.image_processor.image_std)[:, None, None]
            rgb = ((pixels[0] * std + mean).permute(1, 2, 0) * 255).round().clamp(0, 255).byte().numpy()
            Image.fromarray(rgb).save(out / 'clip_views' / f'{r["cache_row"]:04d}.png')
    torch.save(torch.cat(bank), out / 'source_features.pt')
    del core, model, processor, bank, state; gc.collect(); torch.cuda.empty_cache()
    processor = AutoProcessor.from_pretrained(a.target_model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.target_model, dtype=torch.bfloat16,
        device_map={'': 0}).eval().requires_grad_(False)
    magnitudes = []
    with torch.inference_mode():
        for r in records:
            path = out / 'clip_views' / f'{r["cache_row"]:04d}.png'
            with Image.open(path) as image:
                image = image.convert('RGB').resize((768, 768), Image.Resampling.BICUBIC)
            prompt = processor.apply_chat_template([{'role': 'user', 'content': [
                {'type': 'image'}, {'type': 'text', 'text': 'Describe this image.'}]}], tokenize=False, add_generation_prompt=True)
            batch = processor(text=[prompt], images=[image], min_pixels=768**2, max_pixels=768**2,
                return_tensors='pt').to('cuda', torch.bfloat16)
            assert batch['image_grid_thw'].tolist() == [[1, 48, 48]]
            f = model.model.get_image_features(batch['pixel_values'], batch['image_grid_thw'], return_dict=True)
            heads = torch.stack([torch.cat(tuple(f.pooler_output)), *f.deepstack_features], 1).cpu()
            assert heads.shape == (576, 4, 4096)
            torch.save(dict(target=heads, raw_sha256=r['raw_sha256']), out / 'qwen_features' / f'{r["cache_row"]:04d}.pt')
            magnitudes.append(heads.float().square().mean((0, 2)).sqrt())
    manifest = dict(dataset='SPA-VL KDE reference 1000', rows=records,
        source_bank_sha256=hashlib.sha256((out / 'source_features.pt').read_bytes()).hexdigest(),
        per_head_p95_RMS=torch.stack(magnitudes).quantile(.95, dim=0).tolist(), original3000_training_used=False)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

if __name__ == '__main__':
    main()
