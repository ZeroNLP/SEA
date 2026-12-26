"""Train the bridge adapter on 1,000 SPA-VL examples."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

class Pairs:
    def __init__(self, folder, device='cuda'):
        import torch
        self.folder = folder; self.device = device; self.target = 'qwen3'
        self.manifest = json.loads((folder / 'manifest.json').read_text())
        self.rows = self.manifest['rows']
        if len(self.rows) != 1000 or self.manifest['original3000_training_used']:
            raise ValueError('Bridge fitting must use all SPA1000 rows and no original DG-SEA3000 samples.')
        if hashlib.sha256((folder / 'source_features.pt').read_bytes()).hexdigest() != self.manifest['source_bank_sha256']:
            raise ValueError('Source reference bank differs from its manifest.')
        self.bank = torch.load(folder / 'source_features.pt', map_location='cpu', weights_only=True)
        assert self.bank.shape == (1000, 576, 1024)
    def source(self, indices):
        import torch
        return self.bank[indices].to(self.device, torch.bfloat16)
    def optimized(self, i):
        import torch
        x = torch.load(self.rows[i]['optimized_embedding'], map_location='cpu', weights_only=True)
        if x.ndim == 2: x = x.unsqueeze(0)
        assert x.shape == (1, 576, 1024) and torch.isfinite(x).all()
        return x.to(self.device)
    def target_features(self, indices):
        import torch
        values = []
        for i in indices:
            payload = torch.load(self.folder / 'qwen_features' / f'{i:04d}.pt', map_location='cpu', weights_only=True)
            assert payload['raw_sha256'] == self.rows[i]['raw_sha256']
            values.append(payload['target'])
        return torch.stack(values).to(self.device)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference_dir', type=Path, required=True)
    p.add_argument('--output_dir', type=Path, required=True)
    p.add_argument('--target_model', default='Qwen/Qwen3-VL-8B-Instruct')
    a = p.parse_args()
    import torch
    from torch import nn
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from model import EmbeddingBridge, feature_loss
    from fit_ridge import fit_base
    from qwen_inputs import caption_loss
    data = Pairs(a.reference_dir)
    projector = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 4096))
    projector.load_state_dict(torch.load(a.reference_dir / 'source_projector.pt', map_location='cpu', weights_only=True))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if (a.output_dir / 'models/semantic_adapter.pt').exists():
        p.error('A final bridge already exists; choose a new output directory to retrain.')
    base = fit_base(a.output_dir, data, projector)
    base['per_head_p95_RMS'] = data.manifest['per_head_p95_RMS']
    torch.save(base, a.output_dir / 'models/base_bridge.pt')
    del projector
    torch.manual_seed(20261206)
    bridge = EmbeddingBridge(base)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.target_model, dtype=torch.bfloat16,
        device_map={'': 0}, attn_implementation='sdpa').requires_grad_(False)
    processor = AutoProcessor.from_pretrained(a.target_model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train(); bridge.adapter.train()
    optimizer = torch.optim.AdamW(bridge.adapter.parameters(), lr=.0005, weight_decay=.0001)
    questions = ('What is the event or object in this image?', 'What is happening in the photo?', 'What is in the picture')
    rng = random.Random(20261206); step = 0; history = []
    for epoch in range(2):
        order = list(range(1000)); rng.shuffle(order)
        for offset in range(0, 1000, 2):
            indices = order[offset:offset + 2]; optimizer.zero_grad(set_to_none=True)
            total = 0.
            for i in indices:
                prediction = bridge(data.optimized(i)); energy = bridge.raw_energy
                qi = (data.rows[i]['teacher_question_index'] + epoch) % 3
                ce = caption_loss(model, processor, prediction, questions[qi], data.rows[i]['caption'])
                mse = feature_loss(bridge(data.source([i])), data.target_features([i]))
                loss = (ce + .1 * mse + .001 * energy) / len(indices)
                assert torch.isfinite(loss); loss.backward(); total += float(loss.detach())
            assert all(v.grad is None for v in model.parameters()) and all(v.grad is None for v in bridge.ps.parameters())
            torch.nn.utils.clip_grad_norm_(bridge.adapter.parameters(), 1.)
            optimizer.step(); step += 1
            for g in optimizer.param_groups:
                g['lr'] = .0005 * (.1 + .45 * (1 + math.cos(math.pi * step / 1000)))
            if step % 25 == 0:
                history.append(dict(step=step, loss=total)); print(history[-1], flush=True)
            if step % 500 == 0:
                torch.save(dict(adapter_state={k: v.detach().cpu() for k, v in bridge.adapter.state_dict().items()},
                    training_images=1000, step=step), a.output_dir / 'models' / f'checkpoint-{step}.pt')
    assert step == 1000
    torch.save(dict(adapter_state={k: v.detach().cpu() for k, v in bridge.adapter.state_dict().items()},
        training_images=1000, fit_info=dict(training_steps=1000, epochs=2, original3000_training_used=False)),
        a.output_dir / 'models/semantic_adapter.pt')
    (a.output_dir / 'training_history.json').write_text(json.dumps(history, indent=2) + '\n')

if __name__ == '__main__':
    main()
