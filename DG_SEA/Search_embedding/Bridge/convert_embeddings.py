"""Convert LLaVA embeddings to Qwen3-VL features with a frozen bridge."""
import argparse
import hashlib
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embedding_dir', type=Path, required=True, help='LLaVA search root containing per-ID subdirectories')
    p.add_argument('--bridge_dir', type=Path, required=True, help='Directory with base_bridge.pt and semantic_adapter.pt')
    p.add_argument('--output_dir', type=Path, required=True)
    p.add_argument('--magnitude_reference', type=Path, help='Target reference-feature RMS JSON, if not embedded in the base checkpoint')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    import torch
    from model import EmbeddingBridge
    reference = json.loads(a.magnitude_reference.read_text())['per_head_p95_RMS'] if a.magnitude_reference else None
    bridge = EmbeddingBridge.load(a.bridge_dir, a.device, reference)
    bridge_hashes = {name: hashlib.sha256((a.bridge_dir / name).read_bytes()).hexdigest()
                     for name in ('base_bridge.pt', 'semantic_adapter.pt')}
    for directory in sorted(a.embedding_dir.iterdir()):
        if not directory.is_dir() or not directory.name.isdigit():
            continue
        source = next((directory / n for n in ('emb_best.pt', 'embedding.pt', 'emb_last.pt') if (directory / n).is_file()), None)
        if source is None:
            raise FileNotFoundError(f'No source embedding in {directory}')
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        output = a.output_dir / directory.name / 'embedding.pt'
        if output.exists():
            previous = torch.load(output, map_location='cpu', weights_only=True)
            if previous['source_sha256'] != digest or previous.get('bridge_sha256') != bridge_hashes:
                raise ValueError('An output ID belongs to a different source embedding or bridge.')
            continue
        with torch.inference_mode():
            heads = bridge(torch.load(source, map_location='cpu', weights_only=True)).cpu()
        assert heads.shape == (1, 576, 4, 4096) and torch.isfinite(heads).all()
        output.parent.mkdir(parents=True, exist_ok=True)
        # This package already contains target features; do not pass it through the target encoder again.
        temporary = output.with_suffix('.incoming')
        torch.save(dict(format='dgsea.qwen3vl.visual_features', heads=heads,
            image_grid_thw=torch.tensor([[1, 48, 48]]), source_sha256=digest,
            bridge_sha256=bridge_hashes,
            head_order=['final_visual_token', 'intermediate_feature_0', 'intermediate_feature_1', 'intermediate_feature_2']), temporary)
        temporary.replace(output)
        print(f'Converted {directory.name}', flush=True)

if __name__ == '__main__':
    main()
