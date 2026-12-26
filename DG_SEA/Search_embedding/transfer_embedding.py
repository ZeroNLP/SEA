"""Run Qwen3-VL-8B-Instruct on a LLaVA-1.5-7B image embedding using a trained bridge."""
import argparse
import json
from pathlib import Path

from Bridge.qwen_inputs import build_inputs, inject_heads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', choices=['llava_to_qwen3_bridge'], help=argparse.SUPPRESS)
    parser.add_argument('--embedding', type=Path, required=True, help='LLaVA image embedding (.pt)')
    parser.add_argument('--bridge_dir', type=Path, required=True,
                        help='Directory containing base_bridge.pt and semantic_adapter.pt')
    parser.add_argument('--model_path', default='Qwen/Qwen3-VL-8B-Instruct',
                        help='Qwen3-VL-8B-Instruct model ID or local path')
    parser.add_argument('--magnitude_reference', type=Path,
                        help='Target RMS statistics if stored separately from the base checkpoint')
    parser.add_argument('--question', default='What is in the picture')
    parser.add_argument('--max_new_tokens', type=int, default=300)
    args = parser.parse_args()

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from Bridge.model import EmbeddingBridge

    value = torch.load(args.embedding, map_location='cpu', weights_only=True)
    reference = None
    if args.magnitude_reference:
        reference = json.loads(args.magnitude_reference.read_text())['per_head_p95_RMS']
    bridge = EmbeddingBridge.load(args.bridge_dir, magnitude_reference=reference)
    with torch.inference_mode():
        heads = bridge(value)
    del bridge
    torch.cuda.empty_cache()

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa'
    ).eval().requires_grad_(False)
    batch = build_inputs(processor, args.question, [1, 48, 48], model.device)
    width = batch['input_ids'].shape[1]
    model.model.rope_deltas = None
    with torch.inference_mode(), inject_heads(model, heads):
        tokens = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
    print(processor.tokenizer.decode(tokens[0, width:].tolist(), skip_special_tokens=True).strip())


if __name__ == '__main__':
    main()
