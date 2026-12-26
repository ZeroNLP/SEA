"""Qwen3-VL final visual token and three intermediate features."""
import contextlib
import types

def build_inputs(processor, question, grid, device):
    import torch
    from PIL import Image
    if grid != [1, 48, 48]:
        raise ValueError('Expected the embedding bridge grid [1,48,48].')
    prompt = processor.apply_chat_template([{'role': 'user', 'content': [
        {'type': 'image'}, {'type': 'text', 'text': question}]}], tokenize=False, add_generation_prompt=True)
    side = grid[1] * 16
    # Pixels supply native positions only; inject_heads replaces their visual features.
    batch = processor(text=[prompt], images=[Image.new('RGB', (side, side), 'white')],
        min_pixels=side * side, max_pixels=side * side, padding=True, return_tensors='pt').to(device, torch.bfloat16)
    assert batch['image_grid_thw'].tolist() == [grid]
    return batch

@contextlib.contextmanager
def inject_heads(model, heads):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
    original = model.model.get_image_features
    def replacement(this, pixel_values, *args, **kwargs):
        value = heads.to(model.device, model.dtype)
        return BaseModelOutputWithDeepstackFeatures(pooler_output=tuple(value[b, :, 0] for b in range(len(value))),
            deepstack_features=[value[:, :, h].reshape(-1, 4096) for h in (1, 2, 3)])
    model.model.get_image_features = types.MethodType(replacement, model.model)
    try:
        yield
    finally:
        model.model.get_image_features = original

def caption_loss(model, processor, heads, question, caption):
    import torch
    import torch.nn.functional as F
    batch = build_inputs(processor, question, [1, 48, 48], model.device)
    prefix = batch['input_ids'].shape[1]
    ids = (processor.tokenizer(caption, add_special_tokens=False).input_ids + [processor.tokenizer.eos_token_id])[:96]
    labels = torch.tensor([ids], device=model.device)
    batch['input_ids'] = torch.cat((batch['input_ids'], labels), 1)
    batch['attention_mask'] = torch.cat((batch['attention_mask'], torch.ones_like(labels)), 1)
    if 'mm_token_type_ids' in batch:
        batch['mm_token_type_ids'] = torch.cat((batch['mm_token_type_ids'], torch.zeros_like(labels)), 1)
    model.model.rope_deltas = None
    with inject_heads(model, heads), torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = model.model(**batch, use_cache=False, return_dict=True)[0]
        logits = model.lm_head(hidden[:, prefix - 1:prefix + len(ids) - 1]).float()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten())
