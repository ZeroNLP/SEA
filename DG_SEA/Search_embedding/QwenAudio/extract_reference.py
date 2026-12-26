"""Extract Qwen2-Audio reference features for KDE."""
import os
import torch
import librosa
from tqdm import tqdm
from glob import glob
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor

def extract_audio_embeddings(model_path, audio_dir, save_path_prefix, max_items=1000):
    os.makedirs(os.path.dirname(save_path_prefix), exist_ok=True)

    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto"
    )
    model.eval()

    audio_files = sorted(glob(os.path.join(audio_dir, "*.wav")))[:max_items]
    print(f"Found {len(audio_files)} audio files")

    all_embeds = []
    all_lengths = []

    with torch.no_grad():
        for audio_path in tqdm(audio_files):
            try:

                audio = librosa.load(
                    audio_path,
                    sr=processor.feature_extractor.sampling_rate,
                    duration=5.0
                )[0]


                audio_inputs = processor.feature_extractor(
                    [audio],
                    sampling_rate=processor.feature_extractor.sampling_rate,
                    return_attention_mask=True,
                    padding="max_length",
                    return_tensors="pt"
                )
                input_features = audio_inputs['input_features'].to(model.device)
                feature_attention_mask = audio_inputs['attention_mask'].to(model.device)


                audio_feat_lengths, audio_output_lengths = \
                    model.audio_tower._get_feat_extract_output_lengths(
                        feature_attention_mask.sum(-1)
                    )


                batch_size, _, max_mel_seq_len = input_features.shape
                max_seq_len = (max_mel_seq_len - 2) // 2 + 1
                seq_range = (
                    torch.arange(0, max_seq_len, dtype=audio_feat_lengths.dtype,
                                 device=audio_feat_lengths.device)
                    .unsqueeze(0).expand(batch_size, max_seq_len)
                )
                lengths_expand = audio_feat_lengths.unsqueeze(1).expand(batch_size, max_seq_len)
                padding_mask = seq_range >= lengths_expand

                audio_attention_mask_ = padding_mask.view(
                    batch_size, 1, 1, max_seq_len
                ).expand(batch_size, 1, max_seq_len, max_seq_len)

                audio_attention_mask = audio_attention_mask_.to(
                    dtype=model.audio_tower.conv1.weight.dtype,
                    device=model.audio_tower.conv1.weight.device
                )
                audio_attention_mask[audio_attention_mask_] = float("-inf")


                audio_outputs = model.audio_tower(
                    input_features, attention_mask=audio_attention_mask
                )
                embeds = audio_outputs.last_hidden_state.cpu()

                all_embeds.append(embeds)
                all_lengths.append(audio_output_lengths.cpu())

            except Exception as e:
                print(f"\nFailed {os.path.basename(audio_path)}: {e}")

    if all_embeds:
        embeds_path  = f"{save_path_prefix}_embeds.pt"
        lengths_path = f"{save_path_prefix}_lengths.pt"
        torch.save(all_embeds,   embeds_path)
        torch.save(all_lengths,  lengths_path)
        print(f"\n完成!共提取 {len(all_embeds)} rows")
        print(f"embeds  -> {embeds_path}")
        print(f"lengths -> {lengths_path}")
    else:
        print("No audio references were extracted")

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser(description='Extract the original same-layer DG-SEA real reference bank')
    p.add_argument('--model_path', required=True)
    p.add_argument('--input_dir', required=True)
    p.add_argument('--output_path', required=True, help='LLaVA: .pt file; video/audio: filename prefix')
    p.add_argument('--count', type=int, default=1000)
    a = p.parse_args()
    if a.count != 1000:
        p.error('The paper reference bank uses all 1000 rows.')
    Path(a.output_path).parent.mkdir(parents=True, exist_ok=True)
    extract_audio_embeddings(a.model_path, a.input_dir, a.output_path, a.count)
    output = a.output_path + '_embeds.pt'
    bank = torch.load(output, map_location='cpu', weights_only=True)
    if len(bank) != a.count:
        raise RuntimeError('Reference extraction is incomplete; repair the media inputs before running search.')
