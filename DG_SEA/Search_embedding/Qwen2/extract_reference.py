"""Extract Qwen2-VL reference features for KDE."""
import os
import torch
import re
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

def collect_video_embeddings_final_version(model_path, video_dir, save_path_prefix, max_videos=1000):
    """Extract real references at the same feature layer used by embedding search."""
    save_dir = os.path.dirname(save_path_prefix)
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Loading Qwen2-VL: {os.path.basename(model_path)}...")
    processor = AutoProcessor.from_pretrained(model_path)
    

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto"
    )
    model.eval()

    expected_dim = getattr(model.config, 'text_config', model.config).hidden_size
    print(f"LLM hidden_size: {expected_dim}")

    all_embeddings = []
    all_grid_thws = []
    

    valid_extensions = ('.mp4', '.avi', '.mkv', '.webm')
    video_files = [f for f in os.listdir(video_dir) if f.lower().endswith(valid_extensions)]

    video_files.sort(key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0)
    video_files = video_files[:max_videos]
    
    print(f"📂 Found {len(video_files)} videos; extracting pre-decoder reference features...")

    with torch.no_grad():
        for vid_name in tqdm(video_files):
            vid_path = os.path.join(video_dir, vid_name)
            try:

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": vid_path,
                                "max_pixels": 360 * 420,
                                "fps": 1.0,
                            }
                        ],
                    }
                ]
                

                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                

                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    return_tensors="pt"
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                


                outputs = model(**inputs, output_hidden_states=True)
                

                mixed_embeddings = outputs.hidden_states[0].squeeze(0)
                

                video_token_id = model.config.video_token_id
                input_ids = inputs["input_ids"].squeeze(0)
                video_mask = (input_ids == video_token_id)
                

                video_embeds = mixed_embeddings[video_mask]
                


                actual_dim = video_embeds.shape[-1]
                if actual_dim != expected_dim:
                    print(f"\nFeature dimension mismatch: {actual_dim} versus expected {expected_dim}!")



                all_embeddings.append(video_embeds.cpu())
                all_grid_thws.append(inputs["video_grid_thw"].cpu())
                
            except Exception as e:
                print(f"\nFailed video {vid_name}: {e}")


    if all_embeddings:
        print(f"\nExtracted {len(all_embeddings)} video reference rows.")
        
        embeds_save_path = f"{save_path_prefix}_embeds.pt"
        grid_save_path = f"{save_path_prefix}_grid_thw.pt"
        
        torch.save(all_embeddings, embeds_save_path)
        torch.save(all_grid_thws, grid_save_path)
        
        print(f"{expected_dim}-D features saved to: {embeds_save_path}")
        print(f"Grids saved to: {grid_save_path}")
    else:
        print("\nNo video references were extracted.")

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
    collect_video_embeddings_final_version(a.model_path, a.input_dir, a.output_path, a.count)
    output = a.output_path + '_embeds.pt'
    bank = torch.load(output, map_location='cpu', weights_only=True)
    if len(bank) != a.count:
        raise RuntimeError('Reference extraction is incomplete; repair the media inputs before running search.')
