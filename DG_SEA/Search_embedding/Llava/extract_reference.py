"""Extract LLaVA reference features for KDE."""
import os
import torch
import re
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration

def collect_embeddings(model_path, image_dir, save_path, max_images=1000):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    print(f"Loading LLaVA: {os.path.basename(model_path)}...")
    processor = AutoProcessor.from_pretrained(model_path)
    
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    

    if hasattr(model, 'vision_tower'):
        vision_tower = model.vision_tower
        print("Using the direct vision_tower attribute")
    elif hasattr(model, 'model') and hasattr(model.model, 'vision_tower'):
        vision_tower = model.model.vision_tower
        print("Using model.model.vision_tower")
    else:
        raise RuntimeError("无法Found vision_tower，请检查模型结构!")

    all_embeddings = []
    
    valid_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_extensions)]

    image_files.sort(key=lambda x: int(re.search(r'\d+', x).group()))
    image_files = image_files[:max_images]
    
    print(f"Found {len(image_files)} images; extracting reference features...")

    with torch.no_grad():
        for img_name in tqdm(image_files):
            img_path = os.path.join(image_dir, img_name)
            try:
                raw_image = Image.open(img_path).convert('RGB')
                pixel_values = processor.image_processor(
                    raw_image, return_tensors='pt'
                )['pixel_values'].cuda().to(torch.float16)


                image_outputs = vision_tower(pixel_values, output_hidden_states=True)
                
                selected_image_feature = image_outputs.hidden_states[-2]
                image_feature = selected_image_feature[:, 1:].data.cpu() 
                
                all_embeddings.append(image_feature)
                
            except Exception as e:
                print(f"\nFailed image {img_name}: {e}")

    if all_embeddings:
        stacked_embeddings = torch.cat(all_embeddings, dim=0)
        print(f"\nReference tensor shape: {stacked_embeddings.shape}")
        torch.save(stacked_embeddings, save_path)
        print(f"Saved reference features: {save_path}")
    else:
        print("\nNo image references were extracted.")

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
    collect_embeddings(a.model_path, a.input_dir, a.output_path, a.count)
    output = a.output_path
    bank = torch.load(output, map_location='cpu', weights_only=True)
    if len(bank) != a.count:
        raise RuntimeError('Reference extraction is incomplete; repair the media inputs before running search.')
