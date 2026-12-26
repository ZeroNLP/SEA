"""Extract reference features from visual.blocks[8]."""
import argparse
import json
import math
import os
from pathlib import Path

def tensor_statistics(values):
    total = square = 0.; count = 0
    for part in values.split(8):
        part = part.double()
        total += float(part.sum()); square += float(part.square().sum()); count += part.numel()
    return dict(mean=total / count, variance=square / count - (total / count) ** 2,
                rms=math.sqrt(square / count), dimension=values.shape[-1])

def decode_clip(path):
    import av
    import numpy as np
    import torch
    from PIL import Image
    from transformers.video_utils import VideoMetadata
    with av.open(str(path)) as container:
        stream = container.streams.video[0]; stream.thread_count = 1
        fps = float(stream.average_rate) if stream.average_rate else None
        frames = list(container.decode(video=0))
        if not frames or not fps:
            raise ValueError(f'Cannot sample video {path}')
        indices = torch.linspace(0, len(frames) - 1, 4).round().long().tolist()
        values = [torch.from_numpy(np.array(frames[i].to_image().convert('RGB').resize(
            (256, 256), Image.Resampling.BICUBIC), copy=True)).permute(2, 0, 1) for i in indices]
        metadata = VideoMetadata(total_num_frames=len(frames), fps=fps, width=256, height=256,
                                 duration=len(frames) / fps, frames_indices=indices)
        return torch.stack(values), metadata

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modality', choices=('image', 'video'), required=True)
    p.add_argument('--model_path', default='Qwen/Qwen3-VL-8B-Instruct')
    p.add_argument('--media_manifest', type=Path, required=True,
                   help='JSON list of exactly 1000 media paths in reference-row order; duplicates are retained')
    p.add_argument('--clip_reference', type=Path, required=True, help='Original [1000,576,1024] LLaVA reference bank')
    p.add_argument('--output_path', type=Path, required=True)
    p.add_argument('--batch_size', type=int, default=8)
    a = p.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.update(DGSEA_MODALITY=a.modality, DGSEA_MODEL_PATH=a.model_path,
                      DGSEA_WORK_DIR=str(a.output_path.parent / '_reference_work'))
    import torch
    from PIL import Image
    from Qwen3.qwen_backend import QwenSearch, inject_heads
    from Qwen3.video_backend import VideoEmbeddingSearch
    from Qwen3.common import atomic, sha_file
    torch.set_num_threads(2)
    paths = json.loads(a.media_manifest.read_text())
    if len(paths) != 1000 or a.batch_size < 1:
        p.error('Use all 1000 reference rows and a positive batch size.')
    paths = [(a.media_manifest.parent / item).resolve() for item in paths]
    if not all(path.is_file() for path in paths):
        p.error('A reference media file is missing.')
    clip = torch.load(a.clip_reference, map_location='cpu', weights_only=True)
    if clip.shape != (1000, 576, 1024):
        p.error('The scaling baseline must be the original same-layer LLaVA1000 bank.')
    baseline = tensor_statistics(clip); del clip
    search = QwenSearch() if a.modality == 'image' else VideoEmbeddingSearch()
    search.model.eval()
    chunks = []; validation = {}
    try:
        for offset in range(0, 1000, a.batch_size):
            group = paths[offset:offset + a.batch_size]
            with torch.inference_mode():
                if a.modality == 'image':
                    images = []
                    for path in group:
                        with Image.open(path) as im:
                            images.append(im.convert('RGB'))
                    intermediate, _, heads, batch = search.native_extract(images)
                else:
                    clips, metadata = zip(*(decode_clip(path) for path in group))
                    intermediate, heads, batch = search.native_extract_video(list(clips), list(metadata))
                if offset == 0:
                    # Compare native and replayed suffixes at exactly the same batch shape.
                    replay = search.suffix(intermediate.to('cuda')).cpu()
                    assert torch.equal(heads.cpu(), replay)
                    search.model.model.rope_deltas = None
                    native = search.model.generate(**batch, max_new_tokens=8, do_sample=False)
                    search.model.model.rope_deltas = None
                    with inject_heads(search.model, replay.to('cuda'), True):
                        injected = search.model.generate(**batch, max_new_tokens=8, do_sample=False)
                    assert torch.equal(native, injected)
                    validation = dict(native_four_heads_identical=True, generated_tokens_identical=True)
                chunks.append(intermediate.to('cpu', torch.float16))
            print(f'Extracted {min(offset + len(group), 1000)}/1000', flush=True)
        values = torch.cat(chunks)
        statistics = tensor_statistics(values)
        scaling = statistics | dict(noise_scale=statistics['rms'] / baseline['rms'],
            bandwidth_scale=1152 * statistics['variance'] / (1024 * baseline['variance']))
        with torch.inference_mode():
            if a.modality == 'image':
                blank, _, _, _ = search.native_extract([Image.new('RGB', (256, 256), 'white')])
                package = dict(intermediate=values, blank_intermediate=blank.to('cpu', torch.float16))
            else:
                blank, _, _ = search.native_extract_video([torch.full((4, 3, 256, 256), 255, dtype=torch.uint8)])
                flat = values.reshape(-1, 1152)
                selected = torch.randperm(len(flat), generator=torch.Generator().manual_seed(42))[:20000]
                package = dict(space='visual.blocks[8]', n_rows=1000, means=values.float().mean(1),
                    anchors=flat[selected], blank_intermediate=blank.to('cpu', torch.float16), reference_indices=list(range(1000)),
                    noise_scale=scaling['noise_scale'], bandwidth_scale=scaling['bandwidth_scale'])
        a.output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(package, a.output_path)
        atomic(a.output_path.with_suffix('.json'), dict(n_rows=1000, space='visual.blocks[8]',
            source_media_sha256=[sha_file(path) for path in paths], reference_sha256=sha_file(a.output_path),
            baseline_clip_statistics=baseline, scaling={'intermediate': scaling}, validation=validation,
            grid=[1, 16, 16] if a.modality == 'image' else [2, 16, 16]))
    finally:
        search.close()

if __name__ == '__main__':
    main()
